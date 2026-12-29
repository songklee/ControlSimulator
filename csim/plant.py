"""비선형 도립 진자 물리 엔진 (Euler-Lagrange + RK4) 및 학번 기반 개인화 플랜트."""
import hashlib
import struct

import numpy as np

PERSONALIZED_VERSION = "CSIM-IP-V1"

PLANT_MODE_AUTO = "auto"
PLANT_MODE_PERSONALIZED = "personalized"
PLANT_MODE_STANDARD = "standard"
VALID_PLANT_MODES = (PLANT_MODE_AUTO, PLANT_MODE_PERSONALIZED, PLANT_MODE_STANDARD)
PLANT_MODE_LABELS = {
    PLANT_MODE_AUTO: "자동(생성기 감지)",
    PLANT_MODE_PERSONALIZED: "개인화 강제",
    PLANT_MODE_STANDARD: "표준 CTMS 고정",
}

_INVALID_STUDENT_IDS = {"", "미지정", "학번미기재", "로드오류", "미기재"}


def normalize_student_id(student_id) -> str:
    """유효한 학번 문자열로 정규화. 미지정/오류 플레이스홀더면 빈 문자열 반환."""
    sid = "" if student_id is None else str(student_id).strip()
    return "" if sid in _INVALID_STUDENT_IDS else sid


def compute_plant_token(student_id) -> str:
    """학번에서 CSIM-IP-V1 개인화 검증용 12자리 대문자 16진 토큰 생성."""
    sid = normalize_student_id(student_id)
    if not sid:
        return ""
    digest = hashlib.sha256(f"{PERSONALIZED_VERSION}:{sid}".encode("utf-8")).digest()
    return digest.hex()[:12].upper()


def standard_params() -> dict:
    """표준 CTMS 물리 파라미터 딕셔너리 반환."""
    return {
        "version": PERSONALIZED_VERSION,
        "personalized": False,
        "student_id": "",
        "token": "",
        "M": 0.5,
        "m": 0.2,
        "b": 0.1,
        "l": 0.3,
        "I": 0.006,
        "dp": 0.002,
        "g": 9.81,
    }


def personalized_params_for_student(student_id) -> dict:
    """학번의 SHA-256 해시로부터 결정론적 미세 변동 물리 파라미터 산출."""
    sid = normalize_student_id(student_id)
    if not sid:
        return standard_params()

    digest = hashlib.sha256(f"{PERSONALIZED_VERSION}:{sid}".encode("utf-8")).digest()
    h0, h1, h2, h3 = struct.unpack(">4I", digest[:16])

    m_cart_int = 42 + (h0 % 17)
    m_pend_int = 170 + 5 * (h1 % 13)
    b_int = 8 + (h2 % 7)
    l_int = 260 + 5 * (h3 % 17)
    i_1e5 = (m_pend_int * l_int * l_int + 15000) // 30000

    return {
        "version": PERSONALIZED_VERSION,
        "personalized": True,
        "student_id": sid,
        "token": digest.hex()[:12].upper(),
        "M": m_cart_int / 100.0,
        "m": m_pend_int / 1000.0,
        "b": b_int / 100.0,
        "l": l_int / 1000.0,
        "I": i_1e5 / 100000.0,
        "dp": 0.002,
        "g": 9.81,
    }


def resolve_plant_params(plant_mode, filename_student_id="", code_student_id="", plant_token="") -> tuple[dict, str]:
    """플랜트 모드·학번·토큰에 따라 적용할 플랜트 파라미터와 불일치 경고 문구를 반환."""
    if plant_mode not in VALID_PLANT_MODES:
        raise ValueError(f"지원하지 않는 플랜트 모드입니다: {plant_mode!r}")

    fn_sid = normalize_student_id(filename_student_id)
    code_sid = normalize_student_id(code_student_id)
    target_sid = fn_sid or code_sid
    token = "" if plant_token is None else str(plant_token).strip().upper()

    if plant_mode == PLANT_MODE_STANDARD:
        return standard_params(), ""

    use_personalized = False
    if plant_mode == PLANT_MODE_PERSONALIZED:
        use_personalized = bool(target_sid)
    elif plant_mode == PLANT_MODE_AUTO:
        use_personalized = bool(target_sid and token)

    params = personalized_params_for_student(target_sid) if use_personalized else standard_params()

    warnings = []
    if token and target_sid:
        expected = compute_plant_token(target_sid)
        if token != expected:
            warnings.append("템플릿 토큰 불일치(타 학번 파일 복사 의심)")
    if fn_sid and code_sid and fn_sid != code_sid and (token or plant_mode == PLANT_MODE_PERSONALIZED):
        warnings.append("파일명·코드 학번 불일치")

    return params, ", ".join(warnings)


class InvertedPendulumPlant:
    """University of Michigan CTMS 표준 파라미터 기반 비선형 카트-폴 모델"""

    def __init__(self, M=0.5, m=0.2, b=0.1, l=0.3, I=0.006, dp=0.002, g=9.81,
                 personalized=False, student_id="", token=""):
        self.M = float(M)       # 카트 질량 (kg)
        self.m = float(m)       # 진자 질량 (kg)
        self.b = float(b)       # 카트 마찰 계수 (N*s/m)
        self.l = float(l)       # 진자 회전축~질량중심 거리 (m)
        self.I = float(I)       # 진자 관성모멘트 (kg*m^2)
        self.dp = float(dp)     # 진자 회전축 미소 감쇠 계수 (N*m*s/rad)
        self.g = float(g)       # 중력가속도 (m/s^2)

        self.personalized = bool(personalized)
        self.student_id = normalize_student_id(student_id)
        self.token = str(token).strip().upper() if token else ""

        self.u_max = 20.0  # 최대 제어 힘 포화 한계 (N)
        self.x_max = 1.2   # 카트 트랙 한계 (m)
        self.fail_angle = np.deg2rad(65.0)  # 전도 판정 각도 (rad)

    @classmethod
    def from_params(cls, params):
        if not params:
            return cls()
        return cls(
            M=params.get("M", 0.5),
            m=params.get("m", 0.2),
            b=params.get("b", 0.1),
            l=params.get("l", 0.3),
            I=params.get("I", 0.006),
            dp=params.get("dp", 0.002),
            g=params.get("g", 9.81),
            personalized=params.get("personalized", False),
            student_id=params.get("student_id", ""),
            token=params.get("token", ""),
        )

    @classmethod
    def for_student(cls, student_id):
        return cls.from_params(personalized_params_for_student(student_id))

    def to_params_dict(self) -> dict:
        return {
            "version": PERSONALIZED_VERSION,
            "personalized": self.personalized,
            "student_id": self.student_id,
            "token": self.token,
            "M": self.M,
            "m": self.m,
            "b": self.b,
            "l": self.l,
            "I": self.I,
            "dp": self.dp,
            "g": self.g,
        }

    def get_linearized_AB(self, include_damping=False) -> tuple[np.ndarray, np.ndarray]:
        """직립 평형점(theta=0) 기준 4차 선형화 상태공간 행렬 A(4x4), B(4x1) 반환.

        include_damping=False: 표준 CTMS 교재 호환(진자 축 감쇠 dp 생략)
        include_damping=True : 비선형 derivatives()의 정확한 야코비안(dp 포함)
        """
        M, m, b, l, I, dp, g = self.M, self.m, self.b, self.l, self.I, self.dp, self.g
        q = (M + m) * (I + m * l**2) - (m * l)**2
        a13 = (m * l * dp / q) if include_damping else 0.0
        a33 = (-(M + m) * dp / q) if include_damping else 0.0
        A = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -(I + m * l**2) * b / q, -(m**2) * g * (l**2) / q, a13],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, m * l * b / q, (M + m) * m * g * l / q, a33],
        ], dtype=float)
        B = np.array([
            [0.0],
            [(I + m * l**2) / q],
            [0.0],
            [-m * l / q],
        ], dtype=float)
        return A, B

    def summary_str(self) -> str:
        if self.personalized:
            return (
                f"개인화[{self.student_id}] M={self.M:.2f}, m={self.m:.3f}, "
                f"b={self.b:.2f}, l={self.l:.3f}, I={self.I:.5f}"
            )
        return f"표준 CTMS (M={self.M:.2f}, m={self.m:.2f}, b={self.b:.2f}, l={self.l:.2f}, I={self.I:.3f})"

    def get_pendulum_tf_polys(self):
        """내부 루프(진자 각도 안정화) 전달함수 G_theta(s) 다항식 반환"""
        M, m, b, l, I, g = self.M, self.m, self.b, self.l, self.I, self.g
        q = (M + m) * (I + m * l**2) - (m * l)**2
        num_3rd = np.array([m * l / q, 0.0])
        den_3rd = np.array([
            1.0,
            b * (I + m * l**2) / q,
            -(M + m) * m * g * l / q,
            -b * m * g * l / q,
        ])
        num_2nd = np.array([m * l / q])
        den_2nd = np.array([1.0, b * (I + m * l**2) / q, -(M + m) * m * g * l / q])
        return num_3rd, den_3rd, num_2nd, den_2nd

    def derivatives(self, state, u_total):
        x, x_dot, theta, theta_dot = state
        M, m, b, l, I, dp, g = self.M, self.m, self.b, self.l, self.I, self.dp, self.g

        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        det = (M + m) * (I + m * l**2) - (m * l * cos_t)**2
        rhs1 = u_total - b * x_dot + m * l * (theta_dot**2) * sin_t
        rhs2 = m * g * l * sin_t - dp * theta_dot

        x_ddot = ((I + m * l**2) * rhs1 - (m * l * cos_t) * rhs2) / det
        theta_ddot = (-(m * l * cos_t) * rhs1 + (M + m) * rhs2) / det
        return np.array([x_dot, x_ddot, theta_dot, theta_ddot], dtype=float)

    def step_rk4(self, state, u_control, u_dist, dt):
        u_sat = float(np.clip(u_control, -self.u_max, self.u_max))
        u_total = u_sat + u_dist

        k1 = self.derivatives(state, u_total)
        k2 = self.derivatives(state + 0.5 * dt * k1, u_total)
        k3 = self.derivatives(state + 0.5 * dt * k2, u_total)
        k4 = self.derivatives(state + dt * k3, u_total)

        next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        next_state[2] = (next_state[2] + np.pi) % (2.0 * np.pi) - np.pi
        return next_state, u_sat
