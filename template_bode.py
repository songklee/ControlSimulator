"""
[제어공학 텀 프로젝트 배포용 템플릿 3] 주파수 응답 제어기 (보드 선도 기반)
- 제출 파일명: 학번_이름_freq_domain.py (예: 202312345_홍길동_freq_domain.py)
- 주의: 본 템플릿의 빈칸(None)에 본인이 보드 선도(위상여유·이득교차주파수)를 이용해
        설계한 수치를 직접 입력해야 시뮬레이터에서 동작합니다.
"""

import numpy as np

# =====================================================================
# [1] 학생 인적 사항 입력란 (필수 수정)
# =====================================================================
STUDENT_ID = ""          # 예: "202312345"
STUDENT_NAME = ""        # 예: "홍길동"
CONTROLLER_TYPE = "주파수 응답법 보드 선도 진상 보상기"


# =====================================================================
# [2] 보드 선도 기반 진상 보상기 파라미터 입력란 (학생 작성 영역)
# =====================================================================
class FrequencyDesignParams:
    """
    * 표준 위상 진상 보상기 전달함수:
        C(s) = K_dc * (1 + T * s) / (1 + alpha * T * s),  (0 < alpha < 1)
      - alpha = (1 - sin(phi_max)) / (1 + sin(phi_max))
      - T     = 1 / (w_m * sqrt(alpha))
    """

    # TODO 1: 내부 루프(진자 각도 안정화) 보상기 C_theta(jw) 설계 파라미터 입력
    phi_max_theta_deg = None   # 최대 위상 앞섬각 phi_max (단위: deg)
    w_m_theta = None           # 최대 위상 앞섬 중심 주파수 w_m (단위: rad/s)
    K_dc_theta = None          # 내부 루프 저주파(DC) 이득 K_dc

    # TODO 2: 외부 루프(카트 위치 추종) 보상기 C_x(jw) 설계 파라미터 입력
    phi_max_x_deg = None       # 외부 루프 최대 위상 앞섬각 (단위: deg)
    w_m_x = None               # 외부 루프 중심 주파수 (단위: rad/s)
    K_dc_x = None              # 외부 루프 저주파(DC) 이득 K_dc


# =====================================================================
# [3] 진상 보상기 계수 산출 및 Tustin 이산화 코어 (수정 금지)
# =====================================================================
def compute_lead_tf_coeffs(phi_max_deg, w_m, K_dc):
    if phi_max_deg is None or w_m is None or K_dc is None:
        raise ValueError(
            "[미입력 오류] FrequencyDesignParams의 phi_max_deg, w_m, K_dc에 설계 수치를 모두 입력하세요."
        )
    if not (0.0 < float(phi_max_deg) < 90.0):
        raise ValueError("최대 위상 앞섬각 phi_max_deg는 0°보다 크고 90°보다 작아야 합니다.")
    if float(w_m) <= 0.0:
        raise ValueError("중심 주파수 w_m은 양수여야 합니다.")

    phi_rad = np.deg2rad(float(phi_max_deg))
    sin_phi = np.sin(phi_rad)
    alpha = (1.0 - sin_phi) / (1.0 + sin_phi)
    T = 1.0 / (float(w_m) * np.sqrt(alpha))

    b_poly = np.array([float(K_dc) * T, float(K_dc)], dtype=float)
    a_poly = np.array([alpha * T, 1.0], dtype=float)
    return b_poly, a_poly, alpha, T


class TustinDiscreteFilter:
    def __init__(self, b_poly, a_poly, dt=0.01):
        b = np.asarray(b_poly, dtype=float).flatten()
        a = np.asarray(a_poly, dtype=float).flatten()
        if a[0] == 0:
            raise ValueError("분모 최고차항 계수는 0이 될 수 없습니다.")
        b = b / a[0]
        a = a / a[0]
        self.b_norm = b
        self.a_norm = a
        self.n = len(a) - 1

        b_pad = np.zeros(self.n + 1)
        b_pad[self.n + 1 - len(b):] = b

        self.Dc = b_pad[0]
        if self.n > 0:
            self.Ac = np.zeros((self.n, self.n))
            self.Ac[0, :] = -a[1:]
            if self.n > 1:
                self.Ac[1:, :-1] = np.eye(self.n - 1)
            self.Bc = np.zeros((self.n, 1))
            self.Bc[0, 0] = 1.0
            self.Cc = (b_pad[1:] - a[1:] * self.Dc).reshape(1, -1)
        else:
            self.Ac = np.zeros((0, 0))
            self.Bc = np.zeros((0, 1))
            self.Cc = np.zeros((1, 0))

        self.dt = dt
        self._update_discrete_matrices(dt)
        self.reset()

    def _update_discrete_matrices(self, dt):
        self.dt = dt
        if self.n > 0:
            I = np.eye(self.n)
            M = np.linalg.inv(I - 0.5 * dt * self.Ac)
            self.Ad = M @ (I + 0.5 * dt * self.Ac)
            self.Bd = 0.5 * dt * (M @ self.Bc)
        else:
            self.Ad = np.zeros((0, 0))
            self.Bd = np.zeros((0, 1))

    def reset(self):
        self.x_state = np.zeros((self.n, 1))
        self.u_prev = 0.0
        self.initialized = False

    def step(self, u_in, dt):
        if abs(dt - self.dt) > 1e-6:
            self._update_discrete_matrices(dt)
        u_val = float(u_in)
        if not self.initialized:
            self.u_prev = u_val
            self.initialized = True

        if self.n > 0:
            self.x_state = self.Ad @ self.x_state + self.Bd * (u_val + self.u_prev)
            y_out = float((self.Cc @ self.x_state)[0, 0] + self.Dc * u_val)
        else:
            y_out = float(self.Dc * u_val)

        self.u_prev = u_val
        return y_out


class StudentController:
    def __init__(self):
        fp = FrequencyDesignParams()
        b_th, a_th, _, _ = compute_lead_tf_coeffs(fp.phi_max_theta_deg, fp.w_m_theta, fp.K_dc_theta)
        b_x, a_x, _, _ = compute_lead_tf_coeffs(fp.phi_max_x_deg, fp.w_m_x, fp.K_dc_x)

        self.filter_theta = TustinDiscreteFilter(b_th, a_th, dt=0.01)
        self.filter_x = TustinDiscreteFilter(b_x, a_x, dt=0.01)

    def reset(self):
        self.filter_theta.reset()
        self.filter_x.reset()

    def compute_control(self, t, state, x_ref, dt):
        x, x_dot, theta, theta_dot = state
        e_x = x - x_ref
        u_theta = self.filter_theta.step(theta, dt)
        u_x = self.filter_x.step(e_x, dt)
        return float(np.clip(u_theta + u_x, -20.0, 20.0))