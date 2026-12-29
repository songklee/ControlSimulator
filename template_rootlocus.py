"""
[제어공학 텀 프로젝트 배포용 템플릿 2] 근궤적 제어기 (이중 루프 진상 보상기)
- 제출 파일명: 학번_이름_root_locus.py (예: 202312345_홍길동_root_locus.py)
- 주의: 본 템플릿의 빈칸(None)에 본인이 근궤적법(위상각 조건·크기 조건)으로
        설계한 영점, 극점, 이득 수치를 직접 입력해야 시뮬레이터에서 동작합니다.
"""

import numpy as np

# =====================================================================
# [1] 학생 인적 사항 입력란 (필수 수정)
# =====================================================================
STUDENT_ID = ""          # 예: "202312345"
STUDENT_NAME = ""        # 예: "홍길동"
CONTROLLER_TYPE = "근궤적법 이중 루프 보상기"


# =====================================================================
# [2] 근궤적법 보상기 설계 파라미터 입력란 (학생 작성 영역)
# =====================================================================
class RootLocusDesignParams:
    """
    * 보상기 전달함수 구조:
        C_theta(s) = K_theta * (s + z_theta) / (s + p_theta)
        C_x(s)     = K_x     * (s + z_x)     / (s + p_x)
      (리스트 내부의 None을 지우고 계산한 양수 실수값을 입력하세요.)
    """

    # TODO 1: 내부 루프(진자 각도 안정화) 보상기 C_theta(s) 파라미터 입력
    z_theta = [None]      # 보상기 영점 크기 z_theta 입력 (s = -z_theta)
    p_theta = [None]      # 보상기 극점 크기 p_theta 입력 (s = -p_theta)
    K_theta = None        # 내부 루프 이득 K_theta 입력

    # TODO 2: 외부 루프(카트 위치 추종) 보상기 C_x(s) 파라미터 입력
    z_x = [None]          # 보상기 영점 크기 z_x 입력 (s = -z_x)
    p_x = [None]          # 보상기 극점 크기 p_x 입력 (s = -p_x)
    K_x = None            # 외부 루프 이득 K_x 입력


# =====================================================================
# [3] 전달함수 변환 및 Tustin 이산화 코어 (수정 금지)
# =====================================================================
def zpk_to_ba(zeros_pos, poles_pos, gain):
    if gain is None or any(z is None for z in zeros_pos) or any(p is None for p in poles_pos):
        raise ValueError(
            "[미입력 오류] RootLocusDesignParams의 모든 영점(z), 극점(p), 이득(K)에 설계 수치를 입력하세요."
        )
    b_poly = np.poly([-float(z) for z in zeros_pos]) * float(gain)
    a_poly = np.poly([-float(p) for p in poles_pos])
    return b_poly, a_poly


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
        p = RootLocusDesignParams()
        b_th, a_th = zpk_to_ba(p.z_theta, p.p_theta, p.K_theta)
        b_x, a_x = zpk_to_ba(p.z_x, p.p_x, p.K_x)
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