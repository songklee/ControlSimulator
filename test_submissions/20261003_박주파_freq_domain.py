"""
[제출 파일 3] 주파수 응답 제어기 (보드 선도 기반) - 정상 만점 설계자
"""
import numpy as np

STUDENT_ID = "20261003"
STUDENT_NAME = "박주파"
CONTROLLER_TYPE = "주파수 응답법 보드 선도 진상 보상기"


class FrequencyDesignParams:
    phi_max_theta_deg = 56.0
    w_m_theta = 18.0
    K_dc_theta = 66.0

    phi_max_x_deg = 72.0
    w_m_x = 7.0
    K_dc_x = 13.5


def compute_lead_tf_coeffs(phi_max_deg, w_m, K_dc):
    if phi_max_deg is None or w_m is None or K_dc is None:
        raise ValueError("[미입력 오류] phi_max_deg, w_m, K_dc에 설계 수치를 모두 입력하세요.")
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
