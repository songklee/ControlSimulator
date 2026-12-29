"""고전 제어기 이산화(Tustin) 엔진과 설계 파라미터 → 전달함수 변환."""
import numpy as np


def zpk_to_ba(zeros_pos, poles_pos, gain):
    """영점(-z), 극점(-p), 이득(K)을 다항식 계수 B(s), A(s)로 변환"""
    if gain is None or any(z is None for z in zeros_pos) or any(p is None for p in poles_pos):
        raise ValueError("[미입력 오류] 모든 영점(z), 극점(p), 이득(K)에 설계 수치를 입력하세요.")
    b_poly = np.poly([-float(z) for z in zeros_pos]) * float(gain)
    a_poly = np.poly([-float(p) for p in poles_pos])
    return b_poly, a_poly


def compute_lead_tf_coeffs(phi_max_deg, w_m, K_dc):
    """주파수 영역 진상 보상기 설계 파라미터를 전달함수 계수 (b, a, alpha, T)로 변환"""
    if phi_max_deg is None or w_m is None or K_dc is None:
        raise ValueError("[미입력 오류] phi_max_deg, w_m, K_dc에 설계 수치를 모두 입력하세요.")
    phi_rad = np.deg2rad(np.clip(float(phi_max_deg), 1.0, 85.0))
    sin_phi = np.sin(phi_rad)
    alpha = (1.0 - sin_phi) / (1.0 + sin_phi)
    T = 1.0 / (float(w_m) * np.sqrt(alpha))
    b_poly = np.array([float(K_dc) * T, float(K_dc)], dtype=float)
    a_poly = np.array([alpha * T, 1.0], dtype=float)
    return b_poly, a_poly, alpha, T


class TustinDiscreteFilter:
    """연속시간 전달함수 C(s) = B(s)/A(s)를 Tustin 쌍선형 변환으로 이산화하여 실시간 필터링"""

    def __init__(self, b_poly, a_poly, dt=0.01):
        b = np.asarray(b_poly, dtype=float).flatten()
        a = np.asarray(a_poly, dtype=float).flatten()
        if a[0] == 0:
            raise ValueError("분모 최고차항 계수 a[0]는 0이 될 수 없습니다.")

        b = b / a[0]
        a = a / a[0]
        self.b_norm = b
        self.a_norm = a
        self.n = len(a) - 1
        if len(b) - 1 > self.n:
            raise ValueError("비인과적(Improper) 전달함수입니다.")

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
            eye_n = np.eye(self.n)
            inv_m = np.linalg.inv(eye_n - 0.5 * dt * self.Ac)
            self.Ad = inv_m @ (eye_n + 0.5 * dt * self.Ac)
            self.Bd = 0.5 * dt * (inv_m @ self.Bc)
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
