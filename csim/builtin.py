"""개별 실행 GUI 의 내장 비교용 제어기 (프로젝트 코드이므로 격리하지 않음)."""
import numpy as np

from .filters import TustinDiscreteFilter, compute_lead_tf_coeffs, zpk_to_ba


class BuiltinControllers:
    MODE_STUDENT = "📂 학생 업로드 제어기 (.py 파일)"
    MODE_RL = "[고전제어 1] 근궤적 제어기 (Root Locus: 이중 루프 Lead 보상기)"
    MODE_FREQ = "[고전제어 2] 주파수 응답 제어기 (Bode/Nyquist: Phase-Lead 보상기)"
    MODE_PID = "[고전제어 3] 이중 루프 PID 제어기 (Cascaded PID)"
    MODE_LQR = "[현대제어 1] LQR 최적 제어기 (기준 정답: Q=diag(20,1,100,1), R=0.1)"
    MODE_PP = "[현대제어 2] 극점 배치 제어기 (Pole Placement: s = -3±2j, -4, -5)"
    MODE_BAD = "[비교시연용] 불량 제어기 예시 (진자만 제어 / 위치 미제어 드리프트)"

    ALL_MODES = [
        MODE_STUDENT,
        MODE_RL,
        MODE_FREQ,
        MODE_PID,
        MODE_LQR,
        MODE_PP,
        MODE_BAD
    ]

    def __init__(self, dt=0.01):
        self.dt = dt

        self.rl_params = {
            "z_theta": [5.5], "p_theta": [60.0], "K_theta": 720.0,
            "z_x": [1.1], "p_x": [50.0], "K_x": 600.0
        }
        b_th_rl, a_th_rl = zpk_to_ba(
            self.rl_params["z_theta"], self.rl_params["p_theta"], self.rl_params["K_theta"]
        )
        b_x_rl, a_x_rl = zpk_to_ba(
            self.rl_params["z_x"], self.rl_params["p_x"], self.rl_params["K_x"]
        )
        self.rl_filter_theta = TustinDiscreteFilter(b_th_rl, a_th_rl, dt=dt)
        self.rl_filter_x = TustinDiscreteFilter(b_x_rl, a_x_rl, dt=dt)

        self.freq_params = {
            "phi_max_theta_deg": 56.0, "w_m_theta": 18.0, "K_dc_theta": 66.0,
            "phi_max_x_deg": 72.0, "w_m_x": 7.0, "K_dc_x": 13.5
        }
        b_th_fq, a_th_fq, _, _ = compute_lead_tf_coeffs(
            self.freq_params["phi_max_theta_deg"],
            self.freq_params["w_m_theta"],
            self.freq_params["K_dc_theta"]
        )
        b_x_fq, a_x_fq, _, _ = compute_lead_tf_coeffs(
            self.freq_params["phi_max_x_deg"],
            self.freq_params["w_m_x"],
            self.freq_params["K_dc_x"]
        )
        self.freq_filter_theta = TustinDiscreteFilter(b_th_fq, a_th_fq, dt=dt)
        self.freq_filter_x = TustinDiscreteFilter(b_x_fq, a_x_fq, dt=dt)

        self.int_theta = 0.0
        self.int_x = 0.0

    def reset(self):
        self.rl_filter_theta.reset()
        self.rl_filter_x.reset()
        self.freq_filter_theta.reset()
        self.freq_filter_x.reset()
        self.int_theta = 0.0
        self.int_x = 0.0

    def get_classical_tf_polys(self, mode):
        if mode == self.MODE_RL:
            b_th, a_th = zpk_to_ba(
                self.rl_params["z_theta"], self.rl_params["p_theta"], self.rl_params["K_theta"]
            )
            b_th_unit, _ = zpk_to_ba(
                self.rl_params["z_theta"], self.rl_params["p_theta"], 1.0
            )
            b_x, a_x = zpk_to_ba(
                self.rl_params["z_x"], self.rl_params["p_x"], self.rl_params["K_x"]
            )
            return {
                "b_th": b_th, "a_th": a_th,
                "b_th_unit": b_th_unit, "K_theta": self.rl_params["K_theta"],
                "b_x": b_x, "a_x": a_x,
                "title": "내장 근궤적(Root Locus) 진상 보상기"
            }
        elif mode == self.MODE_FREQ:
            b_th, a_th, _, _ = compute_lead_tf_coeffs(
                self.freq_params["phi_max_theta_deg"],
                self.freq_params["w_m_theta"],
                self.freq_params["K_dc_theta"]
            )
            K_equiv = b_th[0] / a_th[0]
            b_th_unit = (b_th / a_th[0]) / K_equiv
            a_th_monic = a_th / a_th[0]
            b_x, a_x, _, _ = compute_lead_tf_coeffs(
                self.freq_params["phi_max_x_deg"],
                self.freq_params["w_m_x"],
                self.freq_params["K_dc_x"]
            )
            return {
                "b_th": b_th / a_th[0], "a_th": a_th_monic,
                "b_th_unit": b_th_unit, "K_theta": K_equiv,
                "b_x": b_x / a_x[0], "a_x": a_x / a_x[0],
                "title": "내장 주파수 응답(Bode/Nyquist) 진상 보상기"
            }
        return None

    def compute(self, mode, t, state, x_ref, dt):
        x, x_dot, theta, theta_dot = state
        e_x = x - x_ref

        if mode == self.MODE_RL:
            return float(self.rl_filter_theta.step(theta, dt) + self.rl_filter_x.step(e_x, dt))
        elif mode == self.MODE_FREQ:
            return float(self.freq_filter_theta.step(theta, dt) + self.freq_filter_x.step(e_x, dt))
        elif mode == self.MODE_PID:
            self.int_theta = np.clip(self.int_theta + theta * dt, -0.5, 0.5)
            self.int_x = np.clip(self.int_x + e_x * dt, -1.0, 1.0)
            u_theta = 65.0 * theta + 10.0 * self.int_theta + 11.5 * theta_dot
            u_x = 12.0 * e_x + 2.5 * self.int_x + 11.0 * x_dot
            return float(u_theta + u_x)
        elif mode == self.MODE_LQR:
            K = np.array([-14.1421, -13.1950, -64.5512, -11.3324])
            return float(-np.dot(K, np.array([e_x, x_dot, theta, theta_dot])))
        elif mode == self.MODE_PP:
            K = np.array([-7.3420, -9.1550, -49.8520, -8.2140])
            return float(-np.dot(K, np.array([e_x, x_dot, theta, theta_dot])))
        elif mode == self.MODE_BAD:
            return float(38.0 * theta + 5.5 * theta_dot)
        return 0.0
