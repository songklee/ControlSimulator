"""
[제출 파일 6] 주파수 응답 제어기 - 파라미터 미입력(None) 백지 제출 사례
"""
import numpy as np

STUDENT_ID = "20261006"
STUDENT_NAME = "강백지"
CONTROLLER_TYPE = "주파수 응답법 보드 선도 진상 보상기"


class FrequencyDesignParams:
    phi_max_theta_deg = None
    w_m_theta = None
    K_dc_theta = None

    phi_max_x_deg = None
    w_m_x = None
    K_dc_x = None


def compute_lead_tf_coeffs(phi_max_deg, w_m, K_dc):
    if phi_max_deg is None or w_m is None or K_dc is None:
        raise ValueError("[미입력 오류] FrequencyDesignParams의 설계 수치를 모두 입력하세요.")
    return np.array([1.0]), np.array([1.0]), 1.0, 1.0


class StudentController:
    def __init__(self):
        fp = FrequencyDesignParams()
        compute_lead_tf_coeffs(fp.phi_max_theta_deg, fp.w_m_theta, fp.K_dc_theta)

    def reset(self):
        pass

    def compute_control(self, t, state, x_ref, dt):
        return 0.0
