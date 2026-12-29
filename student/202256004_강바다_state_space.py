"""
[제어공학 텀 프로젝트 배포용 템플릿 1] 상태변수 제어기 (극점 배치 전용)
- 제출 파일명: 학번_이름_state_space.py (예: 202312345_홍길동_state_space.py)
- 주의: 본 템플릿의 빈칸(None 및 0.0 행렬)에 본인이 손계산으로 유도한 수치들을
        직접 입력해야 시뮬레이터에서 정상 동작합니다.
"""

import numpy as np

# =====================================================================
# [1] 학생 인적 사항 입력란 (필수 수정)
# =====================================================================
STUDENT_ID = "202256004"
STUDENT_NAME = "강바다"
PLANT_TOKEN = "81E5346BF543"
CONTROLLER_TYPE = "상태변수 제어기 (극점 배치)"


# =====================================================================
# [2] 상태공간 행렬 및 희망 폐루프 극점 입력란 (학생 작성 영역)
# =====================================================================
class StateSpaceDesignParams:
    """
    * 상태 벡터 정의: state = [x, x_dot, theta, theta_dot]^T
      - x         : 카트 수평 위치 (m), 우측(+)
      - x_dot     : 카트 수평 속도 (m/s)
      - theta     : 수직 상향 기준 시계방향(+) 진자 각도 (rad)
      - theta_dot : 진자 각속도 (rad/s)
    """

    # TODO 1: 과제 지침서의 물리 파라미터를 보고 손계산으로 유도한
    #         선형화 상태공간 행렬 A (4x4) 와 B (4x1) 의 각 원소 수치를 입력하세요.
    A = np.array([
        [0.000000, 1.000000, 0.000000, 0.000000],
        [0.000000, -0.184335, -2.848292, 0.000000],
        [0.000000, 0.000000, 0.000000, 1.000000],
        [0.000000, 0.406647, 27.924428, 0.000000]
    ], dtype=float)

    B = np.array([
        [0.000000],
        [1.843351],
        [0.000000],
        [-4.066467]
    ], dtype=float)

    # TODO 2: 설계 사양(정착시간, 감쇠비)을 만족하는 희망 폐루프 극점 4개를 입력하세요.
    #         (복소수 입력 시 파이썬 허수 단위 'j' 사용, 예: -a + bj)
    desired_poles = [
        -1.074 + 1.049j,
        -1.074 - 1.049j,
        -2.692,
        -3.343,
    ]


# =====================================================================
# [3] 아커만 공식 및 시뮬레이터 연동 코어 (수정 금지)
# =====================================================================
def ackermann_pole_placement(A, B, poles):
    if any(p is None for p in poles) or len(poles) != 4:
        raise ValueError(
            "[미입력 오류] StateSpaceDesignParams의 desired_poles에 4개의 희망 극점을 모두 입력하세요."
        )
    if np.allclose(A, 0.0) or np.allclose(B, 0.0):
        raise ValueError(
            "[미입력 오류] StateSpaceDesignParams의 상태공간 행렬 A와 B의 원소를 계산하여 입력하세요."
        )

    n = A.shape[0]
    cols = [B]
    for _ in range(1, n):
        cols.append(A @ cols[-1])
    C_mat = np.hstack(cols)
    if np.linalg.matrix_rank(C_mat) < n:
        raise ValueError(
            "입력한 행렬 A, B로 계산된 가제어성 행렬의 Rank가 4 미만입니다. 행렬 유도 수식을 다시 확인하세요."
        )

    poly_coeffs = np.real(np.poly(poles))
    phi_A = np.zeros_like(A, dtype=float)
    for coeff in poly_coeffs:
        phi_A = phi_A @ A + coeff * np.eye(n)

    e_n = np.zeros((1, n))
    e_n[0, -1] = 1.0
    K = e_n @ np.linalg.inv(C_mat) @ phi_A
    return K.flatten()


class StudentController:
    def __init__(self):
        p = StateSpaceDesignParams()
        self.K = ackermann_pole_placement(p.A, p.B, p.desired_poles)

    def reset(self):
        pass

    def compute_control(self, t, state, x_ref, dt):
        x, x_dot, theta, theta_dot = state
        err_vec = np.array([x - x_ref, x_dot, -theta, -theta_dot], dtype=float)
        u = float(-np.dot(self.K, err_vec))
        return np.clip(u, -20.0, 20.0)