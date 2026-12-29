"""
[제출 파일 1] 상태변수 제어기 - 정상 만점 설계자
"""
import numpy as np

STUDENT_ID = "20261001"
STUDENT_NAME = "김상태"
CONTROLLER_TYPE = "상태변수 제어기 (극점 배치)"


class StateSpaceDesignParams:
    A = np.array([
        [0.0,  1.0000,   0.0000, 0.0],
        [0.0, -0.1818,  -2.6755, 0.0],
        [0.0,  0.0000,   0.0000, 1.0],
        [0.0,  0.4545,  31.1818, 0.0]
    ], dtype=float)

    B = np.array([
        [0.0],
        [1.8182],
        [0.0],
        [-4.5455]
    ], dtype=float)

    desired_poles = [
        -3.2 + 2.2j,
        -3.2 - 2.2j,
        -4.5,
        -5.5
    ]


def ackermann_pole_placement(A, B, poles):
    if any(p is None for p in poles) or len(poles) != 4:
        raise ValueError("[미입력 오류] desired_poles에 4개의 희망 극점을 모두 입력하세요.")
    if np.allclose(A, 0.0) or np.allclose(B, 0.0):
        raise ValueError("[미입력 오류] 행렬 A와 B의 원소를 계산하여 입력하세요.")

    n = A.shape[0]
    cols = [B]
    for _ in range(1, n):
        cols.append(A @ cols[-1])
    C_mat = np.hstack(cols)
    if np.linalg.matrix_rank(C_mat) < n:
        raise ValueError("가제어성 행렬의 Rank가 4 미만입니다.")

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
        err_vec = np.array([x - x_ref, x_dot, theta, theta_dot], dtype=float)
        u = float(-np.dot(self.K, err_vec))
        return np.clip(u, -20.0, 20.0)
