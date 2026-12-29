"""
[제출 파일 5] 상태변수 제어기 - 진자 각도(theta)를 반시계방향(+)으로 설정하여
A, B 행렬의 theta 관련 부호가 반대로 유도된 학생 (일괄 채점기의 자동 부호 구제 기능 검증용)
"""
import numpy as np

STUDENT_ID = "20261005"
STUDENT_NAME = "정부호"
CONTROLLER_TYPE = "상태변수 제어기 (반시계 부호 유도)"


class StateSpaceDesignParams:
    # 학생이 theta를 반시계방향(+)으로 정의하여 A[1,2], A[3,1], B[3,0] 부호가 반대임
    A = np.array([
        [0.0,  1.0000,   0.0000, 0.0],
        [0.0, -0.1818,  +2.6755, 0.0],
        [0.0,  0.0000,   0.0000, 1.0],
        [0.0, -0.4545,  31.1818, 0.0]
    ], dtype=float)

    B = np.array([
        [0.0],
        [1.8182],
        [0.0],
        [+4.5455]
    ], dtype=float)

    desired_poles = [
        -3.0 + 2.0j,
        -3.0 - 2.0j,
        -4.2,
        -5.2
    ]


def ackermann_pole_placement(A, B, poles):
    n = A.shape[0]
    cols = [B]
    for _ in range(1, n):
        cols.append(A @ cols[-1])
    C_mat = np.hstack(cols)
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
