"""강화학습(ARS-Residual RL) 기반 비선형 강건 도립진자 제어기 자동 설계 모듈.

설계 원리:
1. 정확한 선형화 야코비안(진자 감쇠 dp 포함)에서 연속시간 대수 리카티 방정식(CARE)을 풀어
   안정적 LQR 베이스라인 게인 K_base를 산출합니다.
2. 그 위에 경량 비선형 MLP 정책(tanh 은닉층 + 선형 잔차)을 결합합니다:
       u(e) = clip(-K_base · e + alpha * pi_theta(e_norm), -u_max, u_max)
3. Augmented Random Search (ARS V2-t)로 다중 초기각도(최대 ±30°), 대외란(±16N),
   플랜트 파라미터 섭동(±15% Domain Randomization) 환경에서 직접 정책을 최적화합니다.
"""
from dataclasses import dataclass
import os
import time
import numpy as np
from scipy.linalg import solve_continuous_are

from ..plant import InvertedPendulumPlant


def solve_lqr_gain(
    plant: InvertedPendulumPlant | None = None,
    Q: np.ndarray | None = None,
    R: float = 0.1,
    include_damping: bool = True,
) -> np.ndarray:
    """연속시간 대수 리카티 방정식(CARE)으로 LQR 상태피드백 게인 K (4,) 산출."""
    plant = plant or InvertedPendulumPlant()
    A, B = plant.get_linearized_AB(include_damping=include_damping)
    Q_mat = np.diag([20.0, 1.0, 100.0, 1.0]) if Q is None else np.asarray(Q, dtype=float)
    R_mat = np.array([[float(R)]], dtype=float)
    P = solve_continuous_are(A, B, Q_mat, R_mat)
    K = np.linalg.solve(R_mat, B.T @ P).flatten()
    return K


class ResidualRLController:
    """LQR 베이스라인 + 학습된 비선형 신경망 잔차 정책 제어기.

    StudentControllerAdapter / BatchSimulationEngine과 동일한 reset/compute 인터페이스를 제공합니다.
    """

    # 상태 정규화 스케일 [x(m), x_dot(m/s), theta(rad), theta_dot(rad/s)]
    STATE_SCALE = np.array([0.6, 1.5, 0.35, 2.0], dtype=float)

    def __init__(
        self,
        K_base: np.ndarray,
        W1: np.ndarray,
        b1: np.ndarray,
        W2: np.ndarray,
        K_res: np.ndarray | None = None,
        residual_scale: float = 12.0,
        u_max: float = 20.0,
    ):
        self.K_base = np.asarray(K_base, dtype=float).reshape(4)
        self.W1 = np.asarray(W1, dtype=float)          # (H, 4)
        self.b1 = np.asarray(b1, dtype=float)          # (H,)
        self.W2 = np.asarray(W2, dtype=float)          # (H,)
        self.K_res = np.zeros(4, dtype=float) if K_res is None else np.asarray(K_res, dtype=float).reshape(4)
        self.residual_scale = float(residual_scale)
        self.u_max = float(u_max)

    @property
    def hidden_dim(self) -> int:
        return int(self.W1.shape[0])

    def reset(self):
        pass

    def compute(self, t: float, state: np.ndarray, x_ref: float, dt: float) -> float:
        err = np.array([state[0] - x_ref, state[1], state[2], state[3]], dtype=float)
        u_base = float(-np.dot(self.K_base, err))
        e_norm = np.clip(err / self.STATE_SCALE, -3.0, 3.0)
        # 기함수(odd-symmetric) 비선형 잔차: 평형점(err=0)에서 정확히 0 출력 보장
        h_pos = np.tanh(self.W1 @ e_norm + self.b1)
        h_neg = np.tanh(-self.W1 @ e_norm + self.b1)
        u_nn = float(np.dot(self.W2, 0.5 * (h_pos - h_neg)))
        u_lin_res = float(-np.dot(self.K_res, err))
        u_total = u_base + u_lin_res + self.residual_scale * np.tanh(u_nn)
        return float(np.clip(u_total, -self.u_max, self.u_max))

    def compute_control(self, t: float, state: np.ndarray, x_ref: float, dt: float) -> float:
        return self.compute(t, state, x_ref, dt)

    def to_flat_params(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.K_res.ravel()])

    @classmethod
    def from_flat_params(
        cls,
        K_base: np.ndarray,
        theta: np.ndarray,
        hidden_dim: int = 8,
        residual_scale: float = 12.0,
    ) -> "ResidualRLController":
        n_w1 = hidden_dim * 4
        n_b1 = hidden_dim
        n_w2 = hidden_dim
        W1 = theta[:n_w1].reshape(hidden_dim, 4)
        b1 = theta[n_w1 : n_w1 + n_b1]
        W2 = theta[n_w1 + n_b1 : n_w1 + n_b1 + n_w2]
        K_res = theta[n_w1 + n_b1 + n_w2 : n_w1 + n_b1 + n_w2 + 4]
        return cls(K_base=K_base, W1=W1, b1=b1, W2=W2, K_res=K_res, residual_scale=residual_scale)

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        np.savez(
            filepath,
            K_base=self.K_base,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            K_res=self.K_res,
            residual_scale=np.array([self.residual_scale]),
        )

    @classmethod
    def load(cls, filepath: str) -> "ResidualRLController":
        data = np.load(filepath)
        return cls(
            K_base=data["K_base"],
            W1=data["W1"],
            b1=data["b1"],
            W2=data["W2"],
            K_res=data["K_res"],
            residual_scale=float(data["residual_scale"][0]),
        )

    def export_student_controller_file(self, filepath: str, student_id: str = "AI_RL001", student_name: str = "ARS_ResidualRL"):
        """학습된 RL 제어기를 시뮬레이터에서 바로 실행 가능한 독립 .py 파일로 내보내기."""
        code = f'''"""AI 강화학습(ARS-Residual RL) 자동 설계 도립진자 제어기."""
import numpy as np

STUDENT_ID = {student_id!r}
STUDENT_NAME = {student_name!r}
CONTROLLER_TYPE = "AI 강화학습 제어기 (ARS-Residual RL)"

K_BASE = np.array({self.K_base.tolist()!r}, dtype=float)
K_RES = np.array({self.K_res.tolist()!r}, dtype=float)
W1 = np.array({self.W1.tolist()!r}, dtype=float)
B1 = np.array({self.b1.tolist()!r}, dtype=float)
W2 = np.array({self.W2.tolist()!r}, dtype=float)
STATE_SCALE = np.array({self.STATE_SCALE.tolist()!r}, dtype=float)
RESIDUAL_SCALE = {self.residual_scale!r}


class StudentController:
    def reset(self):
        pass

    def compute_control(self, t, state, x_ref, dt):
        err = np.array([state[0] - x_ref, state[1], state[2], state[3]], dtype=float)
        u_base = float(-np.dot(K_BASE, err))
        e_norm = np.clip(err / STATE_SCALE, -3.0, 3.0)
        h_pos = np.tanh(W1 @ e_norm + B1)
        h_neg = np.tanh(-W1 @ e_norm + B1)
        u_nn = float(np.dot(W2, 0.5 * (h_pos - h_neg)))
        u_lin_res = float(-np.dot(K_RES, err))
        return float(np.clip(u_base + u_lin_res + RESIDUAL_SCALE * np.tanh(u_nn), -20.0, 20.0))
'''
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(code)


@dataclass
class RLTrainingResult:
    controller: ResidualRLController
    history_rewards: list[float]
    baseline_reward: float
    best_reward: float
    elapsed_s: float
    iterations: int
    seed: int


class ResidualRLTrainer:
    """Augmented Random Search (ARS V2-t) 기반 비선형 잔차 정책 학습기.

    학습 태스크(Domain Randomization):
    - 표준 S1(15°), S2(0.5m), S3(12N 외란)
    - 대각도 복원(25°, 30°), 강외란(18N), 질량/길이 섭동(±15%)
    """

    def __init__(
        self,
        plant: InvertedPendulumPlant | None = None,
        hidden_dim: int = 8,
        dt: float = 0.01,
        sim_duration: float = 5.0,
        seed: int = 42,
    ):
        self.plant = plant or InvertedPendulumPlant()
        self.hidden_dim = int(hidden_dim)
        self.dt = float(dt)
        self.sim_duration = float(sim_duration)
        self.seed = int(seed)
        self.K_base = solve_lqr_gain(self.plant, include_damping=True)
        self._tasks = self._build_training_tasks()

    def _build_training_tasks(self) -> list[dict]:
        p = self.plant
        # 학습용 다중 초기조건/외란/파라미터 섭동 태스크 (평가용 시드와 분리됨)
        return [
            {"plant": p, "theta0_deg": 15.0, "x_ref": 0.0, "dist": 0.0, "weight": 1.2},
            {"plant": p, "theta0_deg": 0.0, "x_ref": 0.5, "dist": 0.0, "weight": 1.2},
            {"plant": p, "theta0_deg": 0.0, "x_ref": 0.0, "dist": 12.0, "weight": 1.2},
            {"plant": p, "theta0_deg": 26.0, "x_ref": 0.0, "dist": 0.0, "weight": 1.5},
            {"plant": p, "theta0_deg": -24.0, "x_ref": 0.3, "dist": 0.0, "weight": 1.2},
            {"plant": p, "theta0_deg": 0.0, "x_ref": 0.0, "dist": 18.0, "weight": 1.5},
            # 파라미터 섭동 (+15% 무거운 진자, 짧은/긴 길이)
            {
                "plant": InvertedPendulumPlant(M=p.M * 1.15, m=p.m * 1.15, b=p.b * 0.85, l=p.l * 1.12, I=p.I * 1.15),
                "theta0_deg": 20.0, "x_ref": 0.4, "dist": 10.0, "weight": 1.2,
            },
            {
                "plant": InvertedPendulumPlant(M=p.M * 0.85, m=p.m * 0.85, b=p.b * 1.15, l=p.l * 0.88, I=p.I * 0.85),
                "theta0_deg": -20.0, "x_ref": -0.4, "dist": -10.0, "weight": 1.2,
            },
        ]

    def evaluate_policy(self, theta: np.ndarray) -> float:
        ctrl = ResidualRLController.from_flat_params(self.K_base, theta, hidden_dim=self.hidden_dim)
        steps = int(round(self.sim_duration / self.dt))
        total_reward = 0.0
        total_w = 0.0

        for task in self._tasks:
            plant = task["plant"]
            state = np.array([0.0, 0.0, np.deg2rad(task["theta0_deg"]), 0.0], dtype=float)
            x_ref = task["x_ref"]
            dist_amp = task["dist"]
            ep_cost = 0.0
            survived = steps
            prev_u = 0.0

            for step in range(steps):
                t = step * self.dt
                u_dist = dist_amp if (dist_amp != 0.0 and 1.5 <= t <= 1.6) else 0.0
                u = ctrl.compute(t, state, x_ref, self.dt)
                state, u_sat = plant.step_rk4(state, u, u_dist, self.dt)

                e_x = state[0] - x_ref
                th = state[2]
                du = u_sat - prev_u
                prev_u = u_sat
                # 빠른 수렴 + 저오버슈트 + 부드러운 제어 입력(채터링 억제) 보상
                time_weight = 1.0 + 1.5 * (t / self.sim_duration)
                ep_cost += time_weight * (
                    18.0 * (e_x**2) + 1.5 * (state[1]**2)
                    + 90.0 * (th**2) + 2.0 * (state[3]**2)
                    + 0.008 * (u_sat**2) + 0.02 * (du**2)
                ) * self.dt

                if abs(state[2]) > plant.fail_angle or abs(state[0]) > plant.x_max:
                    survived = step
                    ep_cost += 400.0 + 300.0 * (1.0 - step / steps)
                    break

            ep_reward = 200.0 * (survived / steps) - ep_cost
            total_reward += task["weight"] * ep_reward
            total_w += task["weight"]

        return float(total_reward / max(total_w, 1e-9))

    def train(
        self,
        iterations: int = 35,
        n_directions: int = 12,
        n_elites: int = 6,
        noise_std: float = 0.18,
        step_size: float = 0.08,
        progress_cb=None,
    ) -> RLTrainingResult:
        """ARS V2-t 정책 학습 실행."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        param_dim = self.hidden_dim * 4 + self.hidden_dim + self.hidden_dim + 4

        theta = np.zeros(param_dim, dtype=float)
        # 작은 초기 가중치로 대칭성 깨기 (W2=0, K_res=0이므로 초기 출력은 정확히 LQR과 동일)
        n_w1 = self.hidden_dim * 4
        theta[:n_w1] = rng.normal(0.0, 0.35, size=n_w1)

        baseline_reward = self.evaluate_policy(theta)
        best_theta = theta.copy()
        best_reward = baseline_reward
        history = [baseline_reward]

        for it in range(1, iterations + 1):
            # 점진적 탐색 노이즈 감쇠
            cur_std = noise_std * (0.985 ** (it - 1))
            deltas = rng.normal(0.0, 1.0, size=(n_directions, param_dim))
            # 선형 잔차 K_res는 스케일이 다르므로 탐색 보폭 조정
            scale_vec = np.ones(param_dim, dtype=float)
            scale_vec[-4:] = 8.0

            r_pos = np.empty(n_directions, dtype=float)
            r_neg = np.empty(n_directions, dtype=float)
            for k in range(n_directions):
                d = deltas[k] * (cur_std * scale_vec)
                r_pos[k] = self.evaluate_policy(theta + d)
                r_neg[k] = self.evaluate_policy(theta - d)
                if r_pos[k] > best_reward:
                    best_reward = float(r_pos[k])
                    best_theta = (theta + d).copy()
                if r_neg[k] > best_reward:
                    best_reward = float(r_neg[k])
                    best_theta = (theta - d).copy()

            max_r = np.maximum(r_pos, r_neg)
            elite_idx = np.argsort(max_r)[-n_elites:]
            sigma_r = float(np.std(np.concatenate([r_pos[elite_idx], r_neg[elite_idx]])))
            if sigma_r > 1e-8:
                grad = np.zeros(param_dim, dtype=float)
                for idx in elite_idx:
                    grad += (r_pos[idx] - r_neg[idx]) * (deltas[idx] * scale_vec)
                theta = theta + (step_size / (n_elites * sigma_r)) * grad

            cur_reward = self.evaluate_policy(theta)
            if cur_reward > best_reward:
                best_reward = float(cur_reward)
                best_theta = theta.copy()
            history.append(best_reward)
            if progress_cb is not None:
                progress_cb(it, iterations, best_reward)

        best_ctrl = ResidualRLController.from_flat_params(self.K_base, best_theta, hidden_dim=self.hidden_dim)
        return RLTrainingResult(
            controller=best_ctrl,
            history_rewards=history,
            baseline_reward=float(baseline_reward),
            best_reward=float(best_reward),
            elapsed_s=round(time.perf_counter() - t0, 3),
            iterations=iterations,
            seed=self.seed,
        )
