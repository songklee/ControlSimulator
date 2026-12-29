"""AI 기반 제어기 파라미터 자동 최적화 모듈 (Gaussian Process Bayesian Optimization).

대상 제어기 유형:
- 'pid'         : 이중 루프 PID 제어기 [Kp_th, Ki_th, Kd_th, Kp_x, Ki_x, Kd_x]
- 'state_space' : 상태피드백 게인 K = [k1, k2, k3, k4]
- 'root_locus'  : 이중 루프 진상 보상기 [z_th, p_th, K_th, z_x, p_x, K_x]

Gaussian Process (Matérn 5/2 커널) 서로게이트 + Expected Improvement(EI) 획득함수로
적은 시뮬레이션 횟수(30~60회) 안에 비선형 3대 시나리오 + 외란 강건성을 동시 최적화합니다.
"""
from dataclasses import dataclass
import time
import warnings
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from ..engine import BatchSimulationEngine
from ..filters import TustinDiscreteFilter, zpk_to_ba
from ..plant import InvertedPendulumPlant


@dataclass
class OptimizationResult:
    controller_type: str
    best_params: dict
    initial_score: float
    best_score: float
    initial_metrics: dict
    best_metrics: dict
    history_scores: list[float]
    evaluations: int
    elapsed_s: float
    seed: int


class _ParamAdapter:
    """최적화 파라미터 벡터를 시뮬레이터 adapter 인터페이스로 감싸는 래퍼."""

    def __init__(self, ctrl_type: str, params: np.ndarray, dt: float = 0.01):
        self.ctrl_type = ctrl_type
        self.params = np.asarray(params, dtype=float)
        self.dt = dt
        self.int_th = 0.0
        self.int_x = 0.0
        self.f_th = None
        self.f_x = None
        if ctrl_type == "root_locus":
            z_th, p_th, k_th, z_x, p_x, k_x = self.params
            b_th, a_th = zpk_to_ba([z_th], [max(p_th, z_th + 1.0)], k_th)
            b_x, a_x = zpk_to_ba([z_x], [max(p_x, z_x + 1.0)], k_x)
            self.f_th = TustinDiscreteFilter(b_th, a_th, dt=dt)
            self.f_x = TustinDiscreteFilter(b_x, a_x, dt=dt)

    def reset(self):
        self.int_th = 0.0
        self.int_x = 0.0
        if self.f_th is not None:
            self.f_th.reset()
        if self.f_x is not None:
            self.f_x.reset()

    def compute(self, t: float, state: np.ndarray, x_ref: float, dt: float) -> float:
        x, x_dot, theta, theta_dot = state
        e_x = x - x_ref
        if self.ctrl_type == "pid":
            kp_th, ki_th, kd_th, kp_x, ki_x, kd_x = self.params
            self.int_th = float(np.clip(self.int_th + theta * dt, -0.5, 0.5))
            self.int_x = float(np.clip(self.int_x + e_x * dt, -1.0, 1.0))
            return float(
                kp_th * theta + ki_th * self.int_th + kd_th * theta_dot
                + kp_x * e_x + ki_x * self.int_x + kd_x * x_dot
            )
        if self.ctrl_type == "state_space":
            err = np.array([e_x, x_dot, theta, theta_dot], dtype=float)
            return float(-np.dot(self.params, err))
        if self.ctrl_type == "root_locus":
            return float(self.f_th.step(theta, dt) + self.f_x.step(e_x, dt))
        raise ValueError(f"지원하지 않는 제어기 유형: {self.ctrl_type}")


class BayesianControllerOptimizer:
    """Gaussian Process + Expected Improvement 기반 제어기 파라미터 자동 최적화기."""

    PARAM_SPECS = {
        "pid": {
            "names": ["Kp_theta", "Ki_theta", "Kd_theta", "Kp_x", "Ki_x", "Kd_x"],
            "bounds": [
                (35.0, 110.0),
                (0.0, 12.0),
                (6.0, 22.0),
                (5.0, 35.0),
                (0.0, 6.0),
                (6.0, 28.0),
            ],
            "default_init": [65.0, 10.0, 11.5, 12.0, 2.5, 11.0],  # 기존 내장 PID
        },
        "state_space": {
            "names": ["K1_x", "K2_xdot", "K3_theta", "K4_thetadot"],
            "bounds": [
                (-35.0, -3.0),
                (-30.0, -4.0),
                (-120.0, -30.0),
                (-25.0, -4.0),
            ],
            "default_init": [-7.3420, -9.1550, -49.8520, -8.2140],  # 기존 내장 Pole Placement
        },
        "root_locus": {
            "names": ["z_theta", "p_theta", "K_theta", "z_x", "p_x", "K_x"],
            "bounds": [
                (2.0, 12.0),
                (25.0, 100.0),
                (300.0, 1200.0),
                (0.3, 4.0),
                (20.0, 80.0),
                (200.0, 1000.0),
            ],
            "default_init": [5.5, 60.0, 720.0, 1.1, 50.0, 600.0],
        },
    }

    def __init__(
        self,
        plant: InvertedPendulumPlant | None = None,
        dt: float = 0.01,
        sim_duration: float = 8.0,
        seed: int = 42,
    ):
        self.plant = plant or InvertedPendulumPlant()
        self.engine = BatchSimulationEngine(dt=dt, sim_duration=sim_duration)
        self.engine.plant = self.plant
        self.seed = int(seed)

    def _evaluate_objective(self, ctrl_type: str, x_vec: np.ndarray) -> tuple[float, float, dict]:
        """목적함수(최대화): 3대 시나리오 총점 + 정착시간 단축·오버슈트·에너지 연속 보너스."""
        adapter = _ParamAdapter(ctrl_type, x_vec, dt=self.engine.dt)
        metrics, _, _, total_score = self.engine.run_scenarios(adapter)

        # 동점(100점) 구간에서도 더 빠르고 부드러운 제어기를 선별하도록 연속 복합 목적함수 구성
        ts_vals = [m["Ts"] if np.isfinite(m["Ts"]) else 10.0 for m in metrics.values()]
        avg_ts = float(np.mean(ts_vals))
        max_th = float(max(m["max_theta_deg"] for m in metrics.values()))
        avg_energy = float(np.mean([m["energy"] for m in metrics.values()]))
        all_ok = all(m["failed_reason"] is None for m in metrics.values())

        bonus = 0.0
        if all_ok:
            bonus = (
                max(0.0, 6.0 - avg_ts) * 2.5
                - max(0.0, max_th - 15.0) * 0.25
                - min(avg_energy, 500.0) * 0.005
            )
        objective = float(total_score + bonus)
        return objective, float(total_score), metrics

    @staticmethod
    def _expected_improvement(X_cand: np.ndarray, gp: GaussianProcessRegressor, best_y: float, xi: float = 0.05) -> np.ndarray:
        mu, sigma = gp.predict(X_cand, return_std=True)
        sigma = np.maximum(sigma, 1e-9)
        imp = mu - best_y - xi
        Z = imp / sigma
        ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        ei[sigma < 1e-8] = 0.0
        return ei

    def optimize(
        self,
        ctrl_type: str = "pid",
        init_params: list[float] | None = None,
        n_init: int = 12,
        n_iter: int = 24,
        progress_cb=None,
    ) -> OptimizationResult:
        """Gaussian Process Bayesian Optimization 실행."""
        if ctrl_type not in self.PARAM_SPECS:
            raise ValueError(f"지원하지 않는 최적화 대상: {ctrl_type}")

        t0 = time.perf_counter()
        spec = self.PARAM_SPECS[ctrl_type]
        names = spec["names"]
        bounds = np.asarray(spec["bounds"], dtype=float)
        lo, hi = bounds[:, 0], bounds[:, 1]
        dim = len(names)
        rng = np.random.default_rng(self.seed)

        x0 = np.asarray(init_params if init_params is not None else spec["default_init"], dtype=float)
        x0 = np.clip(x0, lo, hi)

        def to_unit(x):
            return (x - lo) / (hi - lo)

        def from_unit(u):
            return lo + u * (hi - lo)

        X_obs = []
        y_obs = []
        score_history = []

        # 0) 초기 기준점 평가
        init_obj, init_score, init_metrics = self._evaluate_objective(ctrl_type, x0)
        X_obs.append(to_unit(x0))
        y_obs.append(init_obj)
        best_x = x0.copy()
        best_obj = init_obj
        best_score = init_score
        best_metrics = init_metrics
        score_history.append(best_score)

        # 1) 라틴 하이퍼큐브 유사 초기 탐색
        total_evals = 1 + n_init + n_iter
        for i in range(n_init):
            u_rand = (np.arange(dim) * 0.0) + rng.uniform(0.0, 1.0, size=dim)
            # 초기점 주변 탐색 + 전역 탐색 혼합
            if i < n_init // 3:
                u_cand = np.clip(to_unit(x0) + rng.normal(0.0, 0.2, size=dim), 0.0, 1.0)
            else:
                u_cand = u_rand
            x_cand = from_unit(u_cand)
            obj, sc, met = self._evaluate_objective(ctrl_type, x_cand)
            X_obs.append(u_cand)
            y_obs.append(obj)
            if obj > best_obj:
                best_obj, best_score, best_x, best_metrics = obj, sc, x_cand.copy(), met
            score_history.append(best_score)
            if progress_cb is not None:
                progress_cb(len(X_obs), total_evals, best_score)

        # 2) GP-EI 반복 최적화
        kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(length_scale=np.ones(dim), nu=2.5) + WhiteKernel(
            noise_level=1e-2, noise_level_bounds=(1e-5, 1e1)
        )

        for _ in range(n_iter):
            X_arr = np.asarray(X_obs, dtype=float)
            y_arr = np.asarray(y_obs, dtype=float)
            y_mean = float(np.mean(y_arr))
            y_std = float(np.std(y_arr)) or 1.0
            y_norm = (y_arr - y_mean) / y_std

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, random_state=self.seed, n_restarts_optimizer=1)
                gp.fit(X_arr, y_norm)

            # 후보 생성: 전역 균등 + 현재 최적점 주변 국소 정밀 탐색
            u_global = rng.uniform(0.0, 1.0, size=(1200, dim))
            u_local = np.clip(to_unit(best_x) + rng.normal(0.0, 0.10, size=(600, dim)), 0.0, 1.0)
            U_cand = np.vstack([u_global, u_local])
            ei = self._expected_improvement(U_cand, gp, float(np.max(y_norm)), xi=0.05)
            u_next = U_cand[int(np.argmax(ei))]
            x_next = from_unit(u_next)

            obj, sc, met = self._evaluate_objective(ctrl_type, x_next)
            X_obs.append(u_next)
            y_obs.append(obj)
            if obj > best_obj:
                best_obj, best_score, best_x, best_metrics = obj, sc, x_next.copy(), met
            score_history.append(best_score)
            if progress_cb is not None:
                progress_cb(len(X_obs), total_evals, best_score)

        best_dict = {name: round(float(val), 4) for name, val in zip(names, best_x)}
        return OptimizationResult(
            controller_type=ctrl_type,
            best_params=best_dict,
            initial_score=round(init_score, 1),
            best_score=round(best_score, 1),
            initial_metrics=init_metrics,
            best_metrics=best_metrics,
            history_scores=score_history,
            evaluations=len(X_obs),
            elapsed_s=round(time.perf_counter() - t0, 3),
            seed=self.seed,
        )
