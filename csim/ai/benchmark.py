"""기존 제어 방식 vs AI 방식의 동일 조건 정량 비교 벤치마크 프레임워크.

특징:
- 학습(train_seed=42)과 평가(eval_seed=2026) 환경·초기조건·외란·섭동을 엄격히 분리
- 다중 초기조건(최대 ±30°), 강외란(최대 ±20N), 플랜트 파라미터 섭동(±18%) N=30 시나리오
- 성공률, 정착시간, 최대 각도 오버슈트, 안정성(생존율), 제어에너지, 실행시간의
  평균(mean), 표준편차(std), 95% 신뢰구간(CI95)을 산출하고 CSV로 저장
"""
import csv
import math
import os
import time
import numpy as np

from ..builtin import BuiltinControllers
from ..engine import BatchSimulationEngine
from ..plant import InvertedPendulumPlant
from .optimizer import BayesianControllerOptimizer, _ParamAdapter
from .rl_controller import ResidualRLTrainer


def _mean_std_ci95(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return mean, std, ci95


def generate_eval_scenarios(n_trials: int = 30, eval_seed: int = 2026) -> list[dict]:
    """학습 태스크와 분리된 평가 전용 다중 초기조건·외란·섭동 시나리오 생성."""
    rng = np.random.default_rng(eval_seed)
    base = InvertedPendulumPlant()
    scenarios = []
    for i in range(n_trials):
        # 3가지 난이도 그룹 혼합: 일반(10), 대각도/강외란(10), 복합 파라미터 섭동(10)
        tier = i % 3
        if tier == 0:
            th0 = float(rng.uniform(-22.0, 22.0))
            xref = float(rng.uniform(-0.5, 0.5))
            dist = float(rng.choice([-1.0, 1.0]) * rng.uniform(8.0, 14.0))
            scale = rng.uniform(0.95, 1.05, size=5)
        elif tier == 1:
            th0 = float(rng.choice([-1.0, 1.0]) * rng.uniform(22.0, 31.0))
            xref = float(rng.uniform(-0.4, 0.4))
            dist = float(rng.choice([-1.0, 1.0]) * rng.uniform(14.0, 20.0))
            scale = rng.uniform(0.92, 1.08, size=5)
        else:
            th0 = float(rng.uniform(-26.0, 26.0))
            xref = float(rng.uniform(-0.6, 0.6))
            dist = float(rng.choice([-1.0, 1.0]) * rng.uniform(12.0, 18.0))
            scale = rng.uniform(0.82, 1.18, size=5)

        plant = InvertedPendulumPlant(
            M=base.M * scale[0],
            m=base.m * scale[1],
            b=base.b * scale[2],
            l=base.l * scale[3],
            I=base.I * scale[4],
        )
        scenarios.append({
            "trial": i + 1,
            "tier": ("표준변동", "대각도·강외란", "파라미터섭동")[tier],
            "plant": plant,
            "theta0_deg": th0,
            "x_ref": xref,
            "dist_amp": dist,
            "dist_t": float(rng.uniform(1.5, 3.0)),
        })
    return scenarios


def evaluate_controller_on_suite(adapter, scenarios: list[dict], dt: float = 0.01, sim_duration: float = 8.0) -> dict:
    """단일 제어기를 다중 평가 시나리오에서 실행해 정량 통계 지표 산출."""
    steps = int(round(sim_duration / dt))
    successes = []
    survivals = []
    ts_list = []
    max_th_list = []
    energy_list = []
    exec_ms_list = []

    for sc in scenarios:
        plant = sc["plant"]
        state = np.array([0.0, 0.0, np.deg2rad(sc["theta0_deg"]), 0.0], dtype=float)
        x_ref = sc["x_ref"]
        dist_amp = sc["dist_amp"]
        dist_t = sc["dist_t"]

        adapter.reset()
        t_arr, x_arr, th_deg_arr, u_arr = [], [], [], []
        failed = False
        t0 = time.perf_counter()

        for step in range(steps):
            t = step * dt
            t_arr.append(t)
            x_arr.append(state[0])
            th_deg_arr.append(np.rad2deg(state[2]))

            u_dist = dist_amp if (dist_t <= t <= dist_t + 0.1) else 0.0
            u_raw = adapter.compute(t, state, x_ref, dt)
            if not np.isfinite(u_raw):
                failed = True
                u_arr.append(0.0)
                break
            state, u_sat = plant.step_rk4(state, u_raw, u_dist, dt)
            u_arr.append(u_sat)
            if abs(state[2]) > plant.fail_angle or abs(state[0]) > plant.x_max:
                failed = True
                break

        exec_ms_list.append((time.perf_counter() - t0) * 1000.0)
        t_np = np.asarray(t_arr, dtype=float)
        x_np = np.asarray(x_arr, dtype=float)
        th_np = np.asarray(th_deg_arr, dtype=float)
        u_np = np.asarray(u_arr, dtype=float)

        surv = len(t_np) / steps
        survivals.append(surv * 100.0)
        max_th_list.append(float(np.max(np.abs(th_np))) if len(th_np) else 90.0)
        energy_list.append(float(np.sum(u_np**2) * dt))

        settled_mask = (np.abs(th_np) <= 1.5) & (np.abs(x_np - x_ref) <= 0.03)
        unsettled = np.where(~settled_mask)[0]
        if failed or len(unsettled) == 0 and failed:
            ts = float("inf")
        elif len(unsettled) == 0:
            ts = 0.0
        elif unsettled[-1] == len(t_np) - 1:
            ts = float("inf")
        else:
            ts = float(t_np[unsettled[-1]])

        ok = (not failed) and (abs(th_np[-1]) <= 2.0) and (abs(x_np[-1] - x_ref) <= 0.05)
        successes.append(100.0 if ok else 0.0)
        if np.isfinite(ts):
            ts_list.append(ts)

    # 표준 3대 시나리오 점수도 함께 측정
    std_engine = BatchSimulationEngine(dt=dt, sim_duration=sim_duration)
    _, _, _, std_score = std_engine.run_scenarios(adapter)

    succ_m, succ_s, succ_ci = _mean_std_ci95(successes)
    surv_m, surv_s, surv_ci = _mean_std_ci95(survivals)
    ts_m, ts_s, ts_ci = _mean_std_ci95(ts_list)
    th_m, th_s, th_ci = _mean_std_ci95(max_th_list)
    en_m, en_s, en_ci = _mean_std_ci95(energy_list)
    ex_m, ex_s, ex_ci = _mean_std_ci95(exec_ms_list)

    return {
        "std_3scen_score": round(float(std_score), 1),
        "success_rate_mean": round(succ_m, 2),
        "success_rate_std": round(succ_s, 2),
        "success_rate_ci95": round(succ_ci, 2),
        "stability_surv_mean": round(surv_m, 2),
        "stability_surv_ci95": round(surv_ci, 2),
        "settling_ts_mean": round(ts_m, 3) if np.isfinite(ts_m) else float("inf"),
        "settling_ts_std": round(ts_s, 3) if np.isfinite(ts_s) else float("nan"),
        "settling_ts_ci95": round(ts_ci, 3) if np.isfinite(ts_ci) else float("nan"),
        "max_theta_mean": round(th_m, 2),
        "max_theta_std": round(th_s, 2),
        "max_theta_ci95": round(th_ci, 2),
        "energy_mean": round(en_m, 1),
        "exec_ms_mean": round(ex_m, 3),
        "exec_ms_std": round(ex_s, 3),
        "n_trials": len(scenarios),
        "n_settled": len(ts_list),
    }


class _BuiltinWrap:
    def __init__(self, mode: str, dt: float = 0.01):
        self.bc = BuiltinControllers(dt=dt)
        self.mode = mode
    def reset(self):
        self.bc.reset()
    def compute(self, t, state, x_ref, dt):
        return self.bc.compute(self.mode, t, state, x_ref, dt)


def run_full_ai_benchmark(
    n_eval_trials: int = 30,
    train_seed: int = 42,
    eval_seed: int = 2026,
    rl_iterations: int = 25,
    bo_init: int = 10,
    bo_iter: int = 20,
    csv_path: str | None = None,
) -> dict:
    """기존 제어기 4종 vs AI 제어기 3종(BO-PID, BO-StateSpace, ARS-Residual RL) 정량 비교 실행."""
    eval_scenarios = generate_eval_scenarios(n_trials=n_eval_trials, eval_seed=eval_seed)

    # 1) AI 제어기 학습 (학습 시드 고정, 평가 시나리오 미접근)
    bo = BayesianControllerOptimizer(seed=train_seed)
    bo_pid_res = bo.optimize("pid", n_init=bo_init, n_iter=bo_iter)
    bo_ss_res = bo.optimize("state_space", n_init=bo_init, n_iter=bo_iter)

    rl_trainer = ResidualRLTrainer(seed=train_seed)
    rl_res = rl_trainer.train(iterations=rl_iterations, n_directions=10, n_elites=5)

    bo_pid_vec = [bo_pid_res.best_params[k] for k in bo.PARAM_SPECS["pid"]["names"]]
    bo_ss_vec = [bo_ss_res.best_params[k] for k in bo.PARAM_SPECS["state_space"]["names"]]

    candidates = [
        ("기존_PID", "Baseline", _BuiltinWrap(BuiltinControllers.MODE_PID)),
        ("기존_극점배치(PP)", "Baseline", _BuiltinWrap(BuiltinControllers.MODE_PP)),
        ("기존_근궤적(RLocus)", "Baseline", _BuiltinWrap(BuiltinControllers.MODE_RL)),
        ("기존_LQR(기준정답)", "Baseline", _BuiltinWrap(BuiltinControllers.MODE_LQR)),
        ("AI_BO_최적화_PID", "AI (Bayesian Opt)", _ParamAdapter("pid", np.array(bo_pid_vec))),
        ("AI_BO_최적화_상태피드백", "AI (Bayesian Opt)", _ParamAdapter("state_space", np.array(bo_ss_vec))),
        ("AI_강화학습_ResidualRL", "AI (ARS-Residual RL)", rl_res.controller),
    ]

    rows = []
    for name, category, adapter in candidates:
        stats = evaluate_controller_on_suite(adapter, eval_scenarios)
        row = {"controller": name, "category": category, **stats}
        rows.append(row)

    if csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return {
        "rows": rows,
        "bo_pid": bo_pid_res,
        "bo_ss": bo_ss_res,
        "rl_result": rl_res,
        "eval_seed": eval_seed,
        "train_seed": train_seed,
        "n_eval_trials": n_eval_trials,
    }
