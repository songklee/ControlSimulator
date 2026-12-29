"""Phase 6 AI 성능 검증 재현 실행 스크립트.

실행:
    python tools/run_ai_experiments.py

산출물:
    - docs/ai_benchmark_results.csv  : 기존 vs AI 제어기 30-시나리오 통계 비교 (평균/표준편차/95% CI)
    - docs/ml_predictor_results.csv  : Early-Horizon ML 성능 예측기 Train/Test & 5-Fold CV 결과
    - docs/ai_anomaly_results.csv    : test_submissions AI 이상탐지 및 위험도 분석 결과
    - docs/ai_experiment_summary.json: 전체 실험 요약 JSON
"""
import csv
import json
import os
import sys
import time

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

from csim.ai.advisor import generate_batch_ai_summary
from csim.ai.benchmark import run_full_ai_benchmark
from csim.ai.predictor import EarlyPerformancePredictor, generate_synthetic_controller_dataset
from csim.engine import BatchSimulationEngine


def main():
    docs_dir = os.path.join(PROJECT_DIR, "docs")
    os.makedirs(docs_dir, exist_ok=True)

    print("=== [실험 1] 기존 방식 vs AI 방식 제어기 정량 비교 (N=30 다중 초기조건/외란/섭동) ===")
    bench_csv = os.path.join(docs_dir, "ai_benchmark_results.csv")
    bench = run_full_ai_benchmark(
        n_eval_trials=30,
        train_seed=42,
        eval_seed=2026,
        rl_iterations=30,
        bo_init=12,
        bo_iter=24,
        csv_path=bench_csv,
    )
    for row in bench["rows"]:
        print(
            f"  {row['controller']:<24} | 3대={row['std_3scen_score']:5.1f} | "
            f"성공률={row['success_rate_mean']:5.1f}%±{row['success_rate_ci95']:4.1f} | "
            f"안정성={row['stability_surv_mean']:5.1f}% | "
            f"Ts={row['settling_ts_mean']:5.2f}±{row['settling_ts_ci95']:4.2f}s | "
            f"maxθ={row['max_theta_mean']:5.1f}°±{row['max_theta_ci95']:4.1f} | "
            f"t={row['exec_ms_mean']:.2f}ms"
        )
    print(f"  -> 저장 완료: {bench_csv}")

    # 학습된 RL 제어기 파일도 예시로 저장
    rl_export = os.path.join(docs_dir, "ai_residual_rl_best_controller.py")
    bench["rl_result"].controller.export_student_controller_file(rl_export)
    print(f"  -> RL 제어기 내보내기 완료: {rl_export}")

    print("\n=== [실험 2] Early-Horizon ML 성능 예측기 (0.8s 초기응답 -> 8.0s 최종성능 예측) ===")
    t0 = time.perf_counter()
    X, y_score, y_cls = generate_synthetic_controller_dataset(n_samples=200, seed=42)
    predictor = EarlyPerformancePredictor(horizon_s=0.8, seed=42)
    ml_rep = predictor.fit_and_evaluate(X, y_score, y_cls, test_size=0.30)
    ml_rep["dataset_gen_s"] = round(time.perf_counter() - t0, 2)
    ml_csv = os.path.join(docs_dir, "ml_predictor_results.csv")
    with open(ml_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(ml_rep.keys()))
        w.writeheader()
        w.writerow(ml_rep)
    print(
        f"  Train={ml_rep['n_train']}, Test={ml_rep['n_test']} | "
        f"5-Fold CV R2={ml_rep['cv_r2_mean']:.4f}±{ml_rep['cv_r2_std']:.4f} | "
        f"Test R2={ml_rep['test_r2']:.4f}, MAE={ml_rep['test_mae']:.2f}, RMSE={ml_rep['test_rmse']:.2f} | "
        f"Acc={ml_rep['test_acc']*100:.1f}%, F1={ml_rep['test_f1_macro']:.4f} | "
        f"Infer={ml_rep['infer_ms_per_sample']:.3f}ms/sample"
    )
    print(f"  -> 저장 완료: {ml_csv}")

    print("\n=== [실험 3] 병렬 워커 가속 및 AI 이상탐지/자연어 진단 (test_submissions) ===")
    ts_dir = os.path.join(PROJECT_DIR, "test_submissions")
    t1 = time.perf_counter()
    recs_seq = BatchSimulationEngine(timeout=15.0, max_workers=1).run_folder(ts_dir)
    t_seq = round(time.perf_counter() - t1, 2)

    t2 = time.perf_counter()
    recs_par = BatchSimulationEngine(timeout=15.0, max_workers=4).run_folder(ts_dir)
    t_par = round(time.perf_counter() - t2, 2)

    ai_sum = generate_batch_ai_summary(recs_par)
    anom_csv = os.path.join(docs_dir, "ai_anomaly_results.csv")
    with open(anom_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["filename", "status", "total_score", "anomaly_type", "anomaly_label", "risk_score", "chattering_index", "saturation_ratio", "max_overshoot_theta"])
        for it in ai_sum["per_file"]:
            ft = it["features"]
            w.writerow([
                it["filename"], it["status"], it["total_score"],
                it["anomaly_type"], it["anomaly_label"], it["risk_score"],
                ft["chattering_index"], ft["saturation_ratio"], ft["max_overshoot_theta"],
            ])
    print(f"  순차(1 worker): {t_seq:.2f}s vs 병렬(4 workers): {t_par:.2f}s (가속 {t_seq/max(t_par,0.01):.2f}x)")
    print(ai_sum["summary_text"])
    print(f"  -> 저장 완료: {anom_csv}")

    summary_json = os.path.join(docs_dir, "ai_experiment_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "benchmark_rows": bench["rows"],
                "bo_pid_params": bench["bo_pid"].best_params,
                "bo_pid_improvement": {
                    "initial": bench["bo_pid"].initial_score,
                    "best": bench["bo_pid"].best_score,
                    "elapsed_s": bench["bo_pid"].elapsed_s,
                },
                "bo_ss_params": bench["bo_ss"].best_params,
                "rl_training": {
                    "baseline_reward": bench["rl_result"].baseline_reward,
                    "best_reward": bench["rl_result"].best_reward,
                    "iterations": bench["rl_result"].iterations,
                    "elapsed_s": bench["rl_result"].elapsed_s,
                },
                "ml_predictor": ml_rep,
                "parallel_speedup": {
                    "seq_s": t_seq,
                    "par4_s": t_par,
                    "speedup": round(t_seq / max(t_par, 0.01), 2),
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n전체 실험 요약 저장 완료: {summary_json}")


if __name__ == "__main__":
    main()
