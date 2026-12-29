"""
지정 폴더 내 도립 진자 제어기(.py / .py.py) 일괄 시뮬레이션 및 자동 검증·채점 프로그램

- GUI 모드: python folder_batch_simulator.py
- CLI 모드: python folder_batch_simulator.py --folder <경로> [--recursive] [--csv <경로>]
            [--report <경로>] [--timeout <초>]

학생 코드는 파일마다 별도 프로세스에서 실행되며 제한시간이 지나면 TIMEOUT 으로 기록합니다.
핵심 로직은 csim/ 패키지에 있습니다.
"""

import argparse
import multiprocessing
import os
import sys

if "--check-env" in sys.argv[1:]:
    from csim import env_check
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(errors="replace")
    _rep = env_check.check_environment()
    print(env_check.format_env_report(_rep))
    sys.exit(0 if _rep["ok"] else 1)

if __name__ == "__main__":
    from csim.bootstrap import ensure_dependencies
    # 누락 라이브러리는 사용자가 --auto-install 을 직접 준 경우에만 설치합니다 (기본: 설치하지 않고 안내만 출력).
    _auto = "--auto-install" in sys.argv[1:] and "--no-auto-install" not in sys.argv[1:]
    _is_gui = "--folder" not in sys.argv[1:] and "--ai-optimize" not in sys.argv[1:] and "--ai-benchmark" not in sys.argv[1:]
    if not ensure_dependencies(auto_install=_auto, gui_notify=_is_gui):
        sys.exit(1)

from csim import env_check, reporting, verdict
from csim.adapter import StudentControllerAdapter, parse_student_meta_from_filename, strip_repeated_py_ext
from csim.engine import DEFAULT_TIMEOUT, PROJECT_DIR, BatchSimulationEngine
from csim.filters import TustinDiscreteFilter, compute_lead_tf_coeffs, zpk_to_ba
from csim.plagiarism import PlagiarismAnalyzer
from csim.plant import (
    PLANT_MODE_AUTO,
    PLANT_MODE_LABELS,
    VALID_PLANT_MODES,
    InvertedPendulumPlant,
)


def run_cli(args):
    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        print(f"[오류] 폴더를 찾을 수 없습니다: {folder}", file=sys.stderr)
        return 1
    if not args.timeout > 0:
        print("[오류] --timeout 은 0보다 커야 합니다.", file=sys.stderr)
        return 1

    # 보안 가드는 의무 적용 (내부 OS Job Object 강제종료 테스트 전용 환경변수만 예외)
    safe_mode = os.environ.get("CSIM_TEST_ALLOW_UNSAFE") != "1"
    engine = BatchSimulationEngine(
        dt=0.01, sim_duration=args.duration,
        timeout=args.timeout, plant_mode=args.plant_mode,
        safe_mode=safe_mode, max_workers=args.workers,
        roster_path=args.roster,
    )
    files = engine.scan_python_files(folder, recursive=args.recursive)
    plant_desc = PLANT_MODE_LABELS.get(args.plant_mode, args.plant_mode)
    safe_desc = "ON(의무)" if safe_mode else "TEST-BYPASS"
    roster_desc = os.path.basename(args.roster) if args.roster else "미사용"
    print(f"대상 폴더: {folder}")
    print(
        f"발견된 제어기 파일 수: {len(files)}개 (recursive={args.recursive}) "
        f"| 플랜트: {plant_desc} | 명단대조: {roster_desc} | 보안가드: {safe_desc} | 워커: {args.workers} | 파일당 제한시간: {args.timeout:g}s\n"
    )

    if not files:
        return 0

    try:
        logger = reporting.RunLogger(args.log_dir)
    except OSError as e:
        print(f"[경고] 로그를 만들 수 없습니다: {e}", file=sys.stderr)
        logger = None

    header = (
        f"{'No':>3} | {'상태':<7} | {'학번':<10} | {'성명':<8} | "
        f"{'S1(Ts)':<11} | {'S2(Ts)':<11} | {'S3(Ts)':<11} | {'총점':>6} | {'등급':<3} | {'파일명 및 비고'}"
    )
    print(header)
    print("-" * len(header) + "-" * 30)

    def show(r):
        s1 = f"{r['s1_score']:4.1f}({r['s1_ts']})"
        s2 = f"{r['s2_score']:4.1f}({r['s2_ts']})"
        s3 = f"{r['s3_score']:4.1f}({r['s3_ts']})"
        print(
            f"{r['no']:>3} | {r['status']:<7} | {r['student_id']:<10} | {r['student_name']:<8} | "
            f"{s1:<11} | {s2:<11} | {s3:<11} | {r['total_score']:>6.1f} | {r['grade']:<3} | "
            f"{r['rel_path']} [{r['remarks']}]",
            flush=True,
        )

    try:
        records = engine.run_folder(
            folder,
            files=files,
            allow_sign_rescue=not args.no_sign_rescue,
            suppress_plots=True,
            record_cb=show,
            logger=logger,
        )
    except KeyboardInterrupt:
        print("\n[중지] 사용자가 실행을 중단했습니다.", file=sys.stderr)
        return 130
    finally:
        if logger is not None:
            logger.close()

    avg_sc = sum(r["total_score"] for r in records) / len(records)
    print("-" * 105)
    print(f"요약: 전체 {len(records)}개 | {verdict.format_counts(records)} | 평균 {avg_sc:.1f}점")
    if logger is not None:
        print(f"실행 로그: {logger.path}")

    try:
        if args.csv:
            csv_path = os.path.abspath(args.csv)
            engine.save_csv(records, csv_path)
            print(f"CSV 저장 완료: {csv_path}")
        if args.report:
            report_path = os.path.abspath(args.report)
            reporting.write_report(
                records, report_path, folder=folder,
                settings={
                    "파일당 제한시간(s)": engine.timeout,
                    "시뮬레이션 시간(s)": engine.sim_duration,
                    "플랜트 모드": PLANT_MODE_LABELS.get(engine.plant_mode, engine.plant_mode),
                },
            )
            print(f"보고서 저장 완료: {report_path}")

        if args.check_copy or args.copy_csv:
            _print_copy_check(files, folder, args.copy_csv)

        if args.export_dashboard:
            from csim.ai.html_reports import export_class_and_student_reports
            pairs, _ = PlagiarismAnalyzer().analyze_files(files, folder)
            out_res = export_class_and_student_reports(
                records, os.path.abspath(args.export_dashboard), plagiarism_pairs=pairs
            )
            print(f"수업 종합 대시보드 저장 완료: {out_res['dashboard_html']}")
            print(f"학생별 1:1 AI 피드백 리포트 {out_res['student_report_count']}개 저장: {out_res['student_reports_dir']}")

        if args.ai_analyze or args.ai_report:
            from csim.ai.advisor import generate_batch_ai_summary
            ai_summary = generate_batch_ai_summary(records)
            print("\n" + ai_summary["summary_text"])
            if args.ai_report:
                ai_rep_path = os.path.abspath(args.ai_report)
                with open(ai_rep_path, "w", encoding="utf-8") as f:
                    f.write(ai_summary["summary_text"] + "\n\n")
                    for item in ai_summary["per_file"]:
                        f.write(f"## {item['filename']} ({item['status']}, {item['total_score']}점)\n")
                        f.write(item["feedback_text"] + "\n\n")
                print(f"AI 분석 리포트 저장 완료: {ai_rep_path}")
    except OSError as e:
        print(f"[오류] 결과 파일 저장 실패: {e}", file=sys.stderr)
        return 1

    return 0


def _print_copy_check(files, folder, copy_csv):
    analyzer = PlagiarismAnalyzer()
    pairs, syntax_errs = analyzer.analyze_files(files, folder)
    flagged = [p for p in pairs if p["severity"] >= 1]
    print("\n=== 복사·유사도 검사 결과 (템플릿 제외 학생 수정 영역 기준) ===")
    if not flagged:
        print("복사 의심 파일 없음")
    else:
        p_hdr = f"{'판정':<14} | {'유형':<8} | {'파일 A':<32} | {'파일 B':<32} | {'수정유사':>7} | {'파라미터':>6} | {'비고'}"
        print(p_hdr)
        print("-" * len(p_hdr) + "-" * 25)
        for p in flagged:
            print(
                f"{p['verdict']:<14} | {p['category_label']:<8} | {p['file_a']:<32} | {p['file_b']:<32} | "
                f"{p['edit_sim']:>6.1f}% | {p['param_str']:>6} | {p['remarks']} ({p['origin_hint']})"
            )
    if syntax_errs:
        print("문법 오류 제외 파일:", ", ".join(e["rel_path"] for e in syntax_errs))
    if copy_csv:
        copy_csv_path = os.path.abspath(copy_csv)
        analyzer.save_csv(flagged if flagged else pairs, copy_csv_path)
        print(f"복사 검사 CSV 저장 완료: {copy_csv_path}")


def build_parser():
    parser = argparse.ArgumentParser(description="지정 폴더 내 도립 진자 제어기 일괄 시뮬레이션 프로그램")
    parser.add_argument("--folder", type=str, default="", help="일괄 시뮬레이션할 폴더 경로 (미지정 시 GUI 실행)")
    parser.add_argument("--recursive", action="store_true", help="하위 폴더까지 재귀 탐색")
    parser.add_argument("--csv", type=str, default="", help="결과를 저장할 CSV 파일 경로")
    parser.add_argument("--report", type=str, default="", help="결과를 저장할 Markdown 보고서 경로")
    parser.add_argument("--log-dir", type=str, default=os.path.join(PROJECT_DIR, "logs"), help="실행 로그 폴더")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                        help=f"제어기 파일 1개당 제한시간(초), 기본값 {DEFAULT_TIMEOUT:g}")
    parser.add_argument("--no-sign-rescue", action="store_true", help="각도(theta) 부호 반전 자동 보정 비활성화")
    parser.add_argument("--duration", type=float, default=8.0, help="시나리오당 시뮬레이션 시간(초), 기본값 8.0")
    parser.add_argument(
        "--plant-mode", type=str, choices=list(VALID_PLANT_MODES), default=PLANT_MODE_AUTO,
        help="물리 플랜트 선택 모드 (auto: 생성기 토큰 감지 시 개인화, personalized: 학번별 개인화 강제, standard: 표준 CTMS 고정)",
    )
    parser.add_argument("--check-copy", action="store_true", help="템플릿 제외 학생 수정 영역 복사·유사도 검사 실행")
    parser.add_argument("--copy-csv", type=str, default="", help="복사·유사도 검사 결과를 저장할 CSV 파일 경로")
    parser.add_argument("--safe-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--roster", type=str, default="", help="수강생 명단 CSV(학번, 성명) 경로 (학번 도용 탐지 및 실제 본인 플랜트 강제 채점)")
    parser.add_argument("--workers", type=int, default=1, help="병렬 격리 채점 워커 수 (기본값 1)")
    parser.add_argument("--check-env", action="store_true", help="설치 및 실행 환경 자동 점검 후 종료")
    parser.add_argument("--auto-install", action="store_true", help="누락 라이브러리가 있으면 pip로 설치 (기본은 설치하지 않고 안내만 출력)")
    parser.add_argument("--no-auto-install", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ai-analyze", action="store_true", help="일괄 채점 후 AI 이상탐지 및 자연어 진단 리포트 출력")
    parser.add_argument("--ai-report", type=str, default="", help="AI 진단 리포트를 저장할 Markdown 경로")
    parser.add_argument("--export-dashboard", type=str, default="", help="수업 종합 대시보드 HTML 및 학생별 1:1 AI 피드백 HTML을 저장할 폴더 경로")
    parser.add_argument(
        "--ai-optimize", type=str, choices=["pid", "state_space", "root_locus"], default="",
        help="AI Bayesian Optimization으로 지정 유형 제어기 파라미터 자동 최적화 실행",
    )
    parser.add_argument("--ai-benchmark", type=str, default="", help="기존 vs AI 방식 정량 비교 벤치마크 실행 후 지정 CSV에 저장")
    return parser


def main():
    # 콘솔 인코딩(cp949)에 없는 문자가 파일명·오류 메시지에 있어도 중단되지 않게 함
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args()

    if args.check_env:
        rep = env_check.check_environment()
        print(env_check.format_env_report(rep))
        sys.exit(0 if rep["ok"] else 1)

    if args.ai_optimize:
        from csim.ai.optimizer import BayesianControllerOptimizer
        opt = BayesianControllerOptimizer(seed=42)
        print(f"[AI 최적화] {args.ai_optimize} 제어기 Bayesian Optimization 시작...")
        res = opt.optimize(args.ai_optimize, n_init=10, n_iter=20)
        print(f"초기 점수: {res.initial_score:.1f} -> 최적화 점수: {res.best_score:.1f} ({res.elapsed_s:.2f}s, {res.evaluations}회 평가)")
        print("최적 파라미터:", res.best_params)
        sys.exit(0)

    if args.ai_benchmark:
        from csim.ai.benchmark import run_full_ai_benchmark
        csv_out = os.path.abspath(args.ai_benchmark)
        print(f"[AI 벤치마크] 기존 방식 vs AI 방식 정량 비교 실행 중...")
        res = run_full_ai_benchmark(csv_path=csv_out)
        for row in res["rows"]:
            print(
                f"{row['controller']:<24} | 3대점수={row['std_3scen_score']:5.1f} | "
                f"성공률={row['success_rate_mean']:5.1f}%±{row['success_rate_ci95']:4.1f} | "
                f"Ts={row['settling_ts_mean']:5.2f}s | maxθ={row['max_theta_mean']:5.1f}°"
            )
        print(f"벤치마크 CSV 저장 완료: {csv_out}")
        sys.exit(0)

    if args.folder:
        sys.exit(run_cli(args))

    from csim.gui_batch import run_gui
    run_gui()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
