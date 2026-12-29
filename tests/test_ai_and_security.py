"""신규 AI 모듈, 악성코드 보안 격리, 단조성 채점, 병렬 실행, 재현성, 환경 점검 종합 자동 테스트."""
import os
import subprocess
import sys

import numpy as np
import pytest

import conftest as c
from csim import env_check, security, verdict
from csim.adapter import parse_student_meta_from_filename, strip_repeated_py_ext
from csim.ai.advisor import generate_ai_feedback, generate_batch_ai_summary
from csim.ai.anomaly import AnomalyDetector
from csim.ai.optimizer import BayesianControllerOptimizer
from csim.ai.predictor import EarlyPerformancePredictor, generate_synthetic_controller_dataset
from csim.ai.rl_controller import ResidualRLController, ResidualRLTrainer, solve_lqr_gain
from csim.engine import BatchSimulationEngine
from csim.plant import InvertedPendulumPlant


# ---------------------------------------------------------------------
# 1. 수학적 타당성 & 채점 단조성 & 재현성
# ---------------------------------------------------------------------
def test_linearized_AB_with_damping_matches_numerical_jacobian():
    plant = InvertedPendulumPlant()
    A_ana, B_ana = plant.get_linearized_AB(include_damping=True)
    eps = 1e-7
    x0 = np.zeros(4)
    A_num = np.zeros((4, 4))
    for i in range(4):
        dx = np.zeros(4)
        dx[i] = eps
        A_num[:, i] = (plant.derivatives(x0 + dx, 0.0) - plant.derivatives(x0 - dx, 0.0)) / (2 * eps)
    B_num = ((plant.derivatives(x0, eps) - plant.derivatives(x0, -eps)) / (2 * eps)).reshape(4, 1)
    assert np.max(np.abs(A_ana - A_num)) < 1e-8
    assert np.max(np.abs(B_ana - B_num)) < 1e-10


def test_scoring_monotonicity_across_settling_times():
    """정착시간 Ts가 커질수록(특히 Ts=8.0 -> inf) 점수가 절대 증가하지 않아야 함."""
    ts_grid = [0.5, 2.0, 3.0, 3.01, 4.5, 5.0, 5.01, 6.5, 7.0, 7.01, 7.99, 8.0, float("inf")]
    scores = []
    for ts in ts_grid:
        m = {"failed_reason": None, "Ts": ts, "ss_err_x": 0.01, "ss_err_theta": 0.5, "max_theta_deg": 15.0}
        scores.append(BatchSimulationEngine.score_scenario(m, 35.0, monotonic_scoring=True))
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1], f"비단조성 발생: Ts={ts_grid[i]}({scores[i]}) < Ts={ts_grid[i+1]}({scores[i+1]})"


def test_deterministic_reproducibility_repeated_runs(make, tmp_path):
    """동일 입력 3회 반복 실행 시 점수·지표·궤적이 비트 단위로 동일해야 함."""
    fpath = make("20261111_재현성_state_space.py", c.NORMAL)
    engine = BatchSimulationEngine(timeout=15.0)
    recs = [engine.evaluate_file(1, fpath, str(tmp_path)) for _ in range(3)]
    for r in recs[1:]:
        assert r["status"] == recs[0]["status"]
        assert r["total_score"] == recs[0]["total_score"]
        assert r["avg_energy"] == recs[0]["avg_energy"]
        np.testing.assert_allclose(r["trajectories"]["S1"]["theta_deg"], recs[0]["trajectories"]["S1"]["theta_deg"], atol=0.0)


# ---------------------------------------------------------------------
# 2. 파일명 파싱 & 병렬 대량 실행 일치성
# ---------------------------------------------------------------------
@pytest.mark.parametrize("fname,exp_id,exp_name", [
    ("202312345_홍길동_state_space.py", "202312345", "홍길동"),
    ("202312345_김철수_root_locus.py.py", "202312345", "김철수"),
    ("custom_controller.py", "", "custom_controller"),
])
def test_filename_parsing_edge_cases(fname, exp_id, exp_name):
    sid, sname = parse_student_meta_from_filename(fname)
    assert sid == exp_id
    assert sname == exp_name
    assert not strip_repeated_py_ext(fname).endswith(".py")


def test_parallel_batch_matches_sequential(make, tmp_path):
    """병렬 워커(max_workers=2) 결과가 순차 실행(max_workers=1)과 완전히 동일해야 함."""
    make("20260001_정상A_ss.py", c.NORMAL)
    make("20260002_정상B_ss.py", c.source(c.GOOD_K))
    make("20260003_불량C_ss.py", c.source(c.ZERO_K))
    make("20260004_오류D_ss.py", c.RAISES_IN_COMPUTE)

    seq = BatchSimulationEngine(timeout=15.0, max_workers=1).run_folder(str(tmp_path))
    par = BatchSimulationEngine(timeout=15.0, max_workers=2).run_folder(str(tmp_path))
    assert len(seq) == len(par) == 4
    for r1, r2 in zip(seq, par):
        assert r1["filename"] == r2["filename"]
        assert r1["status"] == r2["status"]
        assert r1["total_score"] == r2["total_score"]


# ---------------------------------------------------------------------
# 3. 악성 코드 보안 차단 (AST 정적 + PEP 578 런타임)
# ---------------------------------------------------------------------
@pytest.mark.parametrize("malicious_code", [
    "import subprocess\nsubprocess.Popen(['echo', 'hi'])\nK = [0,0,0,0]\n",
    "import os\nos.system('echo hacked')\nK = [0,0,0,0]\n",
    "import socket\ns = socket.socket()\nK = [0,0,0,0]\n",
    "open('evil.txt', 'w').write('x')\nK = [0,0,0,0]\n",
    "eval('1+1')\nK = [0,0,0,0]\n",
], ids=["subprocess", "os_system", "socket", "file_write", "eval"])
def test_safe_mode_blocks_malicious_code(make, tmp_path, malicious_code):
    fpath = make("20999999_악성_attack.py", malicious_code)
    engine = BatchSimulationEngine(timeout=15.0, safe_mode=True)
    rec = engine.evaluate_file(1, fpath, str(tmp_path))
    assert rec["status"] == verdict.ERROR
    assert "보안 차단" in rec["remarks"]
    assert not (tmp_path / "evil.txt").exists()


def test_safe_mode_blocks_runtime_dynamic_file_write(make, tmp_path):
    """정적 AST를 우회하는 동적 getattr 파일 쓰기도 PEP 578 런타임 훅으로 차단되어야 함."""
    target = str(tmp_path / "pwned.txt")
    code = f"""
import pathlib
def compute_control(t, state, x_ref, dt):
    p = pathlib.Path({target!r})
    p.write_text("pwned")
    return 0.0
"""
    fpath = make("20999998_런타임우회_attack.py", code)
    engine = BatchSimulationEngine(timeout=15.0, safe_mode=True)
    rec = engine.evaluate_file(1, fpath, str(tmp_path))
    assert rec["status"] == verdict.ERROR
    assert not os.path.exists(target)


def test_safe_mode_allows_normal_controller(make, tmp_path):
    fpath = make("20261234_정상학생_ss.py", c.NORMAL)
    engine = BatchSimulationEngine(timeout=15.0, safe_mode=True)
    rec = engine.evaluate_file(1, fpath, str(tmp_path))
    assert rec["status"] == verdict.PASS
    assert rec["total_score"] == 100.0


# ---------------------------------------------------------------------
# 4. AI 핵심 모듈 테스트 (RL, BO, Predictor, Anomaly, Advisor)
# ---------------------------------------------------------------------
def test_rl_controller_training_export_and_simulation(tmp_path):
    K = solve_lqr_gain(include_damping=True)
    assert K.shape == (4,)

    trainer = ResidualRLTrainer(seed=42, sim_duration=3.0)
    res = trainer.train(iterations=4, n_directions=4, n_elites=2)
    assert res.best_reward >= res.baseline_reward

    # 평형점(err=0)에서 정확히 0 출력 (기함수 대칭성)
    assert abs(res.controller.compute(0.0, np.zeros(4), 0.0, 0.01)) < 1e-12

    # 모델 저장/로드 일치성
    npz_path = str(tmp_path / "rl_model.npz")
    res.controller.save(npz_path)
    loaded = ResidualRLController.load(npz_path)
    s_test = np.array([0.1, -0.2, 0.15, 0.05])
    assert abs(res.controller.compute(0.0, s_test, 0.0, 0.01) - loaded.compute(0.0, s_test, 0.0, 0.01)) < 1e-12

    # 학생 제어기 .py 내보내기 후 격리 시뮬레이터에서 PASS 검증
    py_path = str(tmp_path / "20269999_AI_ResidualRL.py")
    res.controller.export_student_controller_file(py_path)
    rec = BatchSimulationEngine(timeout=15.0, safe_mode=True).evaluate_file(1, py_path, str(tmp_path))
    assert rec["status"] == verdict.PASS
    assert rec["total_score"] >= 95.0


def test_bayesian_optimizer_improves_pid_controller():
    opt = BayesianControllerOptimizer(seed=42)
    res = opt.optimize("pid", n_init=8, n_iter=12)
    # 기존 내장 PID(71.7점) 대비 대폭 개선 확인
    assert res.initial_score < 75.0
    assert res.best_score >= 95.0
    assert res.best_score > res.initial_score + 20.0


def test_early_performance_predictor_train_test_split():
    X, y_score, y_cls = generate_synthetic_controller_dataset(n_samples=60, seed=42)
    pred = EarlyPerformancePredictor(horizon_s=0.8, seed=42)
    report = pred.fit_and_evaluate(X, y_score, y_cls, test_size=0.30)
    assert report["n_train"] + report["n_test"] == 60
    assert report["test_r2"] > 0.50
    assert report["test_mae"] < 20.0


def test_anomaly_detector_and_natural_language_advisor(make, tmp_path):
    good_f = make("20260011_정상_ss.py", c.NORMAL)
    bad_f = make("20260012_불안정_ss.py", c.source(c.ZERO_K))
    chatter_code = """
import numpy as np
def compute_control(t, state, x_ref, dt):
    return 20.0 if (int(round(t / dt)) % 2 == 0) else -20.0
"""
    chatter_f = make("20260013_채터링_custom.py", chatter_code)

    engine = BatchSimulationEngine(timeout=15.0)
    recs = engine.run_folder(str(tmp_path))
    det = AnomalyDetector().fit_from_records(recs)

    by_name = {r["filename"]: r for r in recs}
    a_good = det.detect(by_name["20260011_정상_ss.py"])
    a_bad = det.detect(by_name["20260012_불안정_ss.py"])
    a_chat = det.detect(by_name["20260013_채터링_custom.py"])

    assert not a_good["is_anomaly"]
    assert a_bad["is_anomaly"] and a_bad["risk_score"] > a_good["risk_score"]
    assert a_chat["is_anomaly"] and a_chat["features"]["chattering_index"] > 0.5

    fb = generate_ai_feedback(by_name["20260012_불안정_ss.py"], a_bad)
    assert "[AI 종합 해석]" in fb["text"]
    assert "[AI 개선 제안]" in fb["text"]

    summary = generate_batch_ai_summary(recs, det)
    assert summary["n_total"] == 3
    assert summary["n_anomaly"] >= 2


# ---------------------------------------------------------------------
# 5. 환경 점검 및 CLI 통합 테스트
# ---------------------------------------------------------------------
def test_env_check_and_cli_flags(tmp_path):
    rep = env_check.check_environment()
    assert rep["ok"] is True
    assert rep["ai_ready"] is True
    assert "Control Simulator AI Edition" in env_check.format_env_report(rep)

    # CLI --check-env
    proc = subprocess.run(
        [sys.executable, os.path.join(c.PROJECT_DIR, "folder_batch_simulator.py"), "--check-env"],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0
    assert "Control Simulator AI Edition" in proc.stdout

    # CLI --folder test_submissions --safe-mode --workers 2 --ai-analyze --ai-report
    ai_rep = tmp_path / "ai_report.md"
    proc2 = subprocess.run(
        [
            sys.executable, os.path.join(c.PROJECT_DIR, "folder_batch_simulator.py"),
            "--folder", os.path.join(c.PROJECT_DIR, "test_submissions"),
            "--safe-mode", "--workers", "2", "--ai-analyze", "--ai-report", str(ai_rep),
            "--log-dir", str(tmp_path / "logs"),
        ],
        capture_output=True, text=True, timeout=60,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert ai_rep.is_file()
    assert "AI 일괄 분석 종합 리포트" in ai_rep.read_text(encoding="utf-8")


# ---------------------------------------------------------------------
# 6. 누락 라이브러리 자동 설치 부트스트랩 테스트
# ---------------------------------------------------------------------
def test_bootstrap_skips_pip_when_all_installed(monkeypatch):
    from csim import bootstrap

    called = []
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda *a, **kw: called.append(a))
    assert bootstrap.ensure_dependencies(auto_install=True, gui_notify=False) is True
    assert called == []


def test_bootstrap_auto_installs_missing_package_and_handles_failure(monkeypatch):
    from csim import bootstrap

    # 1) 누락 감지 -> pip install 성공 -> 재확인 시 설치 완료
    state = {"calls": 0}
    def fake_find(deps=bootstrap.CORE_DEPENDENCIES):
        state["calls"] += 1
        return [("scipy", "scipy>=1.10,<2")] if state["calls"] == 1 else []

    class _OkProc:
        returncode = 0

    invoked_cmds = []
    def fake_run(cmd, check=False):
        invoked_cmds.append(cmd)
        return _OkProc()

    monkeypatch.setattr(bootstrap, "find_missing_packages", fake_find)
    monkeypatch.setattr(bootstrap.subprocess, "run", fake_run)
    assert bootstrap.ensure_dependencies(auto_install=True, gui_notify=False) is True
    assert len(invoked_cmds) == 1
    assert "-m" in invoked_cmds[0] and "pip" in invoked_cmds[0]

    # 2) pip install 실패 시 False 반환
    class _FailProc:
        returncode = 1

    monkeypatch.setattr(bootstrap, "find_missing_packages", lambda deps=bootstrap.CORE_DEPENDENCIES: [("numpy", "numpy>=1.24,<3")])
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda cmd, check=False: _FailProc())
    assert bootstrap.ensure_dependencies(auto_install=True, gui_notify=False) is False


# ---------------------------------------------------------------------
# 7. 동일 학번·상이 성명 도용 탐지(2번) 및 수강생 명단 CSV 강제 채점(3번) 테스트
# ---------------------------------------------------------------------
def test_duplicate_id_different_names_and_roster_spoof_blocking(tmp_path):
    """학생이 파일명과 코드 학번을 모두 친구 것으로 속이고 이름만 자기 이름으로 제출한 경우:
    - 명단 없이: 동일 학번·상이 성명 자동 감지 -> WARN 격하 및 도용 경고
    - 명단 적용 시: 성명에 매핑된 실제 본인 학번 플랜트로 강제 채점 -> FAIL + 도용 경고
    """
    import csv
    from csim.plant import personalized_params_for_student
    from tools.generate_personalized_student_set import render_ss

    sid_a, name_a = "202156036", "이나래"   # 가벼운 플랜트 (원본)
    sid_b, name_b = "202411278", "심소율"   # 무거운 플랜트 (복사·도용자)
    p_a = personalized_params_for_student(sid_a)
    poles = [-1.6 + 2.2j, -1.6 - 2.2j, -2.8, -3.5]

    code_a = render_ss(sid_a, name_a, p_a, poles, invert=False)
    # 도용자 B: 파일명 학번도 A 것(202156036), 코드 내부 STUDENT_ID도 A 것, 이름만 본인(심소율)!
    code_b_spoof = code_a.replace(f'STUDENT_NAME = "{name_a}"', f'STUDENT_NAME = "{name_b}"')

    sub_dir = tmp_path / "subs"
    sub_dir.mkdir()
    (sub_dir / f"{sid_a}_{name_a}_state_space.py").write_text(code_a, encoding="utf-8")
    (sub_dir / f"{sid_a}_{name_b}_state_space.py").write_text(code_b_spoof, encoding="utf-8")

    # 1) 명단 없이 배치 실행 -> 2번 기능(동일 학번·상이 성명 자동 탐지)으로 PASS 불가(WARN 격하)
    recs_no_roster = BatchSimulationEngine(timeout=15.0, safe_mode=True).run_folder(str(sub_dir))
    assert len(recs_no_roster) == 2
    for r in recs_no_roster:
        assert r["status"] == verdict.WARN
        assert "학번 도용/중복 의심" in r["remarks"]

    # 2) 수강생 명단 CSV 적용 -> 3번 기능으로 심소율의 실제 학번(202411278) 플랜트 강제 채점 -> FAIL!
    roster_csv = tmp_path / "roster.csv"
    with open(roster_csv, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["학번", "성명"])
        w.writerow([sid_a, name_a])
        w.writerow([sid_b, name_b])

    recs_roster = BatchSimulationEngine(
        timeout=15.0, safe_mode=True, roster_path=str(roster_csv)
    ).run_folder(str(sub_dir))
    by_name = {r["student_name"]: r for r in recs_roster}
    assert by_name[name_a]["total_score"] >= 95.0
    assert by_name[name_b]["status"] == verdict.FAIL
    assert by_name[name_b]["total_score"] < 70.0
    assert by_name[name_b]["plant_params"]["student_id"] == sid_b
    assert "명단 학번·성명 불일치" in by_name[name_b]["remarks"]


# ---------------------------------------------------------------------
# 8. 수업 대시보드 + 학생별 1:1 HTML 피드백 + 생성형 AI 오프라인 폴백 테스트
# ---------------------------------------------------------------------
def test_html_dashboard_student_reports_and_llm_fallback(tmp_path):
    from csim.ai.html_reports import export_class_and_student_reports
    from csim.ai.llm_coach import request_llm_code_review

    eng = BatchSimulationEngine(timeout=15.0, max_workers=2)
    recs = eng.run_folder(os.path.join(c.PROJECT_DIR, "test_submissions"))
    out_dir = tmp_path / "dash_out"
    res = export_class_and_student_reports(recs, str(out_dir), include_student_charts=True)

    assert os.path.isfile(res["dashboard_html"])
    assert os.path.isfile(res["dashboard_png"])
    unique_students = {(r["student_id"], r["student_name"]) for r in recs}
    assert res["student_report_count"] == len(unique_students)
    html_text = open(res["dashboard_html"], encoding="utf-8").read()
    assert "수업 종합 분석 대시보드" in html_text
    assert "1:1 리포트 열기" in html_text

    # API 키 미설정 시 로컬 오프라인 AI 진단으로 안전 폴백
    review = request_llm_code_review(recs[0], api_key="")
    assert review["used_llm"] is False
    assert "[AI 종합 해석]" in review["text"]





# ---------------------------------------------------------------------
# 9. 생성형 AI 전송 시 개인정보 보호 (동의, 가명 처리, 키는 헤더로)
# ---------------------------------------------------------------------
def _sample_record(tmp_path):
    src = tmp_path / "20269999_테스트_state_space.py"
    src.write_text('STUDENT_ID = "20269999"\nSTUDENT_NAME = "테스트이름"\n# 20269999 테스트이름 제출\nK = [1, 2, 3, 4]\n', encoding="utf-8")
    return {
        "student_id": "20269999", "student_name": "테스트이름", "status": "PASS", "total_score": 90.0,
        "ctrl_type": "상태변수", "filepath": str(src), "metrics": {}, "grade": "A0", "remarks": "",
    }


def test_llm_review_sends_nothing_without_consent(tmp_path, monkeypatch):
    import urllib.request
    from csim.ai.llm_coach import request_llm_code_review

    def boom(*a, **k):
        raise AssertionError("동의 없이 외부로 요청이 나갔습니다")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    res = request_llm_code_review(_sample_record(tmp_path), api_key="dummy-key", consent=False)
    assert res["used_llm"] is False
    assert "동의" in res["note"]


def test_llm_review_pseudonymizes_and_keeps_key_out_of_url(tmp_path, monkeypatch):
    import json
    import urllib.request
    from csim.ai.llm_coach import request_llm_code_review

    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"candidates": [{"content": {"parts": [{"text": "첨삭 결과"}]}}]}).encode("utf-8")

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))["contents"][0]["parts"][0]["text"]
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    res = request_llm_code_review(_sample_record(tmp_path), api_key="dummy-key", consent=True)
    assert res["used_llm"] is True
    assert "dummy-key" not in captured["url"]
    assert captured["headers"].get("x-goog-api-key") == "dummy-key"
    assert "20269999" not in captured["body"]
    assert "테스트이름" not in captured["body"]
    assert "학생-" in captured["body"]
