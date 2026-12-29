"""일괄 실행: 실패한 제어기가 있어도 나머지가 실행되고, CSV·로그·보고서·CLI 판정이 같아야 함."""
import csv
import os
import re
import subprocess
import sys

import pytest

import conftest as c
from csim import reporting, verdict
from csim.engine import BatchSimulationEngine

MIXED = [
    ("20990001_가_a.py", c.NORMAL, verdict.PASS),
    ("20990002_나_b.py", c.HANG["hang_compute"], verdict.TIMEOUT),
    ("20990003_다_c.py", c.NORMAL, verdict.PASS),
    ("20990004_라_d.py", c.ERRORS["os_exit"], verdict.ERROR),
    ("20990005_마_e.py", c.source(c.INVERTED_K, sid="20990005", name="마"), verdict.WARN),
    ("20990006_바_f.py", c.HANG["hang_import"], verdict.TIMEOUT),
    ("20990007_사_g.py", c.ERRORS["syntax_error"], verdict.ERROR),
    ("20990008_아_h.py", c.source(c.ZERO_K), verdict.FAIL),
    ("20990009_자_i.py", c.NORMAL, verdict.PASS),
]
EXPECTED = [status for _, _, status in MIXED]


@pytest.fixture
def mixed_folder(tmp_path):
    folder = tmp_path / "submissions"
    folder.mkdir()
    for name, code, _ in MIXED:
        (folder / name).write_text(code, encoding="utf-8")
    return folder


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def log_statuses(path):
    with open(path, encoding="utf-8") as f:
        return re.findall(r"^\S+ \S+ status=(\w+)", f.read(), re.MULTILINE)


def report_statuses(text):
    return re.findall(r"^\| \d+ \| (\w+) \|", text, re.MULTILINE)


def test_failures_do_not_stop_batch_and_outputs_agree(mixed_folder, tmp_path):
    engine = BatchSimulationEngine(timeout=4.0)
    seen = []
    with reporting.RunLogger(str(tmp_path / "logs")) as logger:
        records = engine.run_folder(str(mixed_folder), logger=logger, record_cb=seen.append)

    assert [r["status"] for r in records] == EXPECTED
    assert [r["status"] for r in seen] == EXPECTED
    assert records[-1]["total_score"] == 100.0   # 시간 초과 뒤의 제어기도 정상 채점

    csv_path = tmp_path / "r.csv"
    engine.save_csv(records, str(csv_path))
    assert [row["상태"] for row in read_csv(csv_path)] == EXPECTED
    assert log_statuses(logger.path) == EXPECTED
    report = reporting.build_report(records, str(mixed_folder))
    assert report_statuses(report) == EXPECTED
    assert "PASS 3 | WARN 1 | FAIL 1 | TIMEOUT 2 | ERROR 2" in report
    with open(logger.path, encoding="utf-8") as f:
        log = f.read()
    assert "END elapsed=" in log
    assert "PASS 3 | WARN 1 | FAIL 1 | TIMEOUT 2 | ERROR 2" in log
    assert "SyntaxError" in log   # traceback 기록

    for row in read_csv(csv_path):
        if row["상태"] != verdict.PASS:
            assert "PASS" not in row["종합판정_및_비고"]
            assert "정상)" not in row["종합판정_및_비고"]


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-B", os.path.join(c.PROJECT_DIR, "folder_batch_simulator.py"), *args],
        capture_output=True, timeout=180, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        encoding="utf-8",
    )


def test_cli(mixed_folder, tmp_path):
    result = run_cli(
        "--folder", str(mixed_folder), "--timeout", "4", "--log-dir", str(tmp_path / "logs"),
        "--csv", str(tmp_path / "r.csv"), "--report", str(tmp_path / "r.md"),
    )
    assert result.returncode == 0, result.stderr
    printed = re.findall(r"^\s*\d+ \| (\w+)\s*\|", result.stdout, re.MULTILINE)
    assert printed == EXPECTED
    assert [row["상태"] for row in read_csv(tmp_path / "r.csv")] == EXPECTED
    assert report_statuses((tmp_path / "r.md").read_text(encoding="utf-8")) == EXPECTED
    logs = list((tmp_path / "logs").glob("run_*.log"))
    assert len(logs) == 1 and log_statuses(logs[0]) == EXPECTED


def test_cli_console_encoding_cp949(make, tmp_path):
    """한국어 Windows 콘솔(cp949)에 없는 문자가 오류 메시지에 있어도 중단되지 않음."""
    folder = tmp_path / "s"
    folder.mkdir()
    (folder / "a.py").write_text(c.source("raise RuntimeError('\\U0001F600 \\u2603')\n"), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", os.path.join(c.PROJECT_DIR, "folder_batch_simulator.py"),
         "--folder", str(folder), "--log-dir", str(tmp_path / "logs")],
        capture_output=True, timeout=120, env={**os.environ, "PYTHONIOENCODING": "cp949"},
    )
    assert result.returncode == 0, result.stderr.decode("cp949", "replace")


def test_cli_rejects_bad_timeout(tmp_path):
    assert run_cli("--folder", str(tmp_path), "--timeout", "0").returncode == 1


def test_csv_formula_injection_is_neutralised(make, engine, tmp_path):
    code = c.source(c.GOOD_K, name="=HYPERLINK(1)")
    records = [engine.evaluate_file(1, make("a.py", code), str(tmp_path))]
    engine.save_csv(records, str(tmp_path / "r.csv"))
    assert read_csv(tmp_path / "r.csv")[0]["성명"] == "'=HYPERLINK(1)"


def test_recursive_scan_skips_project_folders():
    files = BatchSimulationEngine.scan_python_files(c.PROJECT_DIR, recursive=True)
    top = {os.path.relpath(f, c.PROJECT_DIR).split(os.sep)[0] for f in files}
    assert not top & {"csim", "tests", "tools", "legacy"}
    assert "test_submissions" in top
