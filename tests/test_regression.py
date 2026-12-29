"""회귀: 수정 전 원본 프로그램이 만든 CSV(golden/)와 점수·지표가 같아야 함."""
import csv
import os

import pytest

import conftest as c
from csim import verdict
from csim.engine import BatchSimulationEngine
from csim.plagiarism import PlagiarismAnalyzer

GOLDEN = os.path.join(os.path.dirname(__file__), "golden", "test_submissions_original.csv")
FOLDER = os.path.join(c.PROJECT_DIR, "test_submissions")


@pytest.fixture(scope="module")
def records():
    return BatchSimulationEngine().run_folder(FOLDER)


def test_numbers_match_original_program(records, tmp_path):
    BatchSimulationEngine.save_csv(records, str(tmp_path / "new.csv"))

    def load(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            return {row["파일명"]: row for row in csv.DictReader(f)}

    old, new = load(GOLDEN), load(tmp_path / "new.csv")
    assert set(old) == set(new)
    for name in old:
        for column in old[name]:
            if column not in ("상태", "종합판정_및_비고"):
                assert new[name][column] == old[name][column], (name, column)


def test_statuses(records):
    assert [r["status"] for r in records] == [
        verdict.PASS, verdict.PASS, verdict.PASS, verdict.FAIL,
        verdict.WARN,   # 정부호: 부호 자동보정 (원본 프로그램은 PASS)
        verdict.ERROR,  # 강백지: 설계값 미입력
    ]


@pytest.mark.parametrize("template", ["template_ss.py", "template_bode.py", "template_rootlocus.py"])
def test_blank_template_is_error(engine, template):
    rec = engine.evaluate_file(1, os.path.join(c.PROJECT_DIR, template), c.PROJECT_DIR)
    assert rec["status"] == verdict.ERROR
    assert "미입력" in rec["remarks"]


def test_plagiarism_copy_detected_and_bom_file_parsed(tmp_path):
    template = open(os.path.join(c.PROJECT_DIR, "template_ss.py"), encoding="utf-8").read()
    filled = template.replace("None,   # 극점", "-3.0,   # 극점")
    a, b, bom = tmp_path / "1_a_state_space.py", tmp_path / "2_b_state_space.py", tmp_path / "3_c_state_space.py"
    a.write_text(filled, encoding="utf-8")
    b.write_text(filled, encoding="utf-8")
    bom.write_text(filled, encoding="utf-8-sig")
    pairs, errors = PlagiarismAnalyzer().analyze_files([str(a), str(b), str(bom)], str(tmp_path))
    assert errors == []
    assert [p["severity"] for p in pairs] == [3, 3, 3]


def test_plagiarism_rejects_memory_bomb_expression():
    assert PlagiarismAnalyzer._parse_expr_text("[0] * 1000000000") is None
    assert PlagiarismAnalyzer._parse_expr_text("-3 + 2j") == -3 + 2j
