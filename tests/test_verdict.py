"""단일 판정 체계 단위 테스트."""
import pytest

from csim import verdict


def metrics(s3=None, **common):
    base = {"passed": True, "failed_reason": None, "error_kind": None}
    base.update(common)
    out = {k: dict(base) for k in verdict.SCENARIO_KEYS}
    out["S3"].update(s3 or {})
    return out


@pytest.mark.parametrize("score,expected", [
    (100.0, verdict.PASS), (80.0, verdict.PASS), (79.9, verdict.WARN),
    (70.0, verdict.WARN), (69.9, verdict.FAIL), (0.0, verdict.FAIL),
])
def test_score_boundaries(score, expected):
    assert verdict.judge(score, metrics()).status == expected


def test_sign_correction_is_warn_not_pass():
    j = verdict.judge(100.0, metrics(), used_invert=True)
    assert j.status == verdict.WARN


def test_failed_scenario_cannot_be_pass():
    j = verdict.judge(85.0, metrics(s3={"passed": False, "failed_reason": "진자전도(2.5s)"}))
    assert j.status == verdict.WARN


def test_unmet_criteria_cannot_be_pass():
    j = verdict.judge(90.0, metrics(s3={"passed": False}))
    assert j.status == verdict.WARN
    assert "S3:성능기준 미충족" in j.reasons


def test_controller_exception_is_error_even_with_high_score():
    j = verdict.judge(70.0, metrics(s3={"passed": False, "failed_reason": "런타임오류(X)",
                                        "error_kind": "exception"}))
    assert j.status == verdict.ERROR


def test_invalid_output_is_fail_even_with_high_score():
    j = verdict.judge(70.0, metrics(s3={"passed": False, "failed_reason": "NaN/Inf 출력",
                                        "error_kind": "invalid_output"}))
    assert j.status == verdict.FAIL


@pytest.mark.parametrize("score,invert,extra", [
    (75.0, False, None), (100.0, True, None), (70.0, False, {"failed_reason": "트랙이탈(1s)", "passed": False}),
    (60.0, False, None), (0.0, False, {"failed_reason": "런타임오류(X)", "error_kind": "exception"}),
])
def test_non_pass_remarks_never_read_as_pass(score, invert, extra):
    j = verdict.judge(score, metrics(s3=extra), used_invert=invert)
    assert j.status != verdict.PASS
    for word in ("PASS", "정상", "합격"):
        assert word not in j.remarks


def test_pass_remarks():
    assert verdict.judge(100.0, metrics()).remarks == "PASS (정상)"


def test_single_run_judgement():
    ok = {"passed": True, "failed_reason": None}
    assert verdict.judge_single_run(ok).status == verdict.PASS
    assert verdict.judge_single_run({"passed": False, "failed_reason": None}).status == verdict.FAIL
    assert verdict.judge_single_run({"passed": False, "failed_reason": "x", "error_kind": "exception"}).status == verdict.ERROR
