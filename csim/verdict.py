"""단일 판정 체계.

GUI · CLI · CSV · 로그 · 보고서가 표시하는 상태는 모두 이 모듈에서 결정합니다.
다른 곳에서 점수를 보고 상태를 다시 계산하지 마십시오.
"""
from dataclasses import dataclass

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
TIMEOUT = "TIMEOUT"
ERROR = "ERROR"

ALL_VERDICTS = (PASS, WARN, FAIL, TIMEOUT, ERROR)

LABELS = {
    PASS: "정상 완료",
    WARN: "주의",
    FAIL: "불합격",
    TIMEOUT: "시간 초과",
    ERROR: "오류",
}

ROW_COLORS = {
    PASS: "#E8F5E9",
    WARN: "#FFF8E1",
    FAIL: "#FFEBEE",
    TIMEOUT: "#FFE0B2",
    ERROR: "#F3E5F5",
}

PASS_SCORE = 80.0   # 이 점수 이상이고 경고 조건이 없으면 PASS
WARN_SCORE = 70.0   # 이 점수 미만이면 FAIL

# 진자 각도 부호를 뒤집어 구제 채점한 결과를 WARN 으로 표시할지 여부
SIGN_CORRECTION_IS_WARNING = True

SCENARIO_KEYS = ("S1", "S2", "S3")


@dataclass(frozen=True)
class Judgement:
    status: str
    reasons: tuple = ()

    @property
    def remarks(self):
        """표·CSV 의 '판정 및 비고' 문자열. PASS 가 아니면 '정상'·'PASS' 라고 쓰지 않습니다."""
        notes = ", ".join(self.reasons)
        if self.status == PASS:
            return f"PASS (정상){', ' + notes if notes else ''}"
        return notes or LABELS[self.status]


def judge(total_score, metrics_by_scenario, used_invert=False):
    """시뮬레이션이 끝난 제어기의 판정을 결정합니다.

    우선순위: ERROR(제어기 예외) > FAIL(NaN/Inf 출력, 70점 미만) > WARN > PASS.
    TIMEOUT 과 로드 실패(ERROR)는 시뮬레이션이 끝나지 않으므로 runner/engine 에서 직접 만듭니다.
    """
    reasons = []
    has_exception = False
    has_invalid_output = False
    unmet = []

    for key in SCENARIO_KEYS:
        m = metrics_by_scenario.get(key)
        if m is None:
            continue
        if m.get("failed_reason"):
            reasons.append(f"{key}:{m['failed_reason']}")
        elif not m.get("passed", True):
            unmet.append(key)
        has_exception = has_exception or m.get("error_kind") == "exception"
        has_invalid_output = has_invalid_output or m.get("error_kind") == "invalid_output"

    if used_invert:
        reasons.append("반시계(+)부호 자동보정")

    if has_exception:
        return Judgement(ERROR, tuple(reasons))

    if has_invalid_output or total_score < WARN_SCORE:
        if not reasons:
            reasons.append("수렴지연/오차초과")
        return Judgement(FAIL, tuple(reasons))

    if unmet:
        reasons.append(f"{'·'.join(unmet)}:성능기준 미충족")

    scenario_failed = any(
        (metrics_by_scenario.get(k) or {}).get("failed_reason") for k in SCENARIO_KEYS
    )
    below_pass = total_score < PASS_SCORE
    if below_pass:
        reasons.append("총점 70~80점(수렴지연/오차 주의)")

    if below_pass or scenario_failed or unmet or (used_invert and SIGN_CORRECTION_IS_WARNING):
        return Judgement(WARN, tuple(reasons))

    return Judgement(PASS, tuple(reasons))


def judge_single_run(metrics):
    """시나리오 1개만 실행한 결과(개별 실행 실시간 리포트)의 판정."""
    if metrics.get("error_kind") == "exception":
        return Judgement(ERROR, (metrics.get("failed_reason") or "제어기 예외",))
    if metrics.get("failed_reason"):
        return Judgement(FAIL, (metrics["failed_reason"],))
    if not metrics.get("passed"):
        return Judgement(FAIL, ("수렴 기준 미달",))
    return Judgement(PASS, ())


def count_by_status(records):
    counts = {status: 0 for status in ALL_VERDICTS}
    for rec in records:
        counts[rec["status"]] += 1
    return counts


def format_counts(records):
    return " | ".join(f"{k} {v}" for k, v in count_by_status(records).items())
