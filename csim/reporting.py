"""결과 CSV · 실행 로그 · Markdown 보고서. 모두 record["status"] 를 그대로 씁니다."""
import csv
import os
from datetime import datetime

from . import verdict

CSV_HEADERS = [
    "연번", "상대경로", "파일명", "상태", "학번", "성명", "제어기_유형", "각도부호_자동보정",
    "S1_점수(35)", "S1_정착시간_Ts(s)", "S1_최대각도_deg", "S1_위치정상오차_m",
    "S2_점수(35)", "S2_정착시간_Ts(s)", "S2_최대각도_deg", "S2_위치정상오차_m",
    "S3_점수(30)", "S3_정착시간_Ts(s)", "S3_최대각도_deg", "S3_위치정상오차_m",
    "평균_제어에너지(N2s)", "이득교차주파수_wgc(rad/s)", "위상여유_PM(deg)",
    "총점(100)", "학점등급", "종합판정_및_비고",
]

_FORMULA_PREFIXES = ("=", "+", "@", "\t", "\r")


def safe_csv_cell(value):
    """엑셀이 학생 입력 문자열을 수식으로 실행하지 않도록 앞에 ' 를 붙입니다."""
    if isinstance(value, str):
        if value.startswith(_FORMULA_PREFIXES):
            return "'" + value
        if value.startswith("-") and len(value) > 1 and value != "-Inf":
            try:
                float(value.rstrip("°"))
            except ValueError:
                return "'" + value
    return value


def safe_csv_row(row):
    return [safe_csv_cell(v) for v in row]


def csv_row(r):
    return [
        r["no"], r["rel_path"], r["filename"], r["status"],
        r["student_id"], r["student_name"], r["ctrl_type"],
        "Y (반시계+)" if r["invert_sign"] else "N (표준 시계+)",
        r["s1_score"], r["s1_ts"], r["s1_max_th"], r["s1_ss_err"],
        r["s2_score"], r["s2_ts"], r["s2_max_th"], r["s2_ss_err"],
        r["s3_score"], r["s3_ts"], r["s3_max_th"], r["s3_ss_err"],
        r["avg_energy"], r["w_gc"], r["pm_deg"],
        r["total_score"], r["grade"], r["remarks"],
    ]


def write_csv(records, filepath):
    """일괄 시뮬레이션 결과를 UTF-8 BOM CSV 파일로 저장"""
    with open(filepath, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADERS)
        for r in records:
            writer.writerow(safe_csv_row(csv_row(r)))


def _one_line(text):
    return " ".join(str(text).split())


class RunLogger:
    """실행 1회당 로그 파일 1개. 파일마다 즉시 flush 하므로 중간에 종료돼도 기록이 남습니다."""

    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.path = os.path.join(log_dir, f"run_{stamp}.log")
        self._file = open(self.path, "w", encoding="utf-8")

    def write(self, text):
        self._file.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}\n")
        self._file.flush()

    def record(self, rec):
        self.write(
            f"status={rec['status']} score={rec['total_score']} time={rec.get('duration_s', 0.0):.2f}s "
            f"file={rec['rel_path']!r} note={_one_line(rec['remarks'])!r}"
        )
        for label, key in (("traceback", "error_detail"), ("output", "output")):
            if rec.get(key):
                body = "\n".join("    " + ln for ln in str(rec[key]).rstrip().splitlines())
                self._file.write(f"  --- {label} ---\n{body}\n")
        self._file.flush()

    def close(self):
        if not self._file.closed:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _md_cell(value):
    return _one_line(value).replace("|", "\\|").replace("<", "&lt;")


def build_report(records, folder="", settings=None):
    lines = [
        "# 일괄 시뮬레이션 보고서",
        "",
        f"- 생성 시각: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- 대상 폴더: {folder}",
    ]
    for key, value in (settings or {}).items():
        lines.append(f"- {key}: {value}")
    lines += [
        f"- 전체 {len(records)}개 | {verdict.format_counts(records)}",
        "",
        "| 연번 | 상태 | 학번 | 성명 | 파일 | 총점 | 판정 및 비고 |",
        "|---:|---|---|---|---|---:|---|",
    ]
    for r in records:
        lines.append(
            "| " + " | ".join(
                _md_cell(v) for v in (
                    r["no"], r["status"], r["student_id"], r["student_name"],
                    r["rel_path"], r["total_score"], r["remarks"],
                )
            ) + " |"
        )
    return "\n".join(lines) + "\n"


def write_report(records, filepath, folder="", settings=None):
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(build_report(records, folder, settings))
