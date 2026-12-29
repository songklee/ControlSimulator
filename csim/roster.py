"""수강생 명단(CSV) 대조 검증 및 배치 내 동일 학번·상이 성명(학번 도용) 자동 탐지 모듈."""
import csv
import os

from . import verdict
from .plant import normalize_student_id

_ID_HEADERS = {"학번", "student_id", "studentid", "id", "sid"}
_NAME_HEADERS = {"성명", "이름", "student_name", "studentname", "name"}


def load_roster_csv(filepath: str) -> dict:
    """수강생 명단 CSV(학번, 성명)를 읽어 매핑 딕셔너리 반환.

    UTF-8-SIG / UTF-8 / CP949 인코딩과 헤더 유무를 자동 처리합니다.
    """
    if not filepath or not os.path.isfile(filepath):
        raise FileNotFoundError(f"수강생 명단 CSV를 찾을 수 없습니다: {filepath}")

    rows = None
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            with open(filepath, "r", encoding=enc, newline="") as f:
                rows = list(csv.reader(f))
            break
        except UnicodeDecodeError:
            continue
    if rows is None:
        raise ValueError(f"수강생 명단 CSV 인코딩을 읽을 수 없습니다: {filepath}")

    id_col, name_col = 0, 1
    start_idx = 0
    if rows:
        header = [c.strip().lower() for c in rows[0]]
        found_id = next((i for i, h in enumerate(header) if h in _ID_HEADERS), None)
        found_nm = next((i for i, h in enumerate(header) if h in _NAME_HEADERS), None)
        if found_id is not None and found_nm is not None:
            id_col, name_col = found_id, found_nm
            start_idx = 1

    id_to_name: dict[str, str] = {}
    name_to_ids: dict[str, list[str]] = {}
    for row in rows[start_idx:]:
        if len(row) <= max(id_col, name_col):
            continue
        sid = normalize_student_id(row[id_col])
        sname = str(row[name_col]).strip()
        if not sid or not sname:
            continue
        id_to_name[sid] = sname
        name_to_ids.setdefault(sname, [])
        if sid not in name_to_ids[sname]:
            name_to_ids[sname].append(sid)

    return {
        "filepath": os.path.abspath(filepath),
        "id_to_name": id_to_name,
        "name_to_ids": name_to_ids,
        "count": len(id_to_name),
    }


def verify_against_roster(
    roster: dict | None,
    code_student_id: str,
    student_name: str,
    filename_student_id: str = "",
) -> tuple[str, str]:
    """수강생 명단과 대조하여 (강제 적용할 실제 학번, 경고 문구) 반환.

    학생이 파일명과 코드 학번을 모두 타인 것으로 속이더라도, 제출 성명이 명단에 유일하게
    존재하면 그 학생의 진짜 학번을 반환하여 본인 개인화 플랜트로 강제 채점합니다.
    """
    if not roster:
        return "", ""

    id_to_name = roster["id_to_name"]
    name_to_ids = roster["name_to_ids"]
    sub_sid = normalize_student_id(filename_student_id) or normalize_student_id(code_student_id)
    sub_name = str(student_name or "").strip()

    # 1) 제출 학번이 명단에 존재하는 경우
    if sub_sid and sub_sid in id_to_name:
        expected_name = id_to_name[sub_sid]
        if sub_name and sub_name == expected_name:
            return sub_sid, ""
        # 학번과 성명이 불일치 -> 타인 학번 도용 의심!
        real_ids = name_to_ids.get(sub_name, [])
        if len(real_ids) == 1:
            real_sid = real_ids[0]
            return (
                real_sid,
                f"명단 학번·성명 불일치(도용 의심: 제출 {sub_sid}[{expected_name}]→실제 {real_sid}[{sub_name}] 플랜트 강제적용)",
            )
        return (
            sub_sid,
            f"명단 학번·성명 불일치(학번 {sub_sid}의 정식 성명은 '{expected_name}', 제출 성명 '{sub_name}')",
        )

    # 2) 제출 학번이 명단에 없으나 성명이 명단에 유일한 경우
    real_ids = name_to_ids.get(sub_name, [])
    if len(real_ids) == 1:
        real_sid = real_ids[0]
        return (
            real_sid,
            f"명단 미등록 학번({sub_sid or '미기재'}→실제 {real_sid}[{sub_name}] 플랜트 강제적용)",
        )

    return "", f"명단 미등록 학생({sub_sid or '학번없음'} {sub_name})"


def detect_duplicate_id_different_names(records: list[dict]) -> dict[str, list[str]]:
    """배치 결과 내에서 동일 학번에 서로 다른 성명이 등장하는 학번 도용/중복 의심 케이스를 탐지.

    발견된 레코드에는 경고를 추가하고, PASS 상태였던 경우 WARN으로 격하합니다.
    반환: {학번: [발견된 성명 목록]}
    """
    names_by_sid: dict[str, set[str]] = {}
    for rec in records:
        sid = normalize_student_id(rec.get("student_id"))
        sname = str(rec.get("student_name") or "").strip()
        if sid and sname:
            names_by_sid.setdefault(sid, set()).add(sname)

    conflicts = {sid: sorted(names) for sid, names in names_by_sid.items() if len(names) >= 2}
    if not conflicts:
        return {}

    for rec in records:
        sid = normalize_student_id(rec.get("student_id"))
        if sid not in conflicts:
            continue
        names_str = ", ".join(conflicts[sid])
        warn_msg = f"학번 도용/중복 의심(동일 학번 {sid}에 상이 성명: {names_str})"

        prev_warn = rec.get("token_warning", "")
        if warn_msg not in prev_warn:
            rec["token_warning"] = f"{prev_warn}, {warn_msg}" if prev_warn else warn_msg

        if warn_msg not in str(rec.get("remarks", "")):
            rec["remarks"] = f"{rec['remarks']} | ⚠️ {warn_msg}" if rec.get("remarks") else f"⚠️ {warn_msg}"

        if rec.get("status") == verdict.PASS:
            rec["status"] = verdict.WARN
            reasons = list(rec.get("reasons") or [])
            reasons.append(warn_msg)
            rec["reasons"] = reasons

    return conflicts
