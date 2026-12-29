"""선택적 생성형 AI(Gemini REST API) 기반 학생 제어기 1:1 코드 첨삭 모듈.

- 외부 라이브러리 없이 표준 라이브러리(urllib.request, json)만 사용합니다.
- API 키는 인자 또는 환경변수(GEMINI_API_KEY)로만 읽으며 파일·로그에 저장하지 않고, 요청 헤더로만 보냅니다(URL에 넣지 않음).
- 외부 전송 전에 호출자가 consent=True 로 학생·교수자의 전송 동의를 확인해야 합니다. 동의가 없으면 아무것도 보내지 않습니다.
- 전송하는 내용에서 학번·성명은 가명(예: 학생-3fa2c1)으로 바꾸고, 소스코드 안의 학번·성명도 지웁니다.
- 오프라인이거나 API 키가 없으면 자동으로 로컬 오프라인 AI 진단 엔진(advisor.py)으로 폴백합니다.
"""
import hashlib
import json
import os
import re
import urllib.error
import urllib.request

from .advisor import generate_ai_feedback

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def pseudonym(record: dict) -> str:
    """학번을 단방향 해시한 가명. 같은 학생은 항상 같은 가명이지만 학번·성명은 복원할 수 없습니다."""
    sid = str(record.get("student_id", ""))
    return "학생-" + hashlib.sha256(sid.encode("utf-8")).hexdigest()[:6]


def redact_source(source_code: str, record: dict) -> str:
    """소스코드 안의 학번·성명(STUDENT_ID/STUDENT_NAME 대입문, 본문에 적힌 값)을 가립니다."""
    text = source_code or ""
    text = re.sub(r"(?m)^(\s*STUDENT_(?:ID|NAME)\s*=\s*).*$", r"\1'(가림)'", text)
    for value in (str(record.get("student_id", "")), str(record.get("student_name", ""))):
        if len(value) >= 2:
            text = text.replace(value, "(가림)")
    return text


def _build_prompt(record: dict, source_code: str, offline_fb: dict) -> str:
    metrics = record.get("metrics") or {}
    anom = offline_fb.get("anomaly") or {}
    code_snippet = redact_source(source_code, record)[:3500]
    return (
        "당신은 대학 제어공학(현대제어이론) 교수이자 1:1 AI 튜터입니다.\n"
        "아래 학생의 도립진자 제어기 파이썬 코드와 시뮬레이션 채점 결과를 바탕으로,\n"
        "한국어로 간결하고 격려가 담긴 1:1 맞춤형 코드 첨삭을 작성하세요.\n"
        "형식: 1) 잘한 점(1~2줄) 2) 핵심 문제점(2~3줄) 3) 코드/파라미터 구체적 수정 제안(2~3줄)\n\n"
        f"- 학생: {pseudonym(record)} ({record.get('ctrl_type')})\n"
        f"- 판정/점수: {record.get('status')} / {record.get('total_score')}점 ({record.get('grade')})\n"
        f"- 비고: {record.get('remarks')}\n"
        f"- S1(초기15°): 점수={record.get('s1_score')}, Ts={record.get('s1_ts')}s, maxθ={record.get('s1_max_th')}\n"
        f"- S2(스텝0.5m): 점수={record.get('s2_score')}, Ts={record.get('s2_ts')}s, maxθ={record.get('s2_max_th')}\n"
        f"- S3(외란12N): 점수={record.get('s3_score')}, Ts={record.get('s3_ts')}s, maxθ={record.get('s3_max_th')}\n"
        f"- AI 이상탐지: {anom.get('anomaly_label', '정상')} (위험도 {anom.get('risk_score', 0)}/100)\n\n"
        f"[학생 제출 코드]\n```python\n{code_snippet}\n```\n"
    )


def request_llm_code_review(
    record: dict,
    api_key: str = "",
    model: str = DEFAULT_GEMINI_MODEL,
    timeout_s: float = 20.0,
    consent: bool = False,
) -> dict:
    """Gemini API로 1:1 코드 첨삭을 요청하고, 키 없음/동의 없음/오프라인 시 오프라인 AI 진단으로 자동 폴백.

    consent=True 는 "학생 코드와 채점 결과(학번·성명은 가명 처리)가 Google로 전송됨"을 알리고 동의를 받았다는 뜻입니다.
    """
    offline_fb = generate_ai_feedback(record)
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if key and not consent:
        return {
            "provider": "offline_fallback",
            "used_llm": False,
            "text": offline_fb["text"],
            "note": "외부 전송 동의가 확인되지 않아 아무것도 보내지 않았습니다 — 로컬 오프라인 AI 진단 엔진 결과를 표시합니다.",
        }
    if not key:
        return {
            "provider": "offline_fallback",
            "used_llm": False,
            "text": offline_fb["text"],
            "note": "GEMINI_API_KEY 미설정 — 로컬 오프라인 AI 진단 엔진 결과를 표시합니다.",
        }

    src = ""
    fpath = record.get("filepath", "")
    if fpath and os.path.isfile(fpath):
        try:
            with open(fpath, "r", encoding="utf-8-sig", errors="replace") as f:
                src = f.read()
        except OSError:
            src = ""

    prompt = _build_prompt(record, src, offline_fb)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 700},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "x-goog-api-key": key}, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidates = body.get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
        llm_text = "".join(str(p.get("text", "")) for p in parts).strip()
        if not llm_text:
            raise ValueError("빈 응답")
        return {
            "provider": f"gemini:{model}",
            "used_llm": True,
            "text": llm_text,
            "note": f"생성형 AI ({model}) 1:1 코드 첨삭 완료",
        }
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError) as e:
        return {
            "provider": "offline_fallback",
            "used_llm": False,
            "text": offline_fb["text"],
            "note": f"생성형 AI 연결 불가({type(e).__name__}) — 로컬 오프라인 AI 진단 엔진으로 자동 전환됨",
        }
