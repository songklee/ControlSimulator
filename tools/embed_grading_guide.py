"""학생용 채점 가이드(tools/student_grading_guide.html)를 template_generator.html 안에 넣습니다.

- 점수표는 csim/engine.py 의 실제 채점 함수(score_scenario)로 계산해서 넣으므로 코드와 어긋나지 않습니다.
- 학번·성명·물리 파라미터 같은 학생별 값({{SID}} 등)은 템플릿 생성기가 다운로드 때 채웁니다.
- 채점 기준(csim/engine.py)이나 가이드 문구를 고친 뒤에는 이 스크립트를 다시 실행하십시오.
    python tools/embed_grading_guide.py          # 갱신
    python tools/embed_grading_guide.py --check  # 어긋났는지만 확인 (어긋나면 종료 코드 1)
"""
import html as html_lib
import json
import os
import re
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

from csim.engine import BatchSimulationEngine  # noqa: E402

GUIDE_SRC = os.path.join(PROJECT_DIR, "tools", "student_grading_guide.html")
NOTICE_SRC = os.path.join(PROJECT_DIR, "tools", "guide_notice.json")
GENERATOR = os.path.join(PROJECT_DIR, "template_generator.html")
MARK_RE = re.compile(r"/\*GUIDE_BEGIN\*/.*?/\*GUIDE_END\*/", re.S)


def build_score_table() -> str:
    """정착시간별 시나리오 점수표(정상상태 오차 점수 20% 전부 받은 경우)를 HTML로 만든다."""
    scen = {s["key"]: s["max_pts"] for s in BatchSimulationEngine.SCENARIOS}

    def pts(ts, max_pts):
        m = {"failed_reason": None, "Ts": ts, "ss_err_x": 0.0, "ss_err_theta": 0.0, "max_theta_deg": 10.0}
        return BatchSimulationEngine.score_scenario(m, max_pts)

    rows = [(3.0, "3.0초 이하"), (4.0, "4.0초"), (5.0, "5.0초"), (6.0, "6.0초"), (7.0, "7.0초"), (8.0, "8.0초")]
    html = ["<table>", "<tr><th>정착시간 Ts</th><th>S1·S2 (35점 만점)</th><th>S3 (30점 만점)</th></tr>"]
    for ts, label in rows:
        html.append(f"<tr><td>{label}</td><td>{pts(ts, scen['S1']):.1f}점</td><td>{pts(ts, scen['S3']):.1f}점</td></tr>")
    base1, base3 = scen["S1"] * 0.60, scen["S3"] * 0.60
    html.append(
        f"<tr><td>8초 안에 못 들어감 (Ts = ∞)</td><td>{base1:.1f}점 + 오차 점수 (최대 {scen['S1'] * 0.40 * 0.15:.1f}점)</td>"
        f"<td>{base3:.1f}점 + 오차 점수 (최대 {scen['S3'] * 0.40 * 0.15:.1f}점)</td></tr>"
    )
    html.append("</table>")
    html.append('<p class="small">Ts가 3초 이하이면 정착시간 점수가 전부, 3~5초는 부분, 5~8초는 더 적게 들어갑니다. (표의 마지막 줄은 기본 40%와 정상상태 오차 20%를 합친 값입니다.)</p>')
    return "\n".join(html)


def build_notice() -> str:
    """tools/guide_notice.json 에서 값이 있는 항목만 모아 '교수자 공지' 칸을 만든다. 모두 비었으면 빈 문자열."""
    if not os.path.isfile(NOTICE_SRC):
        return ""
    with open(NOTICE_SRC, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    rows = []
    for key, value in data.items():
        if key.startswith("_") or not str(value).strip():
            continue
        text = html_lib.escape(str(value).strip()).replace("\n", "<br>")
        rows.append(f"<tr><th>{html_lib.escape(key)}</th><td>{text}</td></tr>")
    if not rows:
        return ""
    return '<div class="box ok"><strong>교수자 공지</strong><table>' + "".join(rows) + "</table></div>"


def build_guide_source() -> str:
    with open(GUIDE_SRC, "r", encoding="utf-8") as f:
        text = f.read()
    assert "{{SCORE_TABLE}}" in text
    assert "{{NOTICE}}" in text
    return text.replace("{{SCORE_TABLE}}", build_score_table()).replace("{{NOTICE}}", build_notice())


def render_block(guide_html: str) -> str:
    # </script> 같은 문자열이 들어 있어도 HTML이 깨지지 않게 '<'를 이스케이프한다.
    literal = json.dumps(guide_html, ensure_ascii=False).replace("<", "\\u003c")
    return "/*GUIDE_BEGIN*/" + literal + "/*GUIDE_END*/"


def main() -> int:
    check_only = "--check" in sys.argv[1:]
    block = render_block(build_guide_source())
    with open(GENERATOR, "r", encoding="utf-8") as f:
        html = f.read()
    if not MARK_RE.search(html):
        print("template_generator.html 에 /*GUIDE_BEGIN*/ ... /*GUIDE_END*/ 자리가 없습니다.", file=sys.stderr)
        return 2
    new_html = MARK_RE.sub(lambda _m: block, html, count=1)
    if check_only:
        if new_html != html:
            print("채점 가이드가 최신이 아닙니다. python tools/embed_grading_guide.py 를 실행하십시오.", file=sys.stderr)
            return 1
        print("채점 가이드가 최신입니다.")
        return 0
    with open(GENERATOR, "w", encoding="utf-8", newline="") as f:
        f.write(new_html)
    print("template_generator.html 에 채점 가이드를 넣었습니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
