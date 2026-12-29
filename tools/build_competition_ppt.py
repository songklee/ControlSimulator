"""전주대학교 2026학년도 AI 활용 우수사례 경진대회 발표용 PPTX 자동 생성 스크립트.

수업·업무 혁신 사례(현장 문제 -> AI 협업 개발 + 내장 AI -> 102개 일괄 채점 & 원본 PASS vs 복사 FAIL
-> 1:1 AI 피드백 HTML 자동 생성 -> 정량 성과 및 전주대 타 학과 확산 모델) 스토리라인으로
실측 차트(class_dashboard_chart.png, ai_benchmark_chart.png)를 삽입해 11장 PPTX를 생성합니다.
"""
import json
import os
import sys
import zipfile
from xml.sax.saxutils import escape

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
DOCS_DIR = os.path.join(PROJECT_DIR, "docs")

# ---- 발표자 입력값 (사실만 기입. None이면 해당 문구를 슬라이드에 넣지 않습니다) ----
# 수동으로 채점하던 때 실제로 걸린 시간(분). 직접 기록한 값만 넣으십시오.
MANUAL_GRADING_MINUTES = None
# 일괄 채점 실측 시간(초): 102개, 4워커, 4코어 리눅스 환경에서 측정한 값. 발표 PC에서 다시 재서 바꾸십시오.
BATCH_GRADING_SECONDS = 13
BATCH_FILE_COUNT = 102


def _speed_claim() -> str:
    base = f"{BATCH_FILE_COUNT}개 일괄 채점 약 {BATCH_GRADING_SECONDS}초(4코어 실측)"
    if MANUAL_GRADING_MINUTES:
        return f"{base} (수동 채점 약 {MANUAL_GRADING_MINUTES}분 -> 약 {MANUAL_GRADING_MINUTES * 60 / BATCH_GRADING_SECONDS:.0f}배 빠름)"
    return base


def _pct(old: float, new: float) -> str:
    return f"{(new - old) / old * 100:+.1f}%"


def _slide_xml(title: str, subtitle: str, bullets: list[str], page_num: int, total_pages: int, img_rid: str = "") -> str:
    bullet_paras = []
    for b in bullets:
        is_sub = b.startswith("  ")
        txt = escape(b.strip())
        sz = 1350 if is_sub else 1650
        indent = 457200 if is_sub else 228600
        bullet_char = "▪ " if is_sub else "• "
        bullet_paras.append(
            f'<a:p><a:pPr marL="{indent}" indent="-171450" spcAft="75000"/>'
            f'<a:r><a:rPr lang="ko-KR" sz="{sz}" dirty="0">'
            f'<a:solidFill><a:srgbClr val="1E293B"/></a:solidFill>'
            f'<a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/>'
            f'</a:rPr><a:t>{bullet_char}{txt}</a:t></a:r></a:p>'
        )
    body_xml = "".join(bullet_paras)

    body_cy = 1850000 if img_rid else 4800000
    img_pic = ""
    if img_rid:
        img_pic = (
            '<p:pic>'
            '<p:nvPicPr><p:cNvPr id="4" name="Chart"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{img_rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            '<p:spPr><a:xfrm><a:off x="550000" y="3150000"/><a:ext cx="11092000" cy="3250000"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            '</p:pic>'
        )

    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="F8FAFC"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="2" name="HeaderBar"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:spPr>
          <a:xfrm><a:off x="0" y="0"/><a:ext cx="12192000" cy="1120000"/></a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
          <a:solidFill><a:srgbClr val="0D47A1"/></a:solidFill>
        </p:spPr>
        <p:txBody>
          <a:bodyPr lIns="450000" tIns="140000" rIns="300000" bIns="100000"/>
          <a:lstStyle/>
          <a:p><a:r><a:rPr lang="ko-KR" sz="2500" b="1" dirty="0"><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/></a:rPr><a:t>{escape(title)}</a:t></a:r></a:p>
          <a:p><a:r><a:rPr lang="ko-KR" sz="1250" dirty="0"><a:solidFill><a:srgbClr val="BBDEFB"/></a:solidFill><a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/></a:rPr><a:t>{escape(subtitle)}</a:t></a:r></a:p>
        </p:txBody>
      </p:sp>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="3" name="Content"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:spPr>
          <a:xfrm><a:off x="550000" y="1280000"/><a:ext cx="11092000" cy="{body_cy}"/></a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
          <a:noFill/>
        </p:spPr>
        <p:txBody>
          <a:bodyPr wrap="square"/>
          <a:lstStyle/>
          {body_xml}
        </p:txBody>
      </p:sp>
      {img_pic}
      <p:sp>
        <p:nvSpPr><p:cNvPr id="5" name="Footer"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:spPr>
          <a:xfrm><a:off x="550000" y="6460000"/><a:ext cx="11092000" cy="280000"/></a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
          <a:noFill/>
        </p:spPr>
        <p:txBody>
          <a:bodyPr/>
          <a:lstStyle/>
          <a:p><a:pPr algn="r"/><a:r><a:rPr lang="ko-KR" sz="1000" dirty="0"><a:solidFill><a:srgbClr val="64748B"/></a:solidFill><a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/></a:rPr><a:t>전주대학교 2026학년도 AI 활용 우수사례 경진대회 | {page_num} / {total_pages}</a:t></a:r></a:p>
        </p:txBody>
      </p:sp>
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>'''


def build_multi_image_pptx(slides_data: list[dict], out_pptx: str):
    n = len(slides_data)
    with zipfile.ZipFile(out_pptx, "w", zipfile.ZIP_DEFLATED) as zf:
        slide_overrides = "\n".join(
            f'  <Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            for i in range(1, n + 1)
        )
        zf.writestr(
            "[Content_Types].xml",
            f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
{slide_overrides}
</Types>''',
        )
        zf.writestr(
            "_rels/.rels",
            '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>''',
        )
        sld_ids = "\n".join(f'    <p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, n + 1))
        zf.writestr(
            "ppt/presentation.xml",
            f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst>
{sld_ids}
  </p:sldIdLst>
  <p:sldSz cx="12192000" cy="6858000"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>''',
        )
        pres_rels = ['  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>']
        for i in range(1, n + 1):
            pres_rels.append(
                f'  <Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            )
        zf.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            + "\n".join(pres_rels)
            + "\n</Relationships>",
        )
        zf.writestr(
            "ppt/slideMasters/slideMaster1.xml",
            '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>''',
        )
        zf.writestr(
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
</Relationships>''',
        )
        zf.writestr(
            "ppt/slideLayouts/slideLayout1.xml",
            '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">
  <p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>''',
        )
        zf.writestr(
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>''',
        )

        img_counter = 0
        for idx, sd in enumerate(slides_data, 1):
            img_path = sd.get("image_path")
            img_rid = ""
            rels = ['  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>']
            if img_path and os.path.isfile(img_path):
                img_counter += 1
                media_name = f"image{img_counter}.png"
                zf.write(img_path, f"ppt/media/{media_name}")
                img_rid = "rId2"
                rels.append(f'  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{media_name}"/>')

            zf.writestr(
                f"ppt/slides/slide{idx}.xml",
                _slide_xml(sd["title"], sd["subtitle"], sd["bullets"], idx, n, img_rid=img_rid),
            )
            zf.writestr(
                f"ppt/slides/_rels/slide{idx}.xml.rels",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                + "\n".join(rels)
                + "\n</Relationships>",
            )


def main():
    summary_path = os.path.join(DOCS_DIR, "ai_experiment_summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    rows = {r["controller"]: r for r in summary["benchmark_rows"]}
    pid_old = rows["기존_PID"]
    pid_bo = rows["AI_BO_최적화_PID"]
    lqr_old = rows["기존_LQR(기준정답)"]
    rl_new = rows["AI_강화학습_ResidualRL"]
    ml = summary["ml_predictor"]

    dash_png = os.path.join(DOCS_DIR, "class_dashboard_sample", "class_dashboard_chart.png")
    bench_png = os.path.join(DOCS_DIR, "ai_benchmark_chart.png")

    slides = [
        {
            "title": "AI 기반 공학 설계 과제 자동 검증 · 1:1 코칭 플랫폼",
            "subtitle": "전주대학교 2026학년도 AI 활용 우수사례 경진대회 출품작 (수업 · 업무 혁신 사례)",
            "bullets": [
                "대상 교과: 공학 전공 「현대제어이론」 도립진자 제어기 설계 텀프로젝트 (약 34명 × 3종 = 102개 제출물 규모)",
                "이중 AI 활용 전략:",
                "  ① 개발 과정의 AI 활용: AI 에이전트와 협업해 보안·병렬·자동설치·테스트 아키텍처 고도화",
                "  ② 시스템 내부의 AI 탑재: 이상탐지 · 1:1 맞춤형 피드백(오프라인+Gemini) · BO/강화학습",
                f"핵심 성과: {_speed_claim()}, 복사 의심 자동 탐지, 전 학생 1:1 AI 리포트 자동 발급",
                "데이터 안내: 시연·검증에는 실제 학번 구조를 본뜬 가상 제출물 102개(자체 생성)를 사용했습니다",
            ],
        },
        {
            "title": "1. 수업 현장의 문제 — 교수자가 겪던 4가지 한계",
            "subtitle": "전통적 코딩·설계 과제 운영의 구조적 병목",
            "bullets": [
                "채점 업무 과부하: 약 34명 × 3종 = 102개 제어기 코드를 하나씩 실행·검증해야 함",
                "실행 안정성·보안 위험: 무한루프, 문법 오류, 악성 시스템 호출이 채점 PC를 멈추거나 위협",
                "코드 복사(부정행위) 확산: 동일한 물리 문제에서는 파일명·이름만 바꿔 제출해도 적발이 어려움",
                "1:1 피드백의 불가능성: 점수만 통보할 뿐 '왜 실패했고 어떤 파라미터를 고쳐야 하는지' 개별 코칭 불가",
            ],
        },
        {
            "title": "2. 해결 전략 — 공정한 물리 검증 + AI 지능형 코칭 분리 설계",
            "subtitle": "AI를 무리하게 끼워 넣지 않고, 가장 효과적인 영역에 정교하게 적용",
            "bullets": [
                "[비-AI 공정 코어] 비선형 RK4 물리 시뮬레이션, 100점 채점 공식, 기본 보안 가드(AST+PEP 578)",
                "[학번 개인화 복사 억제] 학번 SHA-256 해시로 학생마다 서로 다른 물리 플랜트(M, m, b, l, I) 배정",
                "[AI 코어 ① 이상탐지] IsolationForest + 물리 특징 10종으로 채터링·포화 과다 등 숨은 위험 탐지",
                "[AI 코어 ② 1:1 코칭] 학생별 HTML 피드백 리포트 일괄 생성 + 선택적 Gemini API 줄 단위 코드 첨삭",
                "[AI 코어 ③ 자동 설계·최적화] Bayesian Optimization & ARS-Residual RL로 개선 기준선 자동 제시",
            ],
        },
        {
            "title": "3. 복사 억제 — '원본 PASS vs 복사 FAIL' 가상 사례 검증",
            "subtitle": "학번별 개인화 플랜트 + 수강생 명단 CSV 대조 + 동일 학번 도용 자동 탐지",
            "bullets": [
                "검증 사례 (student/ 가상 제출물 102개 · 복사 2쌍은 검증용으로 일부러 넣은 것이며 실제 적발 결과가 아닙니다):",
                "  원본 학생 (202156036 이나래, 가벼운 플랜트 M=0.42kg): 본인 설계로 96.6점 (PASS, A+)",
                "  복사 학생 (202411278 심소율, 무거운 플랜트 M=0.58kg): 동일 코드 복사 제출 -> S3 트랙이탈 59.4점 (FAIL!)",
                "우회 시도 대응: 파일명·코드 학번을 바꿔도 '동일 학번·상이 성명' 자동 탐지 및 명단 CSV 기준 채점으로 대응",
                "유사도 검사 결과(가상 데이터): 전체 1,683쌍 중 심어 둔 복사 2쌍을 모두 탐지, 오탐 0건 — 실제 수업 데이터로는 아직 검증하지 않음",
            ],
        },
        {
            "title": "4. 수업 종합 분석 대시보드 — 한눈에 보는 수업 현황",
            "subtitle": f"{BATCH_FILE_COUNT}개 제어기 병렬 채점(약 {BATCH_GRADING_SECONDS}초, 4코어 실측) · 성적 분포 · 유형별·등급별·AI 이상탐지 시각화 (가상 데이터)",
            "bullets": [
                "버튼 1회 클릭으로 교수용 종합 대시보드(HTML+PNG)와 학생별 1:1 피드백을 일괄 생성",
                "대시보드에서 성적 분포, 제어기 유형별 평균, 복사 의심 목록, 학생별 1:1 리포트 바로가기 제공",
            ],
            "image_path": dash_png,
        },
        {
            "title": "5. 모든 학생에게 1:1 AI 튜터를 — 맞춤형 피드백 자동화",
            "subtitle": "오프라인 결정론적 AI 진단 + 선택적 생성형 AI(Gemini) 하이브리드 코칭",
            "bullets": [
                "학생별 Standalone HTML 리포트 자동 생성 (LMS에 그대로 배포 가능):",
                "  ① S1/S2/S3 정량 지표 + 실제 응답 그래프 인라인 포함",
                "  ② AI 이상탐지 위험도(0~100), 채터링 지수, 구동기 포화율 진단",
                "  ③ '어느 게인/극점을 어느 방향으로 조정하라'는 구체적 튜닝 처방",
                "생성형 AI(Gemini) 선택 연동: API 키 입력 + 전송 동의 확인 시에만 동작, 학번·성명은 가명 처리 후 전송 (오프라인 시 자동 폴백)",
            ],
        },
        {
            "title": "6. 기존 제어기 vs AI 제어기 정량 비교",
            "subtitle": "학습(seed=42) / 평가(seed=2026) 완전 분리 · N=30 다중 초기조건(±31°)/강외란(±20N)/섭동(±18%)",
            "bullets": [
                f"AI Bayesian Opt PID: 기존 PID 대비 3대 점수 {pid_old['std_3scen_score']:.1f}->{pid_bo['std_3scen_score']:.1f}점, 정착시간 {pid_old['settling_ts_mean']:.2f}s->{pid_bo['settling_ts_mean']:.2f}s ({_pct(pid_old['settling_ts_mean'], pid_bo['settling_ts_mean'])}; 비교 기준 PID는 튜닝하지 않은 기본값)",
                f"AI ARS-Residual RL: 기준 정답 LQR 대비 정착시간 {lqr_old['settling_ts_mean']:.2f}s->{rl_new['settling_ts_mean']:.2f}s ({_pct(lqr_old['settling_ts_mean'], rl_new['settling_ts_mean'])}; 95% CI {'비중첩' if rl_new['settling_ts_mean'] + rl_new['settling_ts_ci95'] < lqr_old['settling_ts_mean'] - lqr_old['settling_ts_ci95'] else '중첩'}), 최대각도 {lqr_old['max_theta_mean']:.1f}°->{rl_new['max_theta_mean']:.1f}°",
            ],
            "image_path": bench_png,
        },
        {
            "title": "7. 엔지니어링 완성도 — 설치·보안·테스트",
            "subtitle": "설치 안내 · 기본 보안 가드 · 자동 테스트 수록",
            "bullets": [
                "설치 부트스트랩: 누락 라이브러리를 확인해 설치 명령을 안내하고, --auto-install 옵션을 준 경우에만 pip로 설치",
                "기본 보안 가드(AST + PEP 578): subprocess, os.system, socket, 파일 쓰기 등 흔한 위험 호출을 사전 차단 (완전한 샌드박스는 아니므로 신뢰할 수 없는 코드는 별도 환경에서 채점)",
                f"Early-Horizon ML 조기 예측기: 0.8s 초기응답으로 8.0s 성능 예측 (Test R²={ml['test_r2']:.4f}, 추론 {ml['infer_ms_per_sample']:.3f}ms; 자체 시뮬레이터가 만든 합성 {ml['n_total']}개 기준이며 실제 제출물로는 미검증)",
                "자동 테스트: 회귀·격리·보안·도용방지·AI·GUI pytest 약 100개 수록 (프로세스 격리 테스트는 Windows 기준, Linux에서는 일부 실패)",
            ],
        },
        {
            "title": "8. 정량 성과 요약 및 전주대학교 타 학과 확산 모델",
            "subtitle": "한 교과목에서 시작해 다른 과제형 수업으로 넓힐 수 있는지 검토",
            "bullets": [
                f"정량적 업무 혁신: {_speed_claim()}, 1:1 피드백을 전 학생 대상으로 자동 생성 가능",
                "교육적 효과(기대): 학번별 개인화 문제로 복사 제출을 억제하고, 즉각적 AI 피드백으로 자기주도 학습을 돕는 것이 목표 — 실제 수업 적용 효과는 다음 학기에 측정 예정",
                "확산 가능성: 물리 엔진 모듈만 교체하면 다른 제어·로봇·코딩 과제에도 쓸 수 있는 구조 (다른 과목 적용은 아직 시험하지 않음)",
                "  -> '학번 개인화 + 프로세스 격리 + 1:1 AI 코칭' 구조를 일반화하는 것이 다음 과제",
            ],
        },
        {
            "title": "9. AI 결과를 그대로 믿지 않고 검증한 과정",
            "subtitle": "AI 협업 개발의 한계와 사람의 확인 — 출품 전 AI 코드 감사에서 고친 것",
            "bullets": [
                "발표 문구 점검: 가상 데이터로 얻은 수치를 실제 수업 성과처럼 쓴 곳을 찾아 '가상 데이터' 표기로 정정",
                "측정하지 않은 수치(\"수 시간\", \"21초\")와 \"100% 차단·100% 통과\" 같은 단정 표현 삭제, 재측정한 값으로 교체",
                "개인정보: 생성형 AI로 학번·성명이 그대로 전송되던 부분을 가명 처리 + 동의 확인으로 변경",
                "설치 안전: 누락 라이브러리를 묻지 않고 설치하던 동작을 --auto-install 옵션을 줄 때만 설치하도록 변경",
                "AI 활용 기록: docs/AI_USAGE_LOG.md (사용한 AI, 대표 프롬프트, AI가 틀린 사례, 사람이 확인한 방법)",
            ],
        },
        {
            "title": "10. 라이브 시연 시나리오 (5분) 및 Q&A",
            "subtitle": "인터넷 없이도 재현 가능한 라이브 데모 (Gemini 첨삭은 API 키·동의가 있을 때만)",
            "bullets": [
                f"[1분] {BATCH_FILE_COUNT}개 병렬 채점(약 {BATCH_GRADING_SECONDS}초) + 기본 보안 가드 + 명단 CSV 대조 시연",
                "[1분] 원본 PASS(202156036, 96.6점) vs 복사 FAIL(202411278, 59.4점) 다중 궤적 비교 & 복사 의심 탐지(가상 사례)",
                "[1.5분] '대시보드·1:1리포트' 클릭 -> 수업 종합 대시보드 + 학생 개별 AI 피드백 HTML 브라우저 오픈",
                "[1.5분] 'AI 진단·최적화' 창 -> BO-PID 자동 튜닝(71->100점) 및 Gemini 1:1 코드 첨삭 시연",
                "감사합니다. 질의응답을 받겠습니다.",
            ],
        },
    ]

    out_pptx = os.path.join(DOCS_DIR, "JJU_2026_AI_Case_Contest_Presentation.pptx")
    build_multi_image_pptx(slides, out_pptx)
    print(f"Competition PPTX created: {out_pptx} ({len(slides)} slides)")


if __name__ == "__main__":
    main()
