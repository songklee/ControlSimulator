"""실험 결과 JSON(docs/ai_experiment_summary.json)을 기반으로
고해상도 비교 차트 PNG 및 발표용 PowerPoint(.pptx)를 자동 생성하는 스크립트.

외부 패키지(python-pptx) 없이 표준 라이브러리(zipfile + xml.sax.saxutils)로
Microsoft PowerPoint / LibreOffice / Google Slides 호환 16:9 OOXML .pptx를 생성합니다.
"""
import json
import os
import zipfile
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, PROJECT_DIR)
DOCS_DIR = os.path.join(PROJECT_DIR, "docs")


def configure_korean_font():
    from csim.plotting import configure_matplotlib_fonts
    configure_matplotlib_fonts()
    plt.rcParams["axes.unicode_minus"] = False


def generate_benchmark_chart(summary: dict, out_png: str):
    """기존 제어기 vs AI 제어기 정량 비교 차트(성공률, 3대점수, 정착시간, 최대각도) 생성."""
    configure_korean_font()
    rows = summary["benchmark_rows"]
    names = [r["controller"].replace("_", "\n") for r in rows]
    colors = ["#78909C" if r["category"] == "Baseline" else "#1565C0" for r in rows]
    colors[-1] = "#00695C"  # ARS-Residual RL 강조

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=160)

    # 1) 다중 가혹 조건 성공률 (Mean ± 95% CI)
    succ = [r["success_rate_mean"] for r in rows]
    succ_ci = [r["success_rate_ci95"] for r in rows]
    axes[0].bar(names, succ, yerr=succ_ci, capsize=4, color=colors, edgecolor="#263238", alpha=0.9)
    axes[0].set_ylim(0, 115)
    axes[0].set_title("다중 초기조건·외란·섭동 성공률 (%)\n(N=30, 95% CI)", fontsize=10, fontweight="bold")
    axes[0].tick_params(axis="x", labelsize=7.5)
    axes[0].grid(axis="y", ls=":", alpha=0.6)
    for i, v in enumerate(succ):
        axes[0].text(i, min(108, v + succ_ci[i] + 2), f"{v:.1f}%", ha="center", fontsize=7.5, fontweight="bold")

    # 2) 표준 3대 시나리오 총점
    sc3 = [r["std_3scen_score"] for r in rows]
    axes[1].bar(names, sc3, color=colors, edgecolor="#263238", alpha=0.9)
    axes[1].set_ylim(0, 112)
    axes[1].set_title("표준 3대 시나리오 총점 (100점 만점)", fontsize=10, fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=7.5)
    axes[1].grid(axis="y", ls=":", alpha=0.6)
    for i, v in enumerate(sc3):
        axes[1].text(i, v + 2, f"{v:.1f}", ha="center", fontsize=7.5, fontweight="bold")

    # 3) 평균 최대 각도 오버슈트 (낮을수록 안정)
    max_th = [r["max_theta_mean"] for r in rows]
    max_th_ci = [r["max_theta_ci95"] for r in rows]
    axes[2].bar(names, max_th, yerr=max_th_ci, capsize=4, color=colors, edgecolor="#263238", alpha=0.9)
    axes[2].set_title("평균 최대 각도 오버슈트 (°)\n(낮을수록 안정, 95% CI)", fontsize=10, fontweight="bold")
    axes[2].tick_params(axis="x", labelsize=7.5)
    axes[2].grid(axis="y", ls=":", alpha=0.6)
    for i, v in enumerate(max_th):
        axes[2].text(i, v + max_th_ci[i] + 1.0, f"{v:.1f}°", ha="center", fontsize=7.5, fontweight="bold")

    fig.suptitle("Control Simulator AI Edition: 기존 제어기 vs AI 제어기 정량 성능 비교", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# 최소 표준 OOXML .pptx 빌더 (16:9, 12192000 x 6858000 EMU)
# ---------------------------------------------------------------------
def _slide_xml(title: str, subtitle: str, bullets: list[str], page_num: int, total_pages: int, has_image: bool = False) -> str:
    bullet_paras = []
    for b in bullets:
        is_sub = b.startswith("  ")
        txt = escape(b.strip())
        sz = 1400 if is_sub else 1700
        indent = 457200 if is_sub else 228600
        bullet_char = "▪ " if is_sub else "• "
        bullet_paras.append(
            f'<a:p><a:pPr marL="{indent}" indent="-171450" spcAft="80000"/>'
            f'<a:r><a:rPr lang="ko-KR" sz="{sz}" dirty="0">'
            f'<a:solidFill><a:srgbClr val="212121"/></a:solidFill>'
            f'<a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/>'
            f'</a:rPr><a:t>{bullet_char}{txt}</a:t></a:r></a:p>'
        )
    body_xml = "".join(bullet_paras)

    body_cy = 2100000 if has_image else 4700000
    img_pic = ""
    if has_image:
        img_pic = (
            '<p:pic>'
            '<p:nvPicPr><p:cNvPr id="4" name="Chart"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            '<p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            '<p:spPr><a:xfrm><a:off x="550000" y="3450000"/><a:ext cx="11092000" cy="3000000"/></a:xfrm>'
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
          <a:p><a:r><a:rPr lang="ko-KR" sz="2600" b="1" dirty="0"><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/></a:rPr><a:t>{escape(title)}</a:t></a:r></a:p>
          <a:p><a:r><a:rPr lang="ko-KR" sz="1300" dirty="0"><a:solidFill><a:srgbClr val="BBDEFB"/></a:solidFill><a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/></a:rPr><a:t>{escape(subtitle)}</a:t></a:r></a:p>
        </p:txBody>
      </p:sp>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="3" name="Content"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:spPr>
          <a:xfrm><a:off x="550000" y="1300000"/><a:ext cx="11092000" cy="{body_cy}"/></a:xfrm>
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
          <a:xfrm><a:off x="550000" y="6450000"/><a:ext cx="11092000" cy="300000"/></a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
          <a:noFill/>
        </p:spPr>
        <p:txBody>
          <a:bodyPr/>
          <a:lstStyle/>
          <a:p><a:pPr algn="r"/><a:r><a:rPr lang="ko-KR" sz="1000" dirty="0"><a:solidFill><a:srgbClr val="607D8B"/></a:solidFill><a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/></a:rPr><a:t>Control Simulator AI Edition | {page_num} / {total_pages}</a:t></a:r></a:p>
        </p:txBody>
      </p:sp>
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>'''


def build_pptx(slides_data: list[dict], out_pptx: str, chart_png: str | None = None):
    n = len(slides_data)
    with zipfile.ZipFile(out_pptx, "w", zipfile.ZIP_DEFLATED) as zf:
        # [Content_Types].xml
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

        if chart_png and os.path.isfile(chart_png):
            zf.write(chart_png, "ppt/media/chart1.png")

        for idx, sd in enumerate(slides_data, 1):
            has_img = bool(sd.get("has_image")) and chart_png and os.path.isfile(chart_png)
            zf.writestr(
                f"ppt/slides/slide{idx}.xml",
                _slide_xml(sd["title"], sd["subtitle"], sd["bullets"], idx, n, has_image=has_img),
            )
            rels = ['  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>']
            if has_img:
                rels.append('  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/chart1.png"/>')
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

    chart_png = os.path.join(DOCS_DIR, "ai_benchmark_chart.png")
    generate_benchmark_chart(summary, chart_png)

    rows = {r["controller"]: r for r in summary["benchmark_rows"]}
    pid_old = rows["기존_PID"]
    pid_bo = rows["AI_BO_최적화_PID"]
    lqr_old = rows["기존_LQR(기준정답)"]
    rl_new = rows["AI_강화학습_ResidualRL"]
    ml = summary["ml_predictor"]
    par = summary["parallel_speedup"]

    slides = [
        {
            "title": "Control Simulator AI Edition",
            "subtitle": "도립진자 제어기 자동 검증 · 강화학습 설계 · 베이지안 최적화 · 이상탐지 통합 플랫폼",
            "bullets": [
                "출품 분야: AI 기반 공학 제어 자동 설계 및 지능형 교육·검증 플랫폼",
                "기반 시스템: Control Simulator 4.0 (비선형 RK4 카트-폴 + 프로세스 격리 일괄 채점)",
                "핵심 진화: AI 기술 0% -> 5대 AI 코어 모듈 + 이중 보안 샌드박스 + 병렬 가속 통합",
                "검증 원칙: 모든 성능 지표는 학습/평가 분리(N=30 다중 시나리오) 및 자동 테스트로 실증",
            ],
        },
        {
            "title": "1. 기존 프로그램 기술 감사 및 한계점",
            "subtitle": "Phase 1–2 정밀 코드 감사 및 수치·보안 실측 결과",
            "bullets": [
                "[Critical] AI/ML 핵심 기술 부재 (0%) -> 경진대회 출품 요건 미달",
                "[Critical] 악성 학생 코드 보안 방어 부재 -> os.system/subprocess/파일쓰기 무제한 허용",
                "[High] 완화 채점 비단조성 버그 발견 -> Ts=inf(22.9점) > Ts=8.0s(22.4점) 역전 현상",
                "[High] 순차 실행 병목(1.34s/file) 및 GUI 유사도 검사 메인스레드 블로킹",
                "[Medium] 선형화 행렬 A에서 진자 감쇠 dp=0.002 누락 (최대 오차 0.1061)",
            ],
        },
        {
            "title": "2. AI 아키텍처 및 선택적 적용 원칙",
            "subtitle": "AI가 실질적 성능 향상을 입증할 수 있는 5대 영역에만 정교하게 적용",
            "bullets": [
                "1) ARS-Residual RL (csim/ai/rl_controller.py): CARE LQR + 기함수 비선형 신경망 잔차 정책",
                "2) Bayesian Optimization (csim/ai/optimizer.py): GP(Matérn 5/2) + Expected Improvement 자동 튜닝",
                "3) Early-Horizon ML Predictor (csim/ai/predictor.py): 0.8초 초기 응답으로 8초 최종 성능 예측",
                "4) Physics-Informed Anomaly Detector (csim/ai/anomaly.py): IsolationForest + 물리 특징 6종 이상 분류",
                "5) AI 자연어 진단 엔진 (csim/ai/advisor.py): 오프라인 결정론적 공학 해석 및 파라미터 처방",
                "비-AI 유지 원칙: RK4 물리 적분, 채점 산술, 프로세스 격리, CSV 저장은 결정론적 공학 유지",
            ],
        },
        {
            "title": "3. 핵심 AI 기술 ① — ARS-Residual RL 강건 제어기",
            "subtitle": "선형 LQR의 대각도·포화·섭동 한계를 비선형 잔차 강화학습으로 돌파",
            "bullets": [
                "구조: u(e) = clip(-K_LQR·e - K_res·e + α·tanh(π_NN(e)), ±20N)",
                "  기함수(Odd-Symmetric) MLP 설계로 평형점(e=0)에서 정확히 u=0 보장",
                "학습: Augmented Random Search (ARS V2-t) + Domain Randomization (±26°, ±18N, ±15% 섭동)",
                f"학습 보상 향상: {summary['rl_training']['baseline_reward']:.2f} -> {summary['rl_training']['best_reward']:.2f} ({summary['rl_training']['elapsed_s']:.1f}s)",
                "독립 .py 파일 자동 내보내기 지원 -> 시뮬레이터 즉시 검증 PASS 달성",
            ],
        },
        {
            "title": "4. 핵심 AI 기술 ② — Bayesian Optimization 자동 튜닝",
            "subtitle": "적은 시뮬레이션 횟수로 비선형 다중 시나리오 최적 파라미터 탐색",
            "bullets": [
                "모델: Gaussian Process (Matérn 5/2 + WhiteKernel) + Expected Improvement (EI)",
                "대상: 이중 루프 PID (6차원), 상태피드백 K (4차원), 근궤적 진상 보상기 (6차원)",
                f"내장 PID 자동 튜닝 실증: 3대 시나리오 총점 {pid_old['std_3scen_score']:.1f}점 -> {pid_bo['std_3scen_score']:.1f}점 (+{pid_bo['std_3scen_score']-pid_old['std_3scen_score']:.1f}점)",
                f"다중 가혹 조건 성공률: 기존 PID {pid_old['success_rate_mean']:.1f}% -> AI BO-PID {pid_bo['success_rate_mean']:.1f}%",
            ],
        },
        {
            "title": "5. 핵심 AI 기술 ③ — ML 조기 예측 · 이상탐지 · 자연어 진단",
            "subtitle": "채점 자동화를 넘어 지능형 제어 공학 코칭으로 확장",
            "bullets": [
                f"Early-Horizon ML 예측기 (0.8s -> 8.0s, N={ml['n_total']}, Train/Test 70/30 분리):",
                f"  5-Fold CV R²={ml['cv_r2_mean']:.4f}±{ml['cv_r2_std']:.4f} | Test R²={ml['test_r2']:.4f}, MAE={ml['test_mae']:.2f}점, Acc={ml['test_acc']*100:.1f}%",
                f"  추론 속도: 샘플당 {ml['infer_ms_per_sample']:.3f}ms (전체 시뮬레이션 대비 초고속 스크리닝)",
                "Physics-Informed IsolationForest: 채터링·포화과다·리미트사이클·드리프트·조기발산 6종 자동 탐지",
                "AI 자연어 진단: 시나리오별 실패 원인 및 구체적 게인 조정 방향을 한국어 리포트로 자동 생성",
            ],
        },
        {
            "title": "6. 정량 성능 검증 — 기존 방식 vs AI 방식 (N=30, 95% CI)",
            "subtitle": "학습(seed=42)과 평가(seed=2026) 완전 분리 · 다중 초기조건(±31°)/강외란(±20N)/섭동(±18%)",
            "bullets": [
                f"기존 PID: 성공률 {pid_old['success_rate_mean']:.1f}% (±{pid_old['success_rate_ci95']:.1f}) -> AI BO-PID: {pid_bo['success_rate_mean']:.1f}% (±{pid_bo['success_rate_ci95']:.1f})",
                f"기존 LQR: 성공률 {lqr_old['success_rate_mean']:.1f}%, maxθ {lqr_old['max_theta_mean']:.1f}° -> AI Residual RL: 성공률 {rl_new['success_rate_mean']:.1f}%, maxθ {rl_new['max_theta_mean']:.1f}°",
            ],
            "has_image": True,
        },
        {
            "title": "7. 보안 격리 · 병렬 가속 · 품질 검증 결과",
            "subtitle": "실제 경진대회 및 교육 현장 투입을 위한 엔지니어링 완성도",
            "bullets": [
                "이중 악성코드 차단(--safe-mode): AST 정적 금지 API 검사 + PEP 578 런타임 감사 훅",
                "  subprocess, os.system, socket, eval, 파일 쓰기 등 흔한 위험 호출을 사전 차단 (완전한 샌드박스는 아님)",
                f"병렬 워커 가속(--workers 4): 순차 {par['seq_s']:.2f}s -> 병렬 {par['par4_s']:.2f}s ({par['speedup']:.2f}배 속도 향상)",
                "수학적·공정성 보완: 진자 감쇠 포함 야코비안(오차 <1e-8) 및 단조성 채점 옵션 구현",
                "자동 테스트: 기존 회귀·격리·GUI 테스트 + 신규 AI/보안/재현성 테스트 수록 (격리 테스트는 Windows 기준)",
            ],
        },
        {
            "title": "8. GUI/CLI 시연 시나리오 및 출품 판정",
            "subtitle": "5분 라이브 시연 구성 및 최종 품질 게이트",
            "bullets": [
                "[1분] --check-env 환경 점검 + test_submissions 병렬·보안 가드 일괄 채점 시연",
                "[1분] 악성 코드(파일쓰기/명령실행) 차단 & 무한루프 TIMEOUT 격리 라이브 시연",
                "[1.5분] GUI 'AI 진단·최적화' 창 -> 이상탐지·자연어 진단 + PID BO 자동 최적화(71.7->100점)",
                "[1.5분] ARS-Residual RL 학습 및 가혹 조건(28°+18N+섭동) LQR 대비 안정화 시연",
                "최종 판정: AI 경진대회 출품 적합 (PASS) — 정량 실증·보안·재현성·문서화 완료",
            ],
        },
    ]

    out_pptx = os.path.join(DOCS_DIR, "Control_Simulator_AI_Presentation.pptx")
    build_pptx(slides, out_pptx, chart_png=chart_png)
    print(f"Chart saved: {chart_png}")
    print(f"PPTX saved : {out_pptx} ({len(slides)} slides)")


if __name__ == "__main__":
    main()
