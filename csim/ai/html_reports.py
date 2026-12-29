"""학생별 1:1 AI 맞춤형 피드백 HTML 리포트 및 교수용 수업 종합 대시보드 생성 모듈."""
import base64
from collections import Counter
from datetime import datetime
from html import escape
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .advisor import generate_ai_feedback, generate_batch_ai_summary
from .anomaly import AnomalyDetector

_BADGE_COLORS = {
    "PASS": ("#1B5E20", "#E8F5E9"),
    "WARN": ("#E65100", "#FFF3E0"),
    "FAIL": ("#B71C1C", "#FFEBEE"),
    "TIMEOUT": ("#4E342E", "#EFEBE9"),
    "ERROR": ("#4A148C", "#F3E5F5"),
}


def _configure_font():
    from ..plotting import configure_matplotlib_fonts
    configure_matplotlib_fonts()


def _fig_to_b64_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_student_chart_b64(record: dict) -> str:
    trajs = record.get("trajectories") or {}
    if not trajs:
        return ""
    _configure_font()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), dpi=120)
    for ax, (key, title) in zip(axes, (("S1", "S1: 초기각도 15°"), ("S2", "S2: 위치 추종 0.5m"), ("S3", "S3: 충격 외란 12N"))):
        tr = trajs.get(key)
        if not tr or len(tr.get("t", [])) == 0:
            ax.set_title(f"{title} (데이터 없음)", fontsize=9)
            ax.axis("off")
            continue
        t = tr["t"]
        ax.plot(t, tr["theta_deg"], color="#D84315", lw=1.6, label="각도 θ(°)")
        ax2 = ax.twinx()
        ax2.plot(t, tr["x"], color="#1565C0", lw=1.4, ls="--", label="위치 x(m)")
        if key == "S2":
            ax2.axhline(0.5, color="#2E7D32", ls=":", lw=1.0)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("시간 (s)", fontsize=8)
        ax.set_ylabel("각도 (°)", color="#D84315", fontsize=8)
        ax2.set_ylabel("위치 (m)", color="#1565C0", fontsize=8)
        ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    return _fig_to_b64_png(fig)


def _render_class_dashboard_chart(records: list[dict], ai_summary: dict, out_png: str | None = None) -> str:
    """수업 종합 4-패널 분석 차트(가우스 성적분포, 유형별 평균, 등급분포, AI 이상탐지) 생성."""
    _configure_font()
    scores = np.array([float(r["total_score"]) for r in records], dtype=float) if records else np.array([0.0])

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=140)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # 1) 성적 분포 히스토그램 + 가우스 곡선
    mean_s = float(np.mean(scores))
    std_s = float(np.std(scores)) or 1.0
    bins = np.linspace(0, 100, 11)
    ax1.hist(scores, bins=bins, color="#1976D2", alpha=0.78, edgecolor="#0D47A1", rwidth=0.88, label="학생 분포")
    xs = np.linspace(max(0.0, mean_s - 3.5 * std_s), 100.0, 200)
    gauss = (1.0 / (std_s * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xs - mean_s) / std_s) ** 2)
    gauss_scaled = gauss * len(scores) * 10.0
    ax1.plot(xs, gauss_scaled, color="#D84315", lw=2.2, label=f"정규분포 (μ={mean_s:.1f}, σ={std_s:.1f})")
    ax1.axvline(mean_s, color="#D84315", ls="--", lw=1.2)
    ax1.set_title("1. 전체 성적 분포 및 정규(가우스) 적합", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("총점 (100점 만점)")
    ax1.set_ylabel("제어기 수")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", ls=":", alpha=0.6)

    # 2) 제어기 유형별 평균 점수
    by_type: dict[str, list[float]] = {}
    for r in records:
        label = r.get("ctrl_type", "기타")
        if "상태" in label:
            short = "상태공간(극점배치)"
        elif "근궤적" in label:
            short = "근궤적 보상기"
        elif "주파수" in label or "보드" in label:
            short = "주파수응답(보드)"
        else:
            short = "기타/오류"
        by_type.setdefault(short, []).append(float(r["total_score"]))
    t_names = list(by_type.keys())
    t_means = [float(np.mean(by_type[k])) for k in t_names]
    t_stds = [float(np.std(by_type[k])) for k in t_names]
    bars = ax2.bar(t_names, t_means, yerr=t_stds, capsize=4, color=["#00897B", "#3949AB", "#8E24AA", "#78909C"][:len(t_names)], alpha=0.88)
    ax2.set_ylim(0, 112)
    ax2.set_title("2. 제어기 유형별 평균 점수 (±1σ)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("평균 점수")
    ax2.grid(axis="y", ls=":", alpha=0.6)
    for b, m in zip(bars, t_means):
        ax2.text(b.get_x() + b.get_width() / 2, min(105, m + 3), f"{m:.1f}", ha="center", fontsize=9, fontweight="bold")

    # 3) 학점 등급 분포
    grade_order = ["A+", "A0", "B+", "B0", "C+", "C0", "F"]
    g_cnt = Counter(r.get("grade", "F") for r in records)
    g_vals = [g_cnt.get(g, 0) for g in grade_order]
    g_colors = ["#1B5E20", "#2E7D32", "#1565C0", "#1E88E5", "#F9A825", "#EF6C00", "#C62828"]
    gb = ax3.bar(grade_order, g_vals, color=g_colors, alpha=0.88)
    ax3.set_title("3. 학점 등급 분포 (A+ ~ F)", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("건수")
    ax3.grid(axis="y", ls=":", alpha=0.6)
    for b, v in zip(gb, g_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.4, str(v), ha="center", fontsize=8.5, fontweight="bold")

    # 4) 판정 및 AI 이상탐지 요약
    st_order = ["PASS", "WARN", "FAIL", "TIMEOUT", "ERROR"]
    st_cnt = Counter(r.get("status", "ERROR") for r in records)
    st_vals = [st_cnt.get(s, 0) for s in st_order]
    st_cols = ["#2E7D32", "#F57C00", "#C62828", "#6D4C41", "#6A1B9A"]
    sb = ax4.bar(st_order, st_vals, color=st_cols, alpha=0.88)
    ax4.set_title(f"4. 판정 분포 (AI 이상/주의 탐지: {ai_summary['n_anomaly']}건)", fontsize=10.5, fontweight="bold")
    ax4.set_ylabel("건수")
    ax4.grid(axis="y", ls=":", alpha=0.6)
    for b, v in zip(sb, st_vals):
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.4, str(v), ha="center", fontsize=8.5, fontweight="bold")

    fig.suptitle(f"Control Simulator AI Edition — 수업 일괄 채점 종합 대시보드 (총 {len(records)}개 제어기)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    if out_png:
        os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
    return _fig_to_b64_png(fig)


def build_student_feedback_html(record: dict, feedback: dict, include_chart: bool = True, llm_text: str = "") -> str:
    """단일 학생 제어기의 1:1 AI 맞춤형 피드백 Standalone HTML 문서 생성."""
    status = record.get("status", "ERROR")
    fg, bg = _BADGE_COLORS.get(status, ("#333333", "#EEEEEE"))
    anom = feedback["anomaly"]
    feat = anom.get("features") or {}
    chart_b64 = _render_student_chart_b64(record) if include_chart else ""
    chart_html = (
        f'<div class="card"><h2>시뮬레이션 응답 그래프 (S1 / S2 / S3)</h2>'
        f'<img src="data:image/png;base64,{chart_b64}" style="width:100%;border-radius:8px;"/></div>'
        if chart_b64 else ""
    )
    diag_li = "".join(f"<li>{escape(d)}</li>" for d in (feedback.get("diagnostics") or ["특이 결함 없음 — 안정적인 제어 성능"]))
    rec_li = "".join(f"<li>{escape(r)}</li>" for r in (feedback.get("recommendations") or []))
    llm_html = (
        f'<div class="card llm"><h2>생성형 AI 1:1 심화 코드 첨삭</h2><pre>{escape(llm_text)}</pre></div>'
        if llm_text else ""
    )
    warn_html = (
        f'<div class="warn-box">⚠️ 검증 경고: {escape(str(record.get("token_warning")))}</div>'
        if record.get("token_warning") else ""
    )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>AI 1:1 피드백 리포트 - {escape(str(record.get('student_id')))} {escape(str(record.get('student_name')))}</title>
<style>
  body {{ font-family: 'Malgun Gothic', sans-serif; background:#f4f7fb; color:#1e293b; margin:0; padding:24px; }}
  .wrap {{ max-width:980px; margin:0 auto; }}
  .hdr {{ background:linear-gradient(135deg,#0d47a1,#1976d2); color:#fff; padding:22px 26px; border-radius:12px; display:flex; justify-content:space-between; align-items:center; }}
  .hdr h1 {{ margin:0 0 6px; font-size:1.35rem; }}
  .hdr p {{ margin:0; opacity:.9; font-size:.9rem; }}
  .badge {{ background:{bg}; color:{fg}; padding:8px 16px; border-radius:999px; font-weight:700; font-size:1rem; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:16px 0; }}
  .kpi {{ background:#fff; border-radius:10px; padding:14px; box-shadow:0 2px 6px rgba(0,0,0,.06); text-align:center; }}
  .kpi .lbl {{ font-size:.82rem; color:#64748b; }}
  .kpi .val {{ font-size:1.45rem; font-weight:700; color:#0f172a; margin-top:4px; }}
  .card {{ background:#fff; border-radius:10px; padding:18px 20px; margin-bottom:14px; box-shadow:0 2px 6px rgba(0,0,0,.06); }}
  .card h2 {{ margin:0 0 10px; font-size:1.05rem; color:#0d47a1; border-bottom:1px solid #e2e8f0; padding-bottom:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:.9rem; }}
  th, td {{ border:1px solid #e2e8f0; padding:8px 10px; text-align:center; }}
  th {{ background:#f1f5f9; }}
  ul {{ margin:6px 0 0 18px; line-height:1.65; }}
  .warn-box {{ background:#fff3e0; border-left:4px solid #e65100; padding:10px 14px; border-radius:6px; margin-bottom:14px; font-weight:600; color:#bf360c; }}
  .llm pre {{ white-space:pre-wrap; font-family:'Malgun Gothic',sans-serif; background:#f8fafc; padding:12px; border-radius:8px; line-height:1.6; }}
  .footer {{ text-align:right; font-size:.8rem; color:#64748b; margin-top:10px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>AI 1:1 제어기 피드백 리포트</h1>
      <p>{escape(str(record.get('student_id')))} {escape(str(record.get('student_name')))} · {escape(str(record.get('ctrl_type')))} · {escape(str(record.get('filename')))}</p>
    </div>
    <div class="badge">{escape(status)} · {record.get('total_score', 0):.1f}점 ({escape(str(record.get('grade')))})</div>
  </div>
  {warn_html}
  <div class="grid">
    <div class="kpi"><div class="lbl">총점 (100점)</div><div class="val">{record.get('total_score', 0):.1f}</div></div>
    <div class="kpi"><div class="lbl">학점 등급</div><div class="val">{escape(str(record.get('grade')))}</div></div>
    <div class="kpi"><div class="lbl">AI 이상탐지</div><div class="val" style="font-size:1rem;">{escape(str(anom.get('anomaly_label')))}</div></div>
    <div class="kpi"><div class="lbl">AI 위험도 (0-100)</div><div class="val">{anom.get('risk_score', 0):.0f}</div></div>
  </div>
  <div class="card">
    <h2>3대 시나리오 정량 채점 결과</h2>
    <table>
      <tr><th>시나리오</th><th>점수</th><th>정착시간 Ts (s)</th><th>최대 각도 |θ|</th><th>위치 정상오차 (m)</th></tr>
      <tr><td>S1: 초기 각도 15° 복원</td><td>{record.get('s1_score')} / 35</td><td>{record.get('s1_ts')}</td><td>{record.get('s1_max_th')}</td><td>{record.get('s1_ss_err')}</td></tr>
      <tr><td>S2: 스텝 위치 0.5 m 추종</td><td>{record.get('s2_score')} / 35</td><td>{record.get('s2_ts')}</td><td>{record.get('s2_max_th')}</td><td>{record.get('s2_ss_err')}</td></tr>
      <tr><td>S3: 2초 충격 외란 12 N 제거</td><td>{record.get('s3_score')} / 30</td><td>{record.get('s3_ts')}</td><td>{record.get('s3_max_th')}</td><td>{record.get('s3_ss_err')}</td></tr>
    </table>
    <p style="font-size:.85rem;color:#475569;margin-top:8px;">채터링 지수: {feat.get('chattering_index', 0):.3f} | 구동기 포화율: {feat.get('saturation_ratio', 0)*100:.1f}% | 평균 제어에너지: {record.get('avg_energy', 0)}</p>
  </div>
  {chart_html}
  <div class="card">
    <h2>AI 종합 해석 및 세부 공학 진단</h2>
    <p><strong>{escape(feedback.get('summary', ''))}</strong></p>
    <ul>{diag_li}</ul>
  </div>
  <div class="card">
    <h2>AI 맞춤형 개선 제안 (튜닝 처방)</h2>
    <ul>{rec_li}</ul>
  </div>
  {llm_html}
  <div class="footer">Control Simulator AI Edition · 생성 시각: {datetime.now():%Y-%m-%d %H:%M:%S}</div>
</div>
</body>
</html>"""


def _ctrl_sort_key(rec: dict) -> tuple[int, str]:
    ct = str(rec.get("ctrl_type", ""))
    fn = str(rec.get("filename", "")).lower()
    if "상태" in ct or "state_space" in fn:
        return (0, fn)
    if "근궤적" in ct or "root_locus" in fn:
        return (1, fn)
    if "주파수" in ct or "보드" in ct or "freq_domain" in fn:
        return (2, fn)
    return (3, fn)


def build_combined_student_feedback_html(
    student_id: str,
    student_name: str,
    student_records: list[dict],
    feedbacks_by_file: dict[str, dict],
    include_chart: bool = True,
) -> str:
    """학생 1명의 3종 제어기(상태공간·근궤적·주파수응답)를 통합한 1:1 AI 피드백 HTML 생성."""
    ordered = sorted(student_records, key=_ctrl_sort_key)
    scores = [float(r.get("total_score", 0.0)) for r in ordered]
    avg_score = float(np.mean(scores)) if scores else 0.0
    n_pass = sum(1 for r in ordered if r.get("status") == "PASS")
    max_risk = max((feedbacks_by_file[r["filename"]]["anomaly"]["risk_score"] for r in ordered), default=0.0)

    summary_rows = []
    sections_html = []
    for rec in ordered:
        fb = feedbacks_by_file[rec["filename"]]
        anom = fb["anomaly"]
        feat = anom.get("features") or {}
        st = rec.get("status", "ERROR")
        fg, bg = _BADGE_COLORS.get(st, ("#333333", "#EEEEEE"))

        summary_rows.append(
            f"<tr>"
            f"<td><strong>{escape(str(rec.get('ctrl_type')))}</strong><br><span style='font-size:.78rem;color:#64748b;'>{escape(str(rec.get('filename')))}</span></td>"
            f'<td><span class="pill" style="background:{bg};color:{fg};">{escape(st)}</span></td>'
            f"<td>{rec.get('s1_score')} / 35</td>"
            f"<td>{rec.get('s2_score')} / 35</td>"
            f"<td>{rec.get('s3_score')} / 30</td>"
            f"<td><strong>{rec.get('total_score', 0):.1f}</strong> ({escape(str(rec.get('grade')))})</td>"
            f"<td>{escape(str(anom.get('anomaly_label')))} ({anom.get('risk_score', 0):.0f})</td>"
            f"</tr>"
        )

        chart_b64 = _render_student_chart_b64(rec) if include_chart else ""
        chart_block = (
            f'<div style="margin-top:12px;"><img src="data:image/png;base64,{chart_b64}" style="width:100%;border-radius:8px;border:1px solid #e2e8f0;"/></div>'
            if chart_b64 else ""
        )
        warn_block = (
            f'<div class="warn-box">⚠️ 검증 경고: {escape(str(rec.get("token_warning")))}</div>'
            if rec.get("token_warning") else ""
        )
        diag_li = "".join(f"<li>{escape(d)}</li>" for d in (fb.get("diagnostics") or ["특이 결함 없음 — 안정적인 제어 성능"]))
        rec_li = "".join(f"<li>{escape(r)}</li>" for r in (fb.get("recommendations") or []))

        sections_html.append(f"""
  <div class="card">
    <div class="sec-hdr">
      <h2>{escape(str(rec.get('ctrl_type')))} <span style="font-size:.85rem;font-weight:400;color:#64748b;">({escape(str(rec.get('filename')))})</span></h2>
      <span class="pill" style="background:{bg};color:{fg};">{escape(st)} · {rec.get('total_score', 0):.1f}점 ({escape(str(rec.get('grade')))})</span>
    </div>
    {warn_block}
    <table>
      <tr><th>시나리오</th><th>점수</th><th>정착시간 Ts (s)</th><th>최대 각도 |θ|</th><th>위치 정상오차 (m)</th></tr>
      <tr><td>S1: 초기 각도 15° 복원</td><td>{rec.get('s1_score')} / 35</td><td>{rec.get('s1_ts')}</td><td>{rec.get('s1_max_th')}</td><td>{rec.get('s1_ss_err')}</td></tr>
      <tr><td>S2: 스텝 위치 0.5 m 추종</td><td>{rec.get('s2_score')} / 35</td><td>{rec.get('s2_ts')}</td><td>{rec.get('s2_max_th')}</td><td>{rec.get('s2_ss_err')}</td></tr>
      <tr><td>S3: 2초 충격 외란 12 N 제거</td><td>{rec.get('s3_score')} / 30</td><td>{rec.get('s3_ts')}</td><td>{rec.get('s3_max_th')}</td><td>{rec.get('s3_ss_err')}</td></tr>
    </table>
    <p style="font-size:.83rem;color:#475569;margin:8px 0 0;">AI 이상탐지: <strong>{escape(str(anom.get('anomaly_label')))}</strong> (위험도 {anom.get('risk_score', 0):.0f}/100) | 채터링 지수: {feat.get('chattering_index', 0):.3f} | 구동기 포화율: {feat.get('saturation_ratio', 0)*100:.1f}% | 평균 제어에너지: {rec.get('avg_energy', 0)}</p>
    {chart_block}
    <div class="fb-box">
      <p style="margin:0 0 6px;"><strong>[AI 종합 해석]</strong> {escape(fb.get('summary', ''))}</p>
      <p style="margin:6px 0 2px;font-weight:700;color:#0f172a;">[세부 공학 진단]</p>
      <ul>{diag_li}</ul>
      <p style="margin:8px 0 2px;font-weight:700;color:#0d47a1;">[AI 맞춤형 개선 제안]</p>
      <ul>{rec_li}</ul>
    </div>
  </div>""")

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>AI 1:1 종합 피드백 리포트 - {escape(str(student_id))} {escape(str(student_name))}</title>
<style>
  body {{ font-family: 'Malgun Gothic', sans-serif; background:#f4f7fb; color:#1e293b; margin:0; padding:24px; }}
  .wrap {{ max-width:1020px; margin:0 auto; }}
  .hdr {{ background:linear-gradient(135deg,#0d47a1,#1976d2); color:#fff; padding:22px 26px; border-radius:12px; display:flex; justify-content:space-between; align-items:center; }}
  .hdr h1 {{ margin:0 0 6px; font-size:1.38rem; }}
  .hdr p {{ margin:0; opacity:.92; font-size:.92rem; }}
  .badge {{ background:#ffffff; color:#0d47a1; padding:8px 16px; border-radius:999px; font-weight:700; font-size:1rem; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:16px 0; }}
  .kpi {{ background:#fff; border-radius:10px; padding:14px; box-shadow:0 2px 6px rgba(0,0,0,.06); text-align:center; }}
  .kpi .lbl {{ font-size:.82rem; color:#64748b; }}
  .kpi .val {{ font-size:1.4rem; font-weight:700; color:#0f172a; margin-top:4px; }}
  .card {{ background:#fff; border-radius:10px; padding:18px 20px; margin-bottom:16px; box-shadow:0 2px 6px rgba(0,0,0,.06); }}
  .card h2 {{ margin:0; font-size:1.06rem; color:#0d47a1; }}
  .sec-hdr {{ display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #e2e8f0; padding-bottom:8px; margin-bottom:12px; }}
  .pill {{ padding:3px 10px; border-radius:999px; font-weight:700; font-size:.84rem; }}
  table {{ width:100%; border-collapse:collapse; font-size:.88rem; }}
  th, td {{ border:1px solid #e2e8f0; padding:7px 9px; text-align:center; }}
  th {{ background:#f1f5f9; }}
  ul {{ margin:4px 0 0 18px; line-height:1.6; font-size:.89rem; }}
  .fb-box {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px 14px; margin-top:12px; }}
  .warn-box {{ background:#fff3e0; border-left:4px solid #e65100; padding:9px 12px; border-radius:6px; margin-bottom:10px; font-weight:600; color:#bf360c; font-size:.88rem; }}
  .footer {{ text-align:right; font-size:.8rem; color:#64748b; margin-top:10px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>AI 1:1 제어기 종합 피드백 리포트 (3종 통합)</h1>
      <p>학번: {escape(str(student_id))} · 성명: {escape(str(student_name))} · 제출 제어기 {len(ordered)}종 통합 분석</p>
    </div>
    <div class="badge">평균 {avg_score:.1f}점 · PASS {n_pass}/{len(ordered)}</div>
  </div>
  <div class="grid">
    <div class="kpi"><div class="lbl">제출 제어기 수</div><div class="val">{len(ordered)}종</div></div>
    <div class="kpi"><div class="lbl">3종 평균 점수</div><div class="val">{avg_score:.1f}점</div></div>
    <div class="kpi"><div class="lbl">PASS 달성</div><div class="val">{n_pass} / {len(ordered)}</div></div>
    <div class="kpi"><div class="lbl">최대 AI 위험도</div><div class="val">{max_risk:.0f} / 100</div></div>
  </div>
  <div class="card">
    <div class="sec-hdr"><h2>제어기 유형별 종합 비교</h2></div>
    <table>
      <tr><th>제어기 유형 (파일명)</th><th>판정</th><th>S1(35)</th><th>S2(35)</th><th>S3(30)</th><th>총점 (등급)</th><th>AI 이상탐지</th></tr>
      {"".join(summary_rows)}
    </table>
  </div>
  {"".join(sections_html)}
  <div class="footer">Control Simulator AI Edition · 생성 시각: {datetime.now():%Y-%m-%d %H:%M:%S}</div>
</div>
</body>
</html>"""


def export_class_and_student_reports(
    records: list[dict],
    out_dir: str,
    plagiarism_pairs: list[dict] | None = None,
    include_student_charts: bool = True,
) -> dict:
    """교수용 수업 종합 대시보드(HTML + PNG)와 학생별 통합 1:1 AI 피드백 HTML(1인 1파일)을 일괄 생성."""
    os.makedirs(out_dir, exist_ok=True)
    students_dir = os.path.join(out_dir, "student_reports")
    os.makedirs(students_dir, exist_ok=True)
    # 이전 개별 파일 리포트가 남아 있으면 정리
    for old_f in os.listdir(students_dir):
        if old_f.endswith(".html"):
            try:
                os.remove(os.path.join(students_dir, old_f))
            except OSError:
                pass

    detector = AnomalyDetector().fit_from_records(records)
    ai_summary = generate_batch_ai_summary(records, detector=detector)

    # 학생별(학번 + 성명 기준)로 레코드 그룹화 -> 1명당 3종 통합 HTML 1개 생성
    feedbacks_by_file: dict[str, dict] = {}
    grouped: dict[tuple[str, str], list[dict]] = {}
    for rec in records:
        anom = detector.detect(rec)
        feedbacks_by_file[rec["filename"]] = generate_ai_feedback(rec, anomaly_info=anom)
        key = (str(rec.get("student_id") or "미기재").strip(), str(rec.get("student_name") or rec["filename"]).strip())
        grouped.setdefault(key, []).append(rec)

    student_links: dict[str, str] = {}
    for (sid, sname), s_recs in grouped.items():
        safe_id = "".join(ch for ch in sid if ch.isalnum() or ch in ("_", "-")) or "student"
        safe_nm = "".join(ch for ch in sname if ch.isalnum() or ch in ("_", "-")) or "unknown"
        html_name = f"{safe_id}_{safe_nm}_종합AI피드백.html"
        html_path = os.path.join(students_dir, html_name)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(
                build_combined_student_feedback_html(
                    sid, sname, s_recs, feedbacks_by_file, include_chart=include_student_charts
                )
            )
        rel_link = f"student_reports/{html_name}"
        for rec in s_recs:
            student_links[rec["filename"]] = rel_link

    student_count = len(grouped)

    # 2) 교수용 수업 종합 대시보드 차트 PNG + HTML 생성
    chart_png = os.path.join(out_dir, "class_dashboard_chart.png")
    chart_b64 = _render_class_dashboard_chart(records, ai_summary, out_png=chart_png)

    scores = np.array([float(r["total_score"]) for r in records], dtype=float) if records else np.array([0.0])
    flagged_pairs = [p for p in (plagiarism_pairs or []) if p.get("severity", 0) >= 2]

    copy_rows_html = ""
    if flagged_pairs:
        for p in flagged_pairs:
            copy_rows_html += (
                f"<tr><td><strong>{escape(p['verdict'])}</strong></td>"
                f"<td>{escape(p['category_label'])}</td>"
                f"<td>{escape(p['file_a'])}</td>"
                f"<td>{escape(p['file_b'])}</td>"
                f"<td>{p['edit_sim']:.1f}% ({escape(p['param_str'])})</td>"
                f"<td>{escape(p['remarks'])}</td></tr>"
            )
    else:
        copy_rows_html = '<tr><td colspan="6">복사 의심/확정 쌍 없음</td></tr>'

    table_rows = []
    for rec, item in zip(records, ai_summary["per_file"]):
        st = rec["status"]
        fg, bg = _BADGE_COLORS.get(st, ("#333", "#eee"))
        link = student_links.get(rec["filename"], "")
        table_rows.append(
            f"<tr>"
            f"<td>{rec['no']}</td>"
            f'<td><span style="background:{bg};color:{fg};padding:2px 8px;border-radius:99px;font-weight:700;">{escape(st)}</span></td>'
            f"<td>{escape(str(rec['student_id']))}</td>"
            f"<td>{escape(str(rec['student_name']))}</td>"
            f"<td>{escape(str(rec['ctrl_type']))}</td>"
            f"<td><strong>{rec['total_score']:.1f}</strong> ({escape(str(rec['grade']))})</td>"
            f"<td>{escape(str(item['anomaly_label']))} ({item['risk_score']:.0f})</td>"
            f'<td><a href="{escape(link)}" target="_blank">1:1 리포트 열기</a></td>'
            f"</tr>"
        )

    dashboard_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>Control Simulator AI Edition — 수업 종합 분석 대시보드</title>
<style>
  body {{ font-family:'Malgun Gothic',sans-serif; background:#f4f7fb; color:#1e293b; margin:0; padding:24px; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  .hdr {{ background:linear-gradient(135deg,#0d47a1,#1565c0); color:#fff; padding:24px 28px; border-radius:14px; }}
  .hdr h1 {{ margin:0 0 6px; font-size:1.5rem; }}
  .hdr p {{ margin:0; opacity:.92; }}
  .kpis {{ display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin:16px 0; }}
  .kpi {{ background:#fff; border-radius:10px; padding:14px; text-align:center; box-shadow:0 2px 6px rgba(0,0,0,.06); }}
  .kpi .lbl {{ font-size:.82rem; color:#64748b; }}
  .kpi .val {{ font-size:1.45rem; font-weight:700; color:#0f172a; margin-top:4px; }}
  .card {{ background:#fff; border-radius:12px; padding:18px 20px; margin-bottom:16px; box-shadow:0 2px 6px rgba(0,0,0,.06); }}
  .card h2 {{ margin:0 0 12px; font-size:1.08rem; color:#0d47a1; border-bottom:1px solid #e2e8f0; padding-bottom:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:.86rem; }}
  th, td {{ border:1px solid #e2e8f0; padding:7px 9px; text-align:center; }}
  th {{ background:#f1f5f9; }}
  a {{ color:#1565c0; font-weight:600; text-decoration:none; }}
  a:hover {{ text-decoration:underline; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <h1>Control Simulator AI Edition — 수업 종합 분석 대시보드</h1>
    <p>생성 시각: {datetime.now():%Y-%m-%d %H:%M:%S} · 전체 {len(records)}개 제어기 자동 채점 · AI 이상탐지 · 1:1 피드백 생성 완료</p>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">전체 제어기</div><div class="val">{len(records)}개</div></div>
    <div class="kpi"><div class="lbl">평균 점수 (±σ)</div><div class="val">{float(np.mean(scores)):.1f} (±{float(np.std(scores)):.1f})</div></div>
    <div class="kpi"><div class="lbl">PASS 비율</div><div class="val">{ai_summary['n_pass']/max(1,len(records))*100:.1f}%</div></div>
    <div class="kpi"><div class="lbl">AI 이상/주의 탐지</div><div class="val">{ai_summary['n_anomaly']}건</div></div>
    <div class="kpi"><div class="lbl">복사 확정/의심</div><div class="val">{len(flagged_pairs)}쌍</div></div>
  </div>
  <div class="card">
    <h2>수업 성적 및 AI 분석 시각화 대시보드</h2>
    <img src="data:image/png;base64,{chart_b64}" style="width:100%;border-radius:8px;"/>
  </div>
  <div class="card">
    <h2>복사·유사도 검사 적발 요약 (복사 의심 이상)</h2>
    <table>
      <tr><th>판정</th><th>유형</th><th>파일 A</th><th>파일 B</th><th>유사도 (파라미터)</th><th>적발 비고</th></tr>
      {copy_rows_html}
    </table>
  </div>
  <div class="card">
    <h2>전체 학생 성적표 및 1:1 AI 피드백 리포트 바로가기</h2>
    <table>
      <tr><th>No</th><th>판정</th><th>학번</th><th>성명</th><th>제어기 유형</th><th>총점 (등급)</th><th>AI 이상탐지 (위험도)</th><th>1:1 피드백</th></tr>
      {"".join(table_rows)}
    </table>
  </div>
</div>
</body>
</html>"""

    dashboard_path = os.path.join(out_dir, "class_dashboard.html")
    with open(dashboard_path, "w", encoding="utf-8") as f:
        f.write(dashboard_html)

    return {
        "dashboard_html": dashboard_path,
        "dashboard_png": chart_png,
        "student_reports_dir": students_dir,
        "student_report_count": student_count,
    }
