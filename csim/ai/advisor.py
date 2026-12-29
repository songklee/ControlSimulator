"""자연어 기반 시뮬레이션 결과 해석 및 AI 자동 피드백·개선 제안 엔진.

외부 인터넷이나 유료 API 키 없이 완전 오프라인·결정론적으로 동작하며,
시뮬레이션 지표(S1/S2/S3) + 이상탐지(AnomalyDetector) + 위상여유(PM)를 종합해
학생과 심사위원이 즉시 이해할 수 있는 한국어 공학 진단 리포트와 개선 처방을 생성합니다.
"""
import numpy as np

from .anomaly import AnomalyDetector


def generate_ai_feedback(record: dict, anomaly_info: dict | None = None) -> dict:
    """단일 제어기 시뮬레이션 레코드에 대한 자연어 해석과 구체적 개선 제안을 생성."""
    if anomaly_info is None:
        anomaly_info = AnomalyDetector().detect(record)

    status = record.get("status", "ERROR")
    score = float(record.get("total_score", 0.0))
    ctrl_type = record.get("ctrl_type", "사용자 정의 제어기")
    sid = record.get("student_id", "")
    sname = record.get("student_name", "")
    metrics = record.get("metrics") or {}
    feat = anomaly_info.get("features") or {}

    summary_parts = []
    diagnostics = []
    recommendations = []

    if status == "TIMEOUT":
        summary_parts.append(
            f"[{sid} {sname}] 제어기는 제한시간을 초과하여 시뮬레이션이 중단되었습니다."
        )
        diagnostics.append("원인: 제어기 내부에 무한루프가 있거나 매 스텝(dt=0.01s)마다 무거운 연산(행렬 분해·그래프 생성 등)을 반복하고 있습니다.")
        recommendations.append("해결: 극점배치(Ackermann)·리카티(LQR) 게인 계산은 __init__()에서 1회만 수행하고, compute_control()은 벡터 내적(-K·e)만 남기십시오.")
        return _pack(summary_parts, diagnostics, recommendations, anomaly_info)

    if status == "ERROR":
        summary_parts.append(
            f"[{sid} {sname}] 제어기 로드 또는 실행 중 오류가 발생했습니다 ({record.get('remarks', '')})."
        )
        if "보안 차단" in str(record.get("remarks", "")):
            diagnostics.append("원인: 보안 샌드박스 정책에 위배되는 시스템 호출/파일 쓰기/네트워크 코드가 포함되어 있습니다.")
            recommendations.append("해결: os/subprocess/socket/파일쓰기 코드를 제거하고 순수 수치 제어 연산(numpy)만 사용하십시오.")
        else:
            diagnostics.append("원인: 템플릿 미입력(None/0행렬), 문법 오류, 또는 런타임 수치 예외(0으로 나누기 등)가 발생했습니다.")
            recommendations.append("해결: 하단 상세 Traceback의 줄 번호를 확인해 설계 파라미터 입력 여부와 배열 차원(4x4, 4x1)을 점검하십시오.")
        return _pack(summary_parts, diagnostics, recommendations, anomaly_info)

    # 정상 시뮬레이션 완료 케이스 (PASS / WARN / FAIL)
    if status == "PASS" and not anomaly_info["is_anomaly"]:
        summary_parts.append(
            f"[{sid} {sname}] {ctrl_type}는 총점 {score:.1f}점(PASS)으로 3대 시나리오 모두 안정적으로 수렴했습니다."
        )
    elif status == "PASS" and anomaly_info["is_anomaly"]:
        summary_parts.append(
            f"[{sid} {sname}] 총점 {score:.1f}점(PASS)을 달성했으나, AI 이상탐지 결과 '{anomaly_info['anomaly_label']}'(위험도 {anomaly_info['risk_score']:.0f}/100)가 감지되어 실물 적용 전 보완이 권장됩니다."
        )
    elif status == "WARN":
        summary_parts.append(
            f"[{sid} {sname}] 총점 {score:.1f}점(WARN)으로 기본 안정화는 가능하나 일부 기준 미달 또는 부호 보정이 발생했습니다."
        )
    else:
        summary_parts.append(
            f"[{sid} {sname}] 총점 {score:.1f}점(FAIL)으로 제어 성능이 기준에 미달하거나 전도/트랙이탈이 발생했습니다."
        )

    # 시나리오별 정밀 분석
    for key, label in (("S1", "초기각도 복원(15°)"), ("S2", "스텝 위치 추종(0.5m)"), ("S3", "충격 외란 제거(12N)")):
        m = metrics.get(key)
        if not m:
            continue
        if m.get("failed_reason"):
            diagnostics.append(f"- {key}({label}) 실패: {m['failed_reason']} (최대각도 {m['max_theta_deg']:.1f}°)")
            if "진자전도" in str(m["failed_reason"]):
                recommendations.append(f"[{key} 전도 방지] 진자 각도 피드백 이득(|K3|, |K4| 또는 Kp_theta/Kd_theta)을 20~40% 상향하고, 감쇠항(theta_dot) 비중을 높이십시오.")
            elif "트랙이탈" in str(m["failed_reason"]):
                recommendations.append(f"[{key} 이탈 방지] 카트 위치 복원 이득(|K1|, |K2| 또는 Kp_x/Kd_x)을 보강하여 카트가 ±1.2m 밖으로 밀리지 않도록 하십시오.")
        else:
            ts = m.get("Ts", float("inf"))
            ss_x = m.get("ss_err_x", 0.0)
            if not np.isfinite(ts) or ts > 5.0:
                ts_str = "미정착(Inf)" if not np.isfinite(ts) else f"{ts:.2f}s"
                diagnostics.append(f"- {key}({label}) 수렴 지연: 정착시간 {ts_str}, 정상상태 위치오차 {ss_x:.4f}m")
                recommendations.append(f"[{key} 정착 가속] 폐루프 지배 극점의 실수부를 좌측(예: -2.5 이하)으로 이동하거나 위치 비례/미분 이득(|K1|, |K2|)을 15~30% 높이십시오.")

    # 부호 보정 진단
    if record.get("invert_sign"):
        diagnostics.append("- 좌표계 부호 불일치: 진자 각도(θ)를 반시계(+) 기준으로 설계하여 시뮬레이터가 자동 부호 보정을 적용했습니다.")
        recommendations.append("[좌표계 통일] 시계방향(+) 기준에 맞게 θ와 θ_dot 피드백 항의 부호를 반전하십시오.")

    # 물리 이상 패턴 진단
    if feat.get("chattering_index", 0.0) >= 0.16:
        diagnostics.append(f"- 고주파 채터링 감지(지수 {feat['chattering_index']:.3f}): 제어 입력이 급격히 진동해 구동기 피로 위험이 큽니다.")
        recommendations.append("[채터링 억제] 미분 이득(Kd/K4)을 15~25% 낮추거나 보상기 극점(p)을 적절히 배치해 고주파 이득을 줄이십시오.")

    if feat.get("saturation_ratio", 0.0) >= 0.15:
        diagnostics.append(f"- 구동기 포화 과다({feat['saturation_ratio']*100:.1f}% 구간 ±20N 포화): 비선형 포화로 인한 위상 지연 위험이 있습니다.")
        recommendations.append("[포화 완화] 과도한 극점 좌측 배치(예: Re(s) < -10)를 피하고 LQR의 R 가중치를 높이거나 AI Bayesian Optimization으로 재튜닝하십시오.")

    if feat.get("drift_index", 0.0) >= 0.08:
        diagnostics.append(f"- 카트 위치 드리프트(최종 오차 {feat['drift_index']:.3f}m): 외부 위치 루프 복원력이 부족합니다.")
        recommendations.append("[드리프트 제거] 외부 위치 루프(x - x_ref) 피드백 이득을 추가/강화하십시오.")

    if not recommendations:
        recommendations.append("현재 제어기는 3대 시나리오와 이상탐지 기준을 모두 충족합니다. 추가 강건성(대각도 ±25°, ±15% 파라미터 섭동) 향상을 원하면 AI Residual RL 제어기와 비교해 보십시오.")

    return _pack(summary_parts, diagnostics, recommendations, anomaly_info)


def _pack(summary_parts, diagnostics, recommendations, anomaly_info) -> dict:
    lines = ["[AI 종합 해석]", " ".join(summary_parts), ""]
    if diagnostics:
        lines.append("[세부 공학 진단]")
        lines.extend(diagnostics)
        lines.append("")
    lines.append("[AI 개선 제안]")
    for idx, rec in enumerate(recommendations, 1):
        lines.append(f"{idx}. {rec}")
    return {
        "summary": " ".join(summary_parts),
        "diagnostics": diagnostics,
        "recommendations": recommendations,
        "anomaly": anomaly_info,
        "text": "\n".join(lines),
    }


def generate_batch_ai_summary(records: list[dict], detector: AnomalyDetector | None = None) -> dict:
    """폴더 전체 일괄 시뮬레이션 결과에 대한 AI 통계·이상탐지·자연어 종합 리포트 생성."""
    if detector is None:
        detector = AnomalyDetector().fit_from_records(records)

    per_file = []
    type_counts: dict[str, int] = {}
    high_risk = []

    for rec in records:
        anom = detector.detect(rec)
        fb = generate_ai_feedback(rec, anomaly_info=anom)
        t_key = anom["anomaly_type"]
        type_counts[t_key] = type_counts.get(t_key, 0) + 1
        if anom["is_anomaly"]:
            high_risk.append((rec["filename"], anom["anomaly_label"], anom["risk_score"], rec["total_score"]))
        per_file.append({
            "filename": rec["filename"],
            "status": rec["status"],
            "total_score": rec["total_score"],
            "anomaly_type": t_key,
            "anomaly_label": anom["anomaly_label"],
            "risk_score": anom["risk_score"],
            "summary": fb["summary"],
            "feedback_text": fb["text"],
            "features": anom["features"],
        })

    n_total = len(records)
    n_pass = sum(1 for r in records if r["status"] == "PASS")
    n_anom = len(high_risk)
    avg_score = sum(r["total_score"] for r in records) / max(1, n_total)
    high_risk.sort(key=lambda x: -x[2])

    lines = [
        "=" * 74,
        " Control Simulator AI 일괄 분석 종합 리포트",
        "=" * 74,
        f" - 분석 대상: 총 {n_total}개 제어기 | PASS {n_pass}개 ({n_pass/max(1,n_total)*100:.1f}%) | 평균 {avg_score:.1f}점",
        f" - AI 이상탐지: 이상/주의 패턴 {n_anom}개 감지",
        " - 이상 유형 분포: " + ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items())),
    ]
    if high_risk:
        lines.append(" - 주요 주의 대상 (위험도 상위):")
        for fn, lbl, risk, sc in high_risk[:8]:
            lines.append(f"   * {fn}: {lbl} (위험도 {risk:.0f}/100, 점수 {sc:.1f})")
    lines.append("=" * 74)

    return {
        "n_total": n_total,
        "n_pass": n_pass,
        "n_anomaly": n_anom,
        "avg_score": round(avg_score, 2),
        "type_counts": type_counts,
        "per_file": per_file,
        "summary_text": "\n".join(lines),
    }
