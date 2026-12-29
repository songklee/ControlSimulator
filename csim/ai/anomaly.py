"""Physics-Informed IsolationForest 기반 이상 동작 및 불안정 제어기 자동 탐지 모듈.

단순 규칙(65° 전도, 1.2m 트랙 이탈)이 놓치는 잠재적 위험 동작을 정량 탐지합니다:
- CHATTERING        : 제어 입력의 고주파 진동·급격한 부호 반전
- SATURATION_OVERUSE: ±20 N 구동기 포화 지속 (하드웨어 손상·안정 여유 부족)
- LIMIT_CYCLE       : 수렴하지 않고 지속되는 후반부 진동
- DRIFT             : 카트 위치의 단조 발산/드리프트
- EARLY_INSTABILITY : 초기 과도 구간 발산/전도
- NORMAL            : 정상 안정 동작
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


ANOMALY_LABELS = {
    "NORMAL": "정상 안정 동작",
    "CHATTERING": "고주파 채터링(Chattering)",
    "SATURATION_OVERUSE": "구동기 포화 과다",
    "LIMIT_CYCLE": "한계주기진동(Limit Cycle)",
    "DRIFT": "카트 위치 드리프트",
    "EARLY_INSTABILITY": "조기 불안정/발산",
}


def extract_trajectory_physics_features(trajectories: dict, metrics: dict | None = None, u_max: float = 20.0) -> dict:
    """S1/S2/S3 궤적에서 물리 기반 이상 탐지 특징 벡터를 추출."""
    if not trajectories:
        return {
            "chattering_index": 0.0,
            "saturation_ratio": 0.0,
            "tail_osc_theta": 99.0,
            "tail_osc_x": 9.9,
            "energy_tail_ratio": 1.0,
            "drift_index": 9.9,
            "max_overshoot_theta": 99.0,
            "max_overshoot_x": 9.9,
            "failed_count": 3.0,
            "survival_ratio": 0.0,
        }

    chatter_list = []
    sat_list = []
    tail_th_list = []
    tail_x_list = []
    e_ratio_list = []
    drift_list = []
    os_th_list = []
    os_x_list = []
    surv_list = []
    failed_count = 0

    for key in ("S1", "S2", "S3"):
        tr = trajectories.get(key)
        if not tr or len(tr.get("t", [])) < 5:
            failed_count += 1
            surv_list.append(0.0)
            continue

        t = np.asarray(tr["t"], dtype=float)
        x = np.asarray(tr["x"], dtype=float)
        xref = np.asarray(tr["xref"], dtype=float)
        th = np.asarray(tr["theta_deg"], dtype=float)
        u = np.asarray(tr["u"], dtype=float)

        if metrics and key in metrics and metrics[key].get("failed_reason"):
            failed_count += 1
        surv_list.append(min(1.0, float(t[-1]) / 7.9))

        # 1. 채터링 지수: 제어입력 1차 차분의 평균 크기 / u_max + 부호반전 비율
        du = np.diff(u)
        du_norm = float(np.mean(np.abs(du)) / max(u_max, 1e-6))
        sign_flips = float(np.mean((u[:-1] * u[1:] < 0) & (np.abs(du) > 2.0)))
        chatter_list.append(du_norm + 0.8 * sign_flips)

        # 2. 구동기 포화 비율
        sat_list.append(float(np.mean(np.abs(u) >= 0.98 * u_max)))

        # 3. 후반부(마지막 40%) 잔류 진동 RMS
        n_tail = max(5, int(len(t) * 0.4))
        tail_th_list.append(float(np.sqrt(np.mean(th[-n_tail:] ** 2))))
        e_x = x - xref
        tail_x_list.append(float(np.sqrt(np.mean(e_x[-n_tail:] ** 2))))

        # 4. 후반부/전체 에너지 비율 (정상 감쇠 시 매우 작음)
        e_all = float(np.sum(u**2)) + 1e-6
        e_tail = float(np.sum(u[-n_tail:] ** 2))
        e_ratio_list.append(e_tail / e_all)

        # 5. 드리프트 지수: 마지막 위치 오차의 절대값
        drift_list.append(float(abs(e_x[-1])))

        # 6. 최대 각도 및 위치 오버슈트
        os_th_list.append(float(np.max(np.abs(th))))
        if key == "S2":
            # 스텝 추종(0 -> 0.5m) 오버슈트 (m)
            os_x_list.append(float(max(0.0, np.max(x) - 0.5)))
        else:
            os_x_list.append(float(np.max(np.abs(x))))

    return {
        "chattering_index": round(float(np.mean(chatter_list)) if chatter_list else 0.0, 4),
        "saturation_ratio": round(float(np.mean(sat_list)) if sat_list else 0.0, 4),
        "tail_osc_theta": round(float(np.mean(tail_th_list)) if tail_th_list else 99.0, 4),
        "tail_osc_x": round(float(np.mean(tail_x_list)) if tail_x_list else 9.9, 4),
        "energy_tail_ratio": round(float(np.mean(e_ratio_list)) if e_ratio_list else 1.0, 4),
        "drift_index": round(float(np.mean(drift_list)) if drift_list else 9.9, 4),
        "max_overshoot_theta": round(float(np.max(os_th_list)) if os_th_list else 99.0, 2),
        "max_overshoot_x": round(float(np.max(os_x_list)) if os_x_list else 9.9, 4),
        "failed_count": float(failed_count),
        "survival_ratio": round(float(np.mean(surv_list)) if surv_list else 0.0, 4),
    }


FEATURE_ORDER = (
    "chattering_index",
    "saturation_ratio",
    "tail_osc_theta",
    "tail_osc_x",
    "energy_tail_ratio",
    "drift_index",
    "max_overshoot_theta",
    "max_overshoot_x",
    "failed_count",
    "survival_ratio",
)


class AnomalyDetector:
    """IsolationForest + 물리 도메인 규칙 하이브리드 이상 제어기 탐지기."""

    def __init__(self, contamination: float = 0.12, seed: int = 42):
        self.contamination = float(contamination)
        self.seed = int(seed)
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=120,
            contamination=self.contamination,
            random_state=self.seed,
        )
        self.is_fitted = False

    @staticmethod
    def _to_vector(feat: dict) -> np.ndarray:
        return np.array([float(feat[k]) for k in FEATURE_ORDER], dtype=float)

    def fit_from_records(self, records: list[dict]) -> "AnomalyDetector":
        """배치 시뮬레이션 레코드 목록에서 정상 분포를 학습."""
        normal_vecs = []
        all_vecs = []
        for r in records:
            if not r.get("trajectories"):
                continue
            feat = extract_trajectory_physics_features(r["trajectories"], r.get("metrics"))
            vec = self._to_vector(feat)
            all_vecs.append(vec)
            if r.get("status") == "PASS" and r.get("total_score", 0.0) >= 85.0:
                normal_vecs.append(vec)

        train_vecs = normal_vecs if len(normal_vecs) >= 6 else all_vecs
        if len(train_vecs) >= 4:
            X = np.vstack(train_vecs)
            X_scaled = self.scaler.fit_transform(X)
            self.model.fit(X_scaled)
            self.is_fitted = True
        return self

    def detect(self, record: dict) -> dict:
        """단일 시뮬레이션 레코드의 이상 동작 유형, 위험도(0~100), 물리 지표 반환."""
        trajs = record.get("trajectories") or {}
        metrics = record.get("metrics") or {}
        feat = extract_trajectory_physics_features(trajs, metrics)

        if not trajs:
            return {
                "is_anomaly": True,
                "anomaly_type": "EARLY_INSTABILITY",
                "anomaly_label": ANOMALY_LABELS["EARLY_INSTABILITY"],
                "risk_score": 100.0,
                "ml_anomaly_score": 1.0,
                "flags": ["시뮬레이션 궤적 없음(로드/런타임/타임아웃 오류)"],
                "features": feat,
            }

        flags = []
        primary_type = "NORMAL"

        if feat["failed_count"] >= 1 or feat["survival_ratio"] < 0.95:
            flags.append(f"시나리오 중도 실패({int(feat['failed_count'])}/3건, 생존율 {feat['survival_ratio']*100:.0f}%)")
            primary_type = "EARLY_INSTABILITY"
        if feat["chattering_index"] >= 0.16:
            flags.append(f"고주파 채터링 감지(지수 {feat['chattering_index']:.3f})")
            if primary_type == "NORMAL":
                primary_type = "CHATTERING"
        if feat["saturation_ratio"] >= 0.15:
            flags.append(f"구동기 포화 과다({feat['saturation_ratio']*100:.1f}% 구간 ±20N 도달)")
            if primary_type == "NORMAL":
                primary_type = "SATURATION_OVERUSE"
        if feat["tail_osc_theta"] >= 1.5 or (feat["energy_tail_ratio"] >= 0.25 and feat["tail_osc_x"] >= 0.04):
            flags.append(f"후반부 지속 진동(각도 RMS {feat['tail_osc_theta']:.2f}°, 에너지 잔류 {feat['energy_tail_ratio']*100:.1f}%)")
            if primary_type == "NORMAL":
                primary_type = "LIMIT_CYCLE"
        if feat["drift_index"] >= 0.08:
            flags.append(f"카트 위치 드리프트(최종 오차 {feat['drift_index']:.3f}m)")
            if primary_type == "NORMAL":
                primary_type = "DRIFT"

        ml_score = 0.0
        ml_flagged = False
        if self.is_fitted:
            vec = self._to_vector(feat).reshape(1, -1)
            raw_df = float(self.model.decision_function(self.scaler.transform(vec))[0])
            # decision_function < 0 일수록 이상치 -> [0, 1] 위험도로 변환
            ml_score = float(np.clip(0.5 - raw_df * 2.0, 0.0, 1.0))
            ml_flagged = raw_df < -0.05
            if ml_flagged and not flags:
                flags.append(f"IsolationForest 통계적 이상 패턴 감지(점수 {ml_score:.2f})")

        # 종합 위험도 (0~100)
        rule_risk = min(
            100.0,
            feat["failed_count"] * 30.0
            + feat["chattering_index"] * 120.0
            + feat["saturation_ratio"] * 90.0
            + feat["tail_osc_theta"] * 6.0
            + feat["drift_index"] * 80.0,
        )
        risk_score = round(float(np.clip(0.65 * rule_risk + 35.0 * ml_score, 0.0, 100.0)), 1)
        is_anomaly = bool(primary_type != "NORMAL" or ml_flagged or risk_score >= 45.0)

        return {
            "is_anomaly": is_anomaly,
            "anomaly_type": primary_type,
            "anomaly_label": ANOMALY_LABELS.get(primary_type, primary_type),
            "risk_score": risk_score,
            "ml_anomaly_score": round(ml_score, 3),
            "flags": flags if flags else ["정상 안정 범위 내 동작"],
            "features": feat,
        }
