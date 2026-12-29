"""Early-Horizon 머신러닝 기반 제어성능 고속 예측기 (Surrogate Predictor).

핵심 아이디어:
- 8.0초 전체 시뮬레이션 대신 초기 horizon(기본 0.8초, 80스텝 = 10% 시간)의
  비선형 과도응답 물리 특징(21차원)만 추출하여:
  1) 최종 100점 환산 점수 회귀 (HistGradientBoostingRegressor)
  2) 최종 판정(PASS/WARN/FAIL) 분류 (RandomForestClassifier)
  를 수행합니다.
- 학습 데이터와 평가 데이터를 엄격히 분리(Stratified Train/Test Split + 5-Fold CV)해
  R², MAE, RMSE, F1-score 및 추론 가속 배수를 정량 보고합니다.
"""
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split

from ..engine import BatchSimulationEngine
from ..plant import InvertedPendulumPlant


def extract_early_features(trajectories: dict, horizon_s: float = 0.8) -> np.ndarray:
    """S1/S2/S3 초기 horizon_s 구간의 궤적에서 21차원 물리 특징 벡터 추출."""
    feats = []
    for key in ("S1", "S2", "S3"):
        tr = trajectories.get(key) if trajectories else None
        if not tr or len(tr.get("t", [])) < 3:
            feats.extend([99.0, 99.0, 9.9, 9.9, 1.0, 1.0, 0.0])
            continue

        t = np.asarray(tr["t"], dtype=float)
        x = np.asarray(tr["x"], dtype=float)
        xref = np.asarray(tr["xref"], dtype=float)
        th = np.asarray(tr["theta_deg"], dtype=float)
        u = np.asarray(tr["u"], dtype=float)

        # S3는 t=2.0s에 외란이 인가되므로 외란 직후 [2.0, 2.0 + horizon_s] 구간 사용
        if key == "S3":
            mask = (t >= 2.0) & (t <= 2.0 + horizon_s + 1e-9)
            if np.sum(mask) < 3:
                mask = t <= horizon_s + 1e-9
        else:
            mask = t <= horizon_s + 1e-9

        th_w = th[mask]
        ex_w = (x - xref)[mask]
        u_w = u[mask]

        max_th = float(np.max(np.abs(th_w)))
        end_th = float(abs(th_w[-1]))
        max_ex = float(np.max(np.abs(ex_w)))
        end_ex = float(abs(ex_w[-1]))
        sat_r = float(np.mean(np.abs(u_w) >= 19.6))
        # 초기 에너지 성장률 (후반/전반)
        half = max(1, len(th_w) // 2)
        rms_1 = float(np.sqrt(np.mean(th_w[:half] ** 2))) + 1e-4
        rms_2 = float(np.sqrt(np.mean(th_w[half:] ** 2))) + 1e-4
        growth = float(np.clip(rms_2 / rms_1, 0.0, 20.0))
        u_rms = float(np.sqrt(np.mean(u_w**2))) / 20.0
        feats.extend([max_th, end_th, max_ex, end_ex, sat_r, growth, u_rms])

    return np.asarray(feats, dtype=float)


def generate_synthetic_controller_dataset(n_samples: int = 160, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """다양한 안정·경계·불안정 제어기 샘플을 생성해 (X_early, y_score, y_class) 반환."""
    rng = np.random.default_rng(seed)
    engine = BatchSimulationEngine(dt=0.01, sim_duration=8.0)
    X_list, y_score_list, y_cls_list = [], [], []

    class _KAdapter:
        def __init__(self, K):
            self.K = K
        def reset(self):
            pass
        def compute(self, t, state, x_ref, dt):
            err = np.array([state[0] - x_ref, state[1], state[2], state[3]], dtype=float)
            return float(-np.dot(self.K, err))

    # 안정(LQR/PP 주변), 경계(느린 수렴), 불안정(부족 게인/과다 게인) 혼합 샘플링
    k_lqr = np.array([-14.1421, -13.1950, -64.5512, -11.3324])
    for i in range(n_samples):
        mode = i % 4
        if mode == 0:
            # 우수~보통 영역
            K = k_lqr * rng.uniform(0.55, 1.45, size=4)
        elif mode == 1:
            # 경계/느린 수렴 영역 (위치 게인 약화)
            K = k_lqr * np.array([rng.uniform(0.10, 0.45), rng.uniform(0.20, 0.70), rng.uniform(0.65, 1.2), rng.uniform(0.55, 1.1)])
        elif mode == 2:
            # 광범위 무작위 영역
            K = np.array([
                rng.uniform(-30.0, -0.5),
                rng.uniform(-25.0, -0.5),
                rng.uniform(-110.0, -15.0),
                rng.uniform(-22.0, -1.0),
            ])
        else:
            # 불안정/발산 영역
            K = np.array([
                rng.uniform(-5.0, 5.0),
                rng.uniform(-5.0, 2.0),
                rng.uniform(-40.0, 10.0),
                rng.uniform(-6.0, 2.0),
            ])

        metrics, _, trajs, total = engine.run_scenarios(_KAdapter(K))
        X_list.append(extract_early_features(trajs))
        y_score_list.append(float(total))
        if total >= 80.0 and all(m["failed_reason"] is None and m["passed"] for m in metrics.values()):
            cls = 2  # PASS
        elif total >= 70.0:
            cls = 1  # WARN
        else:
            cls = 0  # FAIL
        y_cls_list.append(cls)

    return np.asarray(X_list, dtype=float), np.asarray(y_score_list, dtype=float), np.asarray(y_cls_list, dtype=int)


class EarlyPerformancePredictor:
    """초기 0.8초 응답만으로 최종 8초 점수와 합격 여부를 예측하는 ML 모델."""

    CLASS_NAMES = {0: "FAIL", 1: "WARN", 2: "PASS"}

    def __init__(self, horizon_s: float = 0.8, seed: int = 42):
        self.horizon_s = float(horizon_s)
        self.seed = int(seed)
        self.regressor = HistGradientBoostingRegressor(
            max_depth=5, max_iter=150, learning_rate=0.06, random_state=self.seed
        )
        self.classifier = RandomForestClassifier(
            n_estimators=140, max_depth=8, random_state=self.seed, class_weight="balanced"
        )
        self.is_fitted = False
        self.eval_report: dict = {}

    def fit_and_evaluate(self, X: np.ndarray, y_score: np.ndarray, y_cls: np.ndarray, test_size: float = 0.30) -> dict:
        """학습/평가 데이터 분리(70/30) + 5-Fold 교차검증 수행 후 정량 지표 반환."""
        # 클래스 불균형 시 안전하게 stratify 적용
        _, counts = np.unique(y_cls, return_counts=True)
        strat = y_cls if np.all(counts >= 2) else None
        X_tr, X_te, ys_tr, ys_te, yc_tr, yc_te = train_test_split(
            X, y_score, y_cls, test_size=test_size, random_state=self.seed, stratify=strat
        )

        # 5-Fold CV (학습셋 내부)
        kf = KFold(n_splits=min(5, len(X_tr)), shuffle=True, random_state=self.seed)
        cv_r2, cv_mae = [], []
        for tr_i, va_i in kf.split(X_tr):
            reg_cv = HistGradientBoostingRegressor(max_depth=5, max_iter=150, learning_rate=0.06, random_state=self.seed)
            reg_cv.fit(X_tr[tr_i], ys_tr[tr_i])
            pred_va = np.clip(reg_cv.predict(X_tr[va_i]), 0.0, 100.0)
            cv_r2.append(float(r2_score(ys_tr[va_i], pred_va)))
            cv_mae.append(float(mean_absolute_error(ys_tr[va_i], pred_va)))

        # 최종 학습 및 홀드아웃 테스트셋 평가
        self.regressor.fit(X_tr, ys_tr)
        self.classifier.fit(X_tr, yc_tr)
        self.is_fitted = True

        t0 = time.perf_counter()
        pred_score = np.clip(self.regressor.predict(X_te), 0.0, 100.0)
        pred_cls = self.classifier.predict(X_te)
        infer_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(X_te))

        self.eval_report = {
            "n_total": int(len(X)),
            "n_train": int(len(X_tr)),
            "n_test": int(len(X_te)),
            "horizon_s": self.horizon_s,
            "cv_r2_mean": round(float(np.mean(cv_r2)), 4),
            "cv_r2_std": round(float(np.std(cv_r2)), 4),
            "cv_mae_mean": round(float(np.mean(cv_mae)), 3),
            "test_r2": round(float(r2_score(ys_te, pred_score)), 4),
            "test_mae": round(float(mean_absolute_error(ys_te, pred_score)), 3),
            "test_rmse": round(float(root_mean_squared_error(ys_te, pred_score)), 3),
            "test_acc": round(float(accuracy_score(yc_te, pred_cls)), 4),
            "test_f1_macro": round(float(f1_score(yc_te, pred_cls, average="macro", zero_division=0)), 4),
            "infer_ms_per_sample": round(float(infer_ms), 4),
        }
        return self.eval_report

    def predict_from_trajectories(self, trajectories: dict) -> dict:
        if not self.is_fitted:
            raise RuntimeError("예측기가 아직 학습되지 않았습니다. fit_and_evaluate()를 먼저 호출하십시오.")
        x = extract_early_features(trajectories, horizon_s=self.horizon_s).reshape(1, -1)
        score = float(np.clip(self.regressor.predict(x)[0], 0.0, 100.0))
        cls_id = int(self.classifier.predict(x)[0])
        probs = self.classifier.predict_proba(x)[0]
        conf = float(np.max(probs))
        return {
            "predicted_score": round(score, 1),
            "predicted_status": self.CLASS_NAMES.get(cls_id, "FAIL"),
            "confidence": round(conf * 100.0, 1),
        }
