"""Control Simulator AI 핵심 모듈 패키지.

구성:
- rl_controller : 강화학습(ARS-Residual RL) 기반 비선형 강건 제어기 자동 설계
- optimizer     : Gaussian Process Bayesian Optimization 기반 제어기 파라미터 자동 최적화
- predictor     : Early-Horizon ML 기반 제어성능 고속 예측기
- anomaly       : Physics-Informed IsolationForest 이상 동작·불안정 제어기 자동 탐지
- advisor       : 자연어 기반 시뮬레이션 결과 해석 및 AI 자동 피드백 엔진
- benchmark     : 기존 방식 vs AI 방식 정량 비교 벤치마크 프레임워크
"""
from .advisor import generate_ai_feedback, generate_batch_ai_summary
from .anomaly import AnomalyDetector, extract_trajectory_physics_features
from .optimizer import BayesianControllerOptimizer, OptimizationResult
from .predictor import EarlyPerformancePredictor
from .rl_controller import ResidualRLController, ResidualRLTrainer, solve_lqr_gain

__all__ = [
    "ResidualRLController",
    "ResidualRLTrainer",
    "solve_lqr_gain",
    "BayesianControllerOptimizer",
    "OptimizationResult",
    "EarlyPerformancePredictor",
    "AnomalyDetector",
    "extract_trajectory_physics_features",
    "generate_ai_feedback",
    "generate_batch_ai_summary",
]
