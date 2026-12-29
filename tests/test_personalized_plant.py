"""학번 기반 개인화 플랜트, 난이도 균일성, 엔진/복사검사 연동 테스트."""
import itertools

import numpy as np

from csim import verdict
from csim.engine import BatchSimulationEngine
from csim.filters import TustinDiscreteFilter, compute_lead_tf_coeffs, zpk_to_ba
from csim.plagiarism import PlagiarismAnalyzer
from csim.plant import (
    PLANT_MODE_AUTO,
    PLANT_MODE_PERSONALIZED,
    PLANT_MODE_STANDARD,
    InvertedPendulumPlant,
    compute_plant_token,
    personalized_params_for_student,
    resolve_plant_params,
)


def _ackermann(A, B, poles):
    n = A.shape[0]
    cols = [B]
    for _ in range(1, n):
        cols.append(A @ cols[-1])
    c_mat = np.hstack(cols)
    poly = np.real(np.poly(poles))
    phi = np.zeros_like(A, dtype=float)
    for coeff in poly:
        phi = phi @ A + coeff * np.eye(n)
    e_n = np.zeros((1, n))
    e_n[0, -1] = 1.0
    return (e_n @ np.linalg.inv(c_mat) @ phi).flatten()


class _SSAdapter:
    def __init__(self, K):
        self.K = K

    def reset(self):
        pass

    def compute(self, t, state, x_ref, dt):
        err = np.array([state[0] - x_ref, state[1], state[2], state[3]], dtype=float)
        return float(np.clip(-np.dot(self.K, err), -20.0, 20.0))


class _TFAdapter:
    def __init__(self, b_th, a_th, b_x, a_x):
        self.ft = TustinDiscreteFilter(b_th, a_th, dt=0.01)
        self.fx = TustinDiscreteFilter(b_x, a_x, dt=0.01)

    def reset(self):
        self.ft.reset()
        self.fx.reset()

    def compute(self, t, state, x_ref, dt):
        u = self.ft.step(state[2], dt) + self.fx.step(state[0] - x_ref, dt)
        return float(np.clip(u, -20.0, 20.0))


def _ss_source(sid, name, token, A, B, poles="[-3.2 + 2.2j, -3.2 - 2.2j, -4.5, -5.5]"):
    return f'''
import numpy as np
STUDENT_ID = "{sid}"
STUDENT_NAME = "{name}"
PLANT_TOKEN = "{token}"
CONTROLLER_TYPE = "상태변수 제어기 (극점 배치)"

class StateSpaceDesignParams:
    A = np.array({A.tolist()!r}, dtype=float)
    B = np.array({B.tolist()!r}, dtype=float)
    desired_poles = {poles}

def ackermann_pole_placement(A, B, poles):
    n = A.shape[0]
    cols = [B]
    for _ in range(1, n):
        cols.append(A @ cols[-1])
    C_mat = np.hstack(cols)
    poly_coeffs = np.real(np.poly(poles))
    phi_A = np.zeros_like(A, dtype=float)
    for coeff in poly_coeffs:
        phi_A = phi_A @ A + coeff * np.eye(n)
    e_n = np.zeros((1, n))
    e_n[0, -1] = 1.0
    return (e_n @ np.linalg.inv(C_mat) @ phi_A).flatten()

class StudentController:
    def __init__(self):
        p = StateSpaceDesignParams()
        self.K = ackermann_pole_placement(p.A, p.B, p.desired_poles)
    def reset(self):
        pass
    def compute_control(self, t, state, x_ref, dt):
        err = np.array([state[0] - x_ref, state[1], state[2], state[3]], dtype=float)
        return float(np.clip(-np.dot(self.K, err), -20.0, 20.0))
'''


def test_personalized_params_determinism_and_bounds():
    p1 = personalized_params_for_student("20261001")
    p2 = personalized_params_for_student(" 20261001 ")
    p3 = personalized_params_for_student("20261002")

    assert p1 == p2
    assert p1["personalized"] is True
    assert p1["token"] == compute_plant_token("20261001")
    assert len(p1["token"]) == 12
    assert p1 != p3

    for sid in ("202256004", "202256038", "20261001", "20261099", "202411477"):
        p = personalized_params_for_student(sid)
        assert 0.42 <= p["M"] <= 0.58
        assert 0.170 <= p["m"] <= 0.230
        assert 0.08 <= p["b"] <= 0.14
        assert 0.260 <= p["l"] <= 0.340
        assert abs(p["I"] - round(p["m"] * p["l"] ** 2 / 3.0, 5)) <= 1e-9

    params_auto_std, warn_std = resolve_plant_params(PLANT_MODE_AUTO, "20261001", "20261001", "")
    assert params_auto_std["personalized"] is False and warn_std == ""

    params_pers, warn_pers = resolve_plant_params(PLANT_MODE_PERSONALIZED, "20261001", "20261001", "")
    assert params_pers["personalized"] is True and warn_pers == ""

    params_bad_tok, warn_tok = resolve_plant_params(PLANT_MODE_AUTO, "20261002", "20261002", p1["token"])
    assert params_bad_tok["student_id"] == "20261002"
    assert "토큰 불일치" in warn_tok

    params_force_std, warn_force_std = resolve_plant_params(PLANT_MODE_STANDARD, "20261002", "20261002", p1["token"])
    assert params_force_std["personalized"] is False and warn_force_std == ""


def test_difficulty_uniformity_across_16_extremes():
    corners = list(itertools.product([0.42, 0.58], [0.17, 0.23], [0.08, 0.14], [0.26, 0.34]))
    for M, m, b, l in corners:
        plant = InvertedPendulumPlant(M=M, m=m, b=b, l=l, I=round(m * l * l / 3.0, 5))
        A, B = plant.get_linearized_AB()
        wu = float(np.sqrt(A[3, 2]))
        scale_th = 4.5455 / abs(B[3, 0])
        scale_x = 1.8182 / abs(B[1, 0])

        eng = BatchSimulationEngine(dt=0.01, sim_duration=8.0)
        eng.plant = plant

        K = _ackermann(A, B, [-3.2 + 2.2j, -3.2 - 2.2j, -4.5, -5.5])
        _, _, _, sc_ss = eng.run_scenarios(_SSAdapter(K))
        assert sc_ss == 100.0

        b_th, a_th = zpk_to_ba([5.5 * (wu / 5.584)], [60.0], 720.0 * scale_th)
        b_x, a_x = zpk_to_ba([1.1], [50.0], 600.0 * scale_x)
        _, _, _, sc_rl = eng.run_scenarios(_TFAdapter(b_th, a_th, b_x, a_x))
        assert sc_rl == 100.0

        b_th2, a_th2, _, _ = compute_lead_tf_coeffs(56.0, 18.0, 66.0 * scale_th * (wu / 5.584))
        b_x2, a_x2, _, _ = compute_lead_tf_coeffs(72.0, 7.0, 13.5 * scale_x)
        _, _, _, sc_fq = eng.run_scenarios(_TFAdapter(b_th2, a_th2, b_x2, a_x2))
        assert sc_fq == 100.0


def test_engine_modes_and_token_warning(tmp_path):
    sid_a, sid_b = "20261001", "20261002"
    plant_a = InvertedPendulumPlant.for_student(sid_a)
    A_a, B_a = plant_a.get_linearized_AB()

    f_valid = tmp_path / f"{sid_a}_홍길동_state_space.py"
    f_valid.write_text(_ss_source(sid_a, "홍길동", plant_a.token, A_a, B_a), encoding="utf-8")

    # 타 학번(A)의 토큰/파일을 복사해 B 명의로 제출한 파일
    f_stolen = tmp_path / f"{sid_b}_임꺽정_state_space.py"
    f_stolen.write_text(_ss_source(sid_b, "임꺽정", plant_a.token, A_a, B_a), encoding="utf-8")

    eng_auto = BatchSimulationEngine(timeout=10.0, plant_mode=PLANT_MODE_AUTO)
    rec_valid = eng_auto.evaluate_file(1, str(f_valid), str(tmp_path))
    assert rec_valid["status"] == verdict.PASS
    assert rec_valid["total_score"] == 100.0
    assert rec_valid["plant_params"]["personalized"] is True
    assert rec_valid["plant_params"]["token"] == plant_a.token
    assert rec_valid["token_warning"] == ""

    rec_stolen = eng_auto.evaluate_file(2, str(f_stolen), str(tmp_path))
    assert "토큰 불일치" in rec_stolen["token_warning"]
    assert "토큰 불일치" in rec_stolen["remarks"]

    # standard 모드에서는 개인화 토큰이 있어도 표준 CTMS 플랜트로 평가
    eng_std = BatchSimulationEngine(timeout=10.0, plant_mode=PLANT_MODE_STANDARD)
    rec_std = eng_std.evaluate_file(1, str(f_valid), str(tmp_path))
    assert rec_std["plant_params"]["personalized"] is False
    assert rec_std["token_warning"] == ""


def test_plagiarism_detects_stolen_token_and_illegal_ab(tmp_path):
    sid_a, sid_b = "20261001", "20261002"
    plant_a = InvertedPendulumPlant.for_student(sid_a)
    plant_b = InvertedPendulumPlant.for_student(sid_b)
    A_a, B_a = plant_a.get_linearized_AB()

    f_a = tmp_path / f"{sid_a}_김원본_state_space.py"
    f_a.write_text(_ss_source(sid_a, "김원본", plant_a.token, A_a, B_a), encoding="utf-8")

    # 사례 1: B가 본인 템플릿(토큰 B)에 A의 개인화 행렬 A_a, B_a만 베껴 입력 (극점은 다르게 변경)
    f_b_ab = tmp_path / f"{sid_b}_박행렬도용_state_space.py"
    f_b_ab.write_text(
        _ss_source(sid_b, "박행렬도용", plant_b.token, A_a, B_a, poles="[-3.0 + 2.0j, -3.0 - 2.0j, -7.0, -8.0]"),
        encoding="utf-8",
    )

    analyzer = PlagiarismAnalyzer()
    pairs, errs = analyzer.analyze_files([str(f_a), str(f_b_ab)], str(tmp_path))
    assert errs == [] and len(pairs) == 1
    assert pairs[0]["severity"] == 3
    assert "불법 일치" in pairs[0]["remarks"]

    # 사례 2: C가 A의 파일(토큰 A)을 그대로 받아 학번/이름과 극점만 바꿈
    sid_c = "20261003"
    f_c_tok = tmp_path / f"{sid_c}_이토큰도용_state_space.py"
    f_c_tok.write_text(
        _ss_source(sid_c, "이토큰도용", plant_a.token, A_a, B_a, poles="[-2.5 + 2.0j, -2.5 - 2.0j, -6.0, -7.0]"),
        encoding="utf-8",
    )
    pairs2, _ = analyzer.analyze_files([str(f_a), str(f_c_tok)], str(tmp_path))
    assert len(pairs2) == 1
    assert pairs2[0]["severity"] == 3
    assert "발급 토큰 일치" in pairs2[0]["remarks"]
