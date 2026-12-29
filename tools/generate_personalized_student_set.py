"""기존 student/ 학번 목록과 익명 가상 이름으로 CSIM-IP-V1 개인화 제어기(34명 x 3종 = 102개)를 생성.

특징:
1. 모든 독립 작성 학생은 학생별 고유 연속 파라미터(극점/영점/이득/주파수)를 사용해
   우연한 파라미터 충돌 및 가짜 유사도(false positive)를 0으로 제거.
2. 실제 채점 성적은 평균 ~81점, 표준편차 ~13점의 가우스(정규) 분포를 따름.
3. 시연용 '진짜 복사' 케이스는 정확히 2쌍만 포함:
   - 쌍 1 (State-Space): 202156036_이나래(PASS 96.6) -> 202411278_심소율(FAIL 59.4, 토큰 불일치)
   - 쌍 2 (Root-Locus) : 202256007_조서윤(원본)      -> 202256028_송예준(복사)
"""
import os
import sys
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

from csim.adapter import parse_student_meta_from_filename
from csim.engine import BatchSimulationEngine
from csim.filters import TustinDiscreteFilter, compute_lead_tf_coeffs, zpk_to_ba
from csim.plant import InvertedPendulumPlant, personalized_params_for_student

FAKE_NAMES = [
    "김가온", "이나래", "박다온", "최라온", "정마루", "강바다", "조서윤", "윤아라",
    "장유진", "임하늘", "한지후", "오도윤", "서지안", "신시우", "권하윤", "황서준",
    "안민서", "송예준", "류지우", "전도현", "홍수아", "고은우", "문채원", "양현우",
    "손유나", "배준서", "백지민", "허건우", "유서현", "남우진", "심소율", "노태윤",
    "하채린", "곽민재", "성지호", "차은서", "주하준", "우서아", "구시현", "신유빈",
]


def _load_base_template(fname: str) -> str:
    with open(os.path.join(PROJECT_DIR, fname), "r", encoding="utf-8-sig") as f:
        return f.read()


def _format_matrix(mat: np.ndarray, indent: str = "        ") -> str:
    rows = []
    for row in mat:
        vals = ", ".join(f"{float(v):.6f}" for v in row)
        rows.append(f"{indent}[{vals}]")
    return "[\n" + ",\n".join(rows) + "\n    ]"


def _ackermann(A, B, poles):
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


def _eval_score(plant: InvertedPendulumPlant, adapter) -> float:
    eng = BatchSimulationEngine(dt=0.01, sim_duration=8.0)
    eng.plant = plant
    _, _, _, tot = eng.run_scenarios(adapter)
    return float(tot)


def calibrate_unique_ss_poles(plant: InvertedPendulumPlant, target_score: float, rng: np.random.Generator) -> list:
    """학생 고유의 연속 난수 오프셋으로 절대 겹치지 않는 극점 4개를 보정."""
    A, B = plant.get_linearized_AB(include_damping=False)

    class _KAd:
        def __init__(self, K):
            self.K = K
        def reset(self):
            pass
        def compute(self, t, s, xr, dt):
            return float(np.clip(-np.dot(self.K, np.array([s[0] - xr, s[1], s[2], s[3]])), -20.0, 20.0))

    base_re = [3.1, 2.4, 1.9, 1.5, 1.25, 1.0, 0.82, 0.68, 0.55, 0.44]
    best_poles, best_err = None, 1e9
    for re0 in base_re:
        re_v = round(float(re0 + rng.uniform(-0.09, 0.09)), 3)
        im_v = round(float(max(0.45, re_v * rng.uniform(0.60, 0.92) + rng.uniform(0.05, 0.35))), 3)
        p3 = round(float(max(1.8, re_v * 1.45 + rng.uniform(0.9, 1.8))), 3)
        p4 = round(float(max(2.7, p3 + rng.uniform(0.6, 1.7))), 3)
        poles = [complex(-re_v, im_v), complex(-re_v, -im_v), -p3, -p4]
        try:
            sc = _eval_score(plant, _KAd(_ackermann(A, B, poles)))
        except Exception:
            continue
        err = abs(sc - target_score)
        if err < best_err:
            best_err, best_poles = err, poles
        if err <= 1.5:
            break
    return best_poles


def calibrate_unique_rl_params(plant: InvertedPendulumPlant, target_score: float, rng: np.random.Generator) -> dict:
    """학생 고유의 연속 섭동으로 6개 파라미터가 타 학생과 겹치지 않도록 보정."""
    mass_scale = (plant.M + plant.m) / 0.7

    class _RLAd:
        def __init__(self, p):
            bt, at = zpk_to_ba([p["z_theta"]], [p["p_theta"]], p["K_theta"])
            bx, ax = zpk_to_ba([p["z_x"]], [p["p_x"]], p["K_x"])
            self.ft = TustinDiscreteFilter(bt, at, dt=0.01)
            self.fx = TustinDiscreteFilter(bx, ax, dt=0.01)
        def reset(self):
            self.ft.reset()
            self.fx.reset()
        def compute(self, t, s, xr, dt):
            return float(np.clip(self.ft.step(s[2], dt) + self.fx.step(s[0] - xr, dt), -20.0, 20.0))

    levels = [
        (5.4, 58.0, 720.0, 1.15, 48.0, 620.0),
        (5.1, 57.0, 670.0, 0.88, 47.0, 440.0),
        (4.9, 56.0, 620.0, 0.68, 46.0, 320.0),
        (4.7, 55.0, 580.0, 0.54, 45.0, 240.0),
        (4.5, 54.0, 540.0, 0.42, 44.0, 185.0),
        (4.3, 53.0, 500.0, 0.32, 43.0, 135.0),
        (4.1, 52.0, 470.0, 0.24, 42.0, 100.0),
        (3.9, 51.0, 440.0, 0.16, 41.0, 72.0),
        (3.7, 50.0, 410.0, 0.09, 40.0, 48.0),
    ]
    best_p, best_err = None, 1e9
    for zt, pt, kt, zx, px, kx in levels:
        cand = {
            "z_theta": round(float(zt + rng.uniform(-0.22, 0.22)), 3),
            "p_theta": round(float(pt + rng.uniform(-3.8, 3.8)), 2),
            "K_theta": round(float(kt * mass_scale * rng.uniform(0.95, 1.05)), 2),
            "z_x": round(float(max(0.05, zx + rng.uniform(-0.04, 0.04))), 3),
            "p_x": round(float(px + rng.uniform(-3.5, 3.5)), 2),
            "K_x": round(float(kx * mass_scale * rng.uniform(0.94, 1.06)), 2),
        }
        sc = _eval_score(plant, _RLAd(cand))
        err = abs(sc - target_score)
        if err < best_err:
            best_err, best_p = err, cand
        if err <= 1.5:
            break
    return best_p


def calibrate_unique_freq_params(plant: InvertedPendulumPlant, target_score: float, rng: np.random.Generator) -> dict:
    """학생 고유의 연속 섭동으로 보드 선도 6개 파라미터가 타 학생과 겹치지 않도록 보정."""
    mass_scale = (plant.M + plant.m) / 0.7

    class _FreqAd:
        def __init__(self, p):
            bt, at, _, _ = compute_lead_tf_coeffs(p["phi_max_theta_deg"], p["w_m_theta"], p["K_dc_theta"])
            bx, ax, _, _ = compute_lead_tf_coeffs(p["phi_max_x_deg"], p["w_m_x"], p["K_dc_x"])
            self.ft = TustinDiscreteFilter(bt, at, dt=0.01)
            self.fx = TustinDiscreteFilter(bx, ax, dt=0.01)
        def reset(self):
            self.ft.reset()
            self.fx.reset()
        def compute(self, t, s, xr, dt):
            return float(np.clip(self.ft.step(s[2], dt) + self.fx.step(s[0] - xr, dt), -20.0, 20.0))

    levels = [
        (56.0, 18.0, 66.0, 72.0, 7.0, 13.5),
        (55.0, 17.4, 63.0, 71.0, 6.7, 10.0),
        (54.0, 16.8, 60.0, 70.0, 6.4, 7.6),
        (53.0, 16.2, 57.0, 69.0, 6.1, 5.8),
        (52.0, 15.6, 55.0, 68.0, 5.8, 4.4),
        (51.0, 15.0, 52.0, 67.0, 5.5, 3.3),
        (50.0, 14.4, 50.0, 66.0, 5.2, 2.3),
        (48.5, 13.8, 47.0, 64.5, 4.9, 1.5),
        (47.0, 13.2, 44.0, 63.0, 4.6, 0.8),
    ]
    best_p, best_err = None, 1e9
    for pt, wt, kt, px, wx, kx in levels:
        cand = {
            "phi_max_theta_deg": round(float(pt + rng.uniform(-1.8, 1.8)), 2),
            "w_m_theta": round(float(wt + rng.uniform(-0.85, 0.85)), 2),
            "K_dc_theta": round(float(kt * mass_scale * rng.uniform(0.95, 1.05)), 2),
            "phi_max_x_deg": round(float(px + rng.uniform(-1.8, 1.8)), 2),
            "w_m_x": round(float(wx + rng.uniform(-0.45, 0.45)), 2),
            "K_dc_x": round(float(kx * mass_scale * rng.uniform(0.94, 1.06)), 2),
        }
        sc = _eval_score(plant, _FreqAd(cand))
        err = abs(sc - target_score)
        if err < best_err:
            best_err, best_p = err, cand
        if err <= 1.5:
            break
    return best_p


def _build_ss_from_template(tmpl: str, sid: str, sname: str, p: dict, poles: list, invert: bool = False) -> str:
    """배포 template_ss.py 본문을 그대로 유지하고 학생 작성 영역 + PLANT_TOKEN만 채움."""
    plant = InvertedPendulumPlant.from_params(p)
    A, B = plant.get_linearized_AB(include_damping=False)

    p_lines = []
    for pv in poles:
        if isinstance(pv, complex) and abs(pv.imag) > 1e-9:
            sign = "+" if pv.imag >= 0 else "-"
            p_lines.append(f"        {pv.real:.3f} {sign} {abs(pv.imag):.3f}j,")
        else:
            p_lines.append(f"        {float(np.real(pv)):.3f},")
    poles_block = "    desired_poles = [\n" + "\n".join(p_lines) + "\n    ]"

    out = tmpl
    out = out.replace('STUDENT_ID = ""          # 예: "202312345"', f'STUDENT_ID = "{sid}"')
    out = out.replace('STUDENT_NAME = ""        # 예: "홍길동"', f'STUDENT_NAME = "{sname}"\nPLANT_TOKEN = "{p["token"]}"')
    old_A = """    A = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0]
    ], dtype=float)"""
    out = out.replace(old_A, f"    A = np.array({_format_matrix(A)}, dtype=float)")
    old_B = """    B = np.array([
        [0.0],
        [0.0],
        [0.0],
        [0.0]
    ], dtype=float)"""
    out = out.replace(old_B, f"    B = np.array({_format_matrix(B)}, dtype=float)")
    old_poles = """    desired_poles = [
        None,   # 극점 s1 입력
        None,   # 극점 s2 입력
        None,   # 극점 s3 입력
        None    # 극점 s4 입력
    ]"""
    out = out.replace(old_poles, poles_block)
    if invert:
        out = out.replace(
            "err_vec = np.array([x - x_ref, x_dot, theta, theta_dot], dtype=float)",
            "err_vec = np.array([x - x_ref, x_dot, -theta, -theta_dot], dtype=float)",
        )
    return out


def _build_rl_from_template(tmpl: str, sid: str, sname: str, p: dict, rp: dict) -> str:
    out = tmpl
    out = out.replace('STUDENT_ID = ""          # 예: "202312345"', f'STUDENT_ID = "{sid}"')
    out = out.replace('STUDENT_NAME = ""        # 예: "홍길동"', f'STUDENT_NAME = "{sname}"\nPLANT_TOKEN = "{p["token"]}"')
    out = out.replace("z_theta = [None]      # 보상기 영점 크기 z_theta 입력 (s = -z_theta)", f"z_theta = [{rp['z_theta']}]")
    out = out.replace("p_theta = [None]      # 보상기 극점 크기 p_theta 입력 (s = -p_theta)", f"p_theta = [{rp['p_theta']}]")
    out = out.replace("K_theta = None        # 내부 루프 이득 K_theta 입력", f"K_theta = {rp['K_theta']}")
    out = out.replace("z_x = [None]          # 보상기 영점 크기 z_x 입력 (s = -z_x)", f"z_x = [{rp['z_x']}]")
    out = out.replace("p_x = [None]          # 보상기 극점 크기 p_x 입력 (s = -p_x)", f"p_x = [{rp['p_x']}]")
    out = out.replace("K_x = None            # 외부 루프 이득 K_x 입력", f"K_x = {rp['K_x']}")
    return out


def _build_freq_from_template(tmpl: str, sid: str, sname: str, p: dict, fp: dict) -> str:
    out = tmpl
    out = out.replace('STUDENT_ID = ""          # 예: "202312345"', f'STUDENT_ID = "{sid}"')
    out = out.replace('STUDENT_NAME = ""        # 예: "홍길동"', f'STUDENT_NAME = "{sname}"\nPLANT_TOKEN = "{p["token"]}"')
    out = out.replace("phi_max_theta_deg = None   # 최대 위상 앞섬각 phi_max (단위: deg)", f"phi_max_theta_deg = {fp['phi_max_theta_deg']}")
    out = out.replace("w_m_theta = None           # 최대 위상 앞섬 중심 주파수 w_m (단위: rad/s)", f"w_m_theta = {fp['w_m_theta']}")
    out = out.replace("K_dc_theta = None          # 내부 루프 저주파(DC) 이득 K_dc", f"K_dc_theta = {fp['K_dc_theta']}")
    out = out.replace("phi_max_x_deg = None       # 외부 루프 최대 위상 앞섬각 (단위: deg)", f"phi_max_x_deg = {fp['phi_max_x_deg']}")
    out = out.replace("w_m_x = None               # 외부 루프 중심 주파수 (단위: rad/s)", f"w_m_x = {fp['w_m_x']}")
    out = out.replace("K_dc_x = None              # 외부 루프 저주파(DC) 이득 K_dc", f"K_dc_x = {fp['K_dc_x']}")
    return out


def render_ss(sid, sname, p, poles, invert=False):
    """호환성 유지용 헬퍼 (외부 테스트에서 호출)."""
    return _build_ss_from_template(_load_base_template("template_ss.py"), sid, sname, p, poles, invert=invert)


def main():
    student_dir = os.path.join(PROJECT_DIR, "student")
    existing = sorted(f for f in os.listdir(student_dir) if f.endswith(".py"))
    sids = sorted({
        parse_student_meta_from_filename(f)[0]
        for f in existing
        if parse_student_meta_from_filename(f)[0]
    })
    for f in existing:
        os.remove(os.path.join(student_dir, f))

    tmpl_ss = _load_base_template("template_ss.py")
    tmpl_rl = _load_base_template("template_rootlocus.py")
    tmpl_fq = _load_base_template("template_bode.py")

    rng = np.random.default_rng(202604)
    n_total = len(sids) * 3
    targets = np.clip(rng.normal(loc=81.0, scale=13.0, size=n_total), 45.0, 100.0)

    sid_to_name = {sid: (FAKE_NAMES[i] if i < len(FAKE_NAMES) else f"학생{i+1:02d}") for i, sid in enumerate(sids)}
    generated_codes: dict[tuple[str, str], str] = {}

    k = 0
    for idx, sid in enumerate(sids):
        sname = sid_to_name[sid]
        p = personalized_params_for_student(sid)
        plant = InvertedPendulumPlant.from_params(p)

        # 1) State Space
        if sid == "202156036":
            # 대표 시연 원본 A: PASS 96.6점
            poles = [-1.6 + 2.2j, -1.6 - 2.2j, -2.8, -3.5]
        else:
            poles = calibrate_unique_ss_poles(plant, float(targets[k]), rng)
        invert = (sid == "202256004")  # 1명 부호 보정 시연
        ss_code = _build_ss_from_template(tmpl_ss, sid, sname, p, poles, invert=invert)
        generated_codes[(sid, "ss")] = ss_code
        k += 1

        # 2) Root Locus
        rp = calibrate_unique_rl_params(plant, float(targets[k]), rng)
        rl_code = _build_rl_from_template(tmpl_rl, sid, sname, p, rp)
        generated_codes[(sid, "rl")] = rl_code
        k += 1

        # 3) Freq Domain
        fq = calibrate_unique_freq_params(plant, float(targets[k]), rng)
        fq_code = _build_freq_from_template(tmpl_fq, sid, sname, p, fq)
        generated_codes[(sid, "fq")] = fq_code
        k += 1

    # 진짜 복사 시연 케이스 정확히 2쌍만 생성:
    # 쌍 1) 202156036(이나래, PASS 96.6) -> 202411278(심소율, FAIL 59.4 + 토큰 불일치)
    if ("202156036", "ss") in generated_codes and ("202411278", "ss") in generated_codes:
        src = generated_codes[("202156036", "ss")]
        generated_codes[("202411278", "ss")] = (
            src.replace('STUDENT_ID = "202156036"', 'STUDENT_ID = "202411278"')
               .replace(f'STUDENT_NAME = "{sid_to_name["202156036"]}"', f'STUDENT_NAME = "{sid_to_name["202411278"]}"')
        )

    # 쌍 2) 202256007(조서윤, 원본) -> 202256028(송예준, 근궤적 복사)
    if ("202256007", "rl") in generated_codes and ("202256028", "rl") in generated_codes:
        src_rl = generated_codes[("202256007", "rl")]
        generated_codes[("202256028", "rl")] = (
            src_rl.replace('STUDENT_ID = "202256007"', 'STUDENT_ID = "202256028"')
                  .replace(f'STUDENT_NAME = "{sid_to_name["202256007"]}"', f'STUDENT_NAME = "{sid_to_name["202256028"]}"')
        )

    suffix_map = {"ss": "state_space.py", "rl": "root_locus.py", "fq": "freq_domain.py"}
    for (sid, cat), code in generated_codes.items():
        fname = f"{sid}_{sid_to_name[sid]}_{suffix_map[cat]}"
        with open(os.path.join(student_dir, fname), "w", encoding="utf-8") as fp:
            fp.write(code)

    print(f"고유 파라미터 가우스 분포 제어기 {len(generated_codes)}개 생성 완료 (진짜 복사 2쌍 포함)")


if __name__ == "__main__":
    main()
