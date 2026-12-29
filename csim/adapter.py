"""학생 제어기 파일 동적 로더. 반드시 격리된 작업 프로세스 안에서만 사용합니다."""
import importlib.util
import inspect
import os
import re
import sys

import numpy as np

from .filters import compute_lead_tf_coeffs, zpk_to_ba


def strip_repeated_py_ext(filename):
    """이중 확장자(.py.py 등)를 반복 제거하여 기본 파일명 반환"""
    stem = os.path.basename(filename)
    while stem.lower().endswith(".py"):
        stem = stem[:-3]
    return stem


def parse_student_meta_from_filename(filename):
    """파일명(학번_이름_유형.py)에서 학번과 이름 자동 추출"""
    stem = strip_repeated_py_ext(filename)
    m = re.match(r"^(\d{5,12})_([^_]+)(?:_.*)?$", stem)
    if m:
        return m.group(1), m.group(2)
    return "", stem


class StudentControllerAdapter:
    """임의의 학생 제어기 파이썬 파일을 안전하게 동적 로드하고 제어 입력을 계산"""

    _load_seq = 0

    def __init__(self):
        self.module = None
        self.instance = None
        self.filepath = None
        self.student_id = "미지정"
        self.student_name = "미지정"
        self.controller_type = "미지정"
        self.filename_student_id = ""
        self.plant_token = ""
        self.plant_profile = None
        self.is_loaded = False

    def load_from_file(self, filepath, suppress_plots=True):
        # plt.show() 차단은 작업 프로세스의 matplotlib 백엔드 설정(worker._setup_plotting)이 담당합니다.
        self.is_loaded = False
        self.module = None
        self.instance = None

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"지정된 파일을 찾을 수 없습니다: {filepath}")

        file_dir = os.path.dirname(os.path.abspath(filepath))
        path_added = False
        if file_dir not in sys.path:
            sys.path.insert(0, file_dir)
            path_added = True

        StudentControllerAdapter._load_seq += 1
        mod_name = f"batch_student_mod_{StudentControllerAdapter._load_seq}_{abs(hash(filepath))}"
        spec = importlib.util.spec_from_file_location(mod_name, filepath)
        if spec is None or spec.loader is None:
            if path_added and file_dir in sys.path:
                sys.path.remove(file_dir)
            raise ImportError(f"유효한 파이썬(.py) 파일을 불러올 수 없습니다: {os.path.basename(filepath)}")

        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod

        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(mod_name, None)
            raise
        finally:
            if path_added and file_dir in sys.path:
                sys.path.remove(file_dir)

        self.module = mod
        self.filepath = filepath

        parsed_id, parsed_name = parse_student_meta_from_filename(os.path.basename(filepath))
        raw_id = str(getattr(mod, "STUDENT_ID", "")).strip()
        raw_name = str(getattr(mod, "STUDENT_NAME", "")).strip()

        self.filename_student_id = parsed_id
        self.student_id = raw_id if raw_id else (parsed_id if parsed_id else "학번미기재")
        self.student_name = raw_name if raw_name else parsed_name
        self.controller_type = str(getattr(mod, "CONTROLLER_TYPE", "사용자 정의 제어기")).strip() or "사용자 정의 제어기"

        raw_token = str(getattr(mod, "PLANT_TOKEN", "") or "").strip().upper()
        raw_profile = getattr(mod, "PLANT_PROFILE", None)
        if isinstance(raw_profile, dict):
            self.plant_profile = {
                str(k): (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                for k, v in raw_profile.items()
            }
        else:
            self.plant_profile = None
        if not raw_token and self.plant_profile is not None:
            raw_token = str(self.plant_profile.get("token", "") or "").strip().upper()
        self.plant_token = raw_token

        if hasattr(mod, "StudentController"):
            self.instance = mod.StudentController()
        else:
            self.instance = None
            if not hasattr(mod, "compute_control") and not hasattr(mod, "K"):
                raise AttributeError(
                    "파일 내에 'StudentController' 클래스, 'compute_control' 함수, "
                    "또는 상태피드백 게인 'K' 중 하나가 반드시 정의되어 있어야 합니다."
                )

        self.is_loaded = True
        self.reset()

    def reset(self):
        if not self.is_loaded:
            return
        if self.instance is not None and hasattr(self.instance, "reset"):
            self.instance.reset()
        elif hasattr(self.module, "reset"):
            self.module.reset()

    def compute(self, t, state, x_ref, dt):
        if not self.is_loaded:
            return 0.0

        if self.instance is not None and hasattr(self.instance, "compute_control"):
            return float(self.instance.compute_control(t, state, x_ref, dt))

        if hasattr(self.module, "compute_control"):
            fn = self.module.compute_control
            sig = inspect.signature(fn)
            n_params = len(sig.parameters)
            if n_params >= 4:
                return float(fn(t, state, x_ref, dt))
            if n_params == 3:
                return float(fn(state, x_ref, dt))
            if n_params == 2:
                return float(fn(state, x_ref))
            return float(fn(state))

        if hasattr(self.module, "K"):
            K = np.asarray(self.module.K, dtype=float).flatten()
            err = np.array([state[0] - x_ref, state[1], state[2], state[3]])
            return float(-np.dot(K, err))

        return 0.0

    def extract_student_classical_tf(self):
        """근궤적/주파수 응답 템플릿인 경우 내부/외부 루프 전달함수 다항식 계수 추출"""
        if not self.is_loaded or self.module is None:
            return None

        if hasattr(self.module, "RootLocusDesignParams"):
            p = self.module.RootLocusDesignParams()
            b_th, a_th = zpk_to_ba(p.z_theta, p.p_theta, p.K_theta)
            b_th_unit, _ = zpk_to_ba(p.z_theta, p.p_theta, 1.0)
            b_x, a_x = zpk_to_ba(p.z_x, p.p_x, p.K_x)
            return {
                "b_th": b_th, "a_th": a_th,
                "b_th_unit": b_th_unit, "K_theta": float(p.K_theta),
                "b_x": b_x, "a_x": a_x,
                "title": f"근궤적 제어기 ({self.student_id} {self.student_name})",
            }

        if hasattr(self.module, "FrequencyDesignParams"):
            fp = self.module.FrequencyDesignParams()
            b_th, a_th, _, _ = compute_lead_tf_coeffs(
                fp.phi_max_theta_deg, fp.w_m_theta, fp.K_dc_theta
            )
            K_equiv = b_th[0] / a_th[0]
            b_th_unit = (b_th / a_th[0]) / K_equiv
            a_th_monic = a_th / a_th[0]
            b_x, a_x, _, _ = compute_lead_tf_coeffs(
                fp.phi_max_x_deg, fp.w_m_x, fp.K_dc_x
            )
            return {
                "b_th": b_th / a_th[0], "a_th": a_th_monic,
                "b_th_unit": b_th_unit, "K_theta": float(K_equiv),
                "b_x": b_x / a_x[0], "a_x": a_x / a_x[0],
                "title": f"주파수 응답 제어기 ({self.student_id} {self.student_name})",
            }

        if self.instance is not None and hasattr(self.instance, "filter_theta"):
            ft = self.instance.filter_theta
            fx = getattr(self.instance, "filter_x", None)
            if hasattr(ft, "b_norm") and hasattr(ft, "a_norm"):
                K_equiv = ft.b_norm[0] if ft.b_norm[0] != 0 else 1.0
                return {
                    "b_th": ft.b_norm, "a_th": ft.a_norm,
                    "b_th_unit": ft.b_norm / K_equiv, "K_theta": float(K_equiv),
                    "b_x": fx.b_norm if fx else np.array([1.0]),
                    "a_x": fx.a_norm if fx else np.array([1.0]),
                    "title": f"전달함수 제어기 ({self.student_id} {self.student_name})",
                }
        return None
