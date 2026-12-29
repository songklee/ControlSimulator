"""폴더 일괄 시뮬레이션 및 채점 엔진.

공개 API(`evaluate_file`, `run_folder`)는 항상 학생 코드를 별도 프로세스에서 실행합니다.
`evaluate_file_in_process` 는 작업 프로세스 내부 전용입니다.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
import traceback

import numpy as np

from . import reporting, roster, security, verdict
from .adapter import StudentControllerAdapter, parse_student_meta_from_filename
from .plant import (
    PLANT_MODE_AUTO,
    VALID_PLANT_MODES,
    InvertedPendulumPlant,
    resolve_plant_params,
)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_TIMEOUT = 30.0      # 제어기 파일 1개당 제한시간(초)
DEFAULT_MEMORY_MB = 2048    # 작업 프로세스 메모리 상한(Windows)

# 하위 폴더 탐색 때 건너뛰는 프로젝트 자체 폴더
_INTERNAL_DIRS = ("csim", "tests", "tools", "legacy", "docs", "logs", "dist", "temp")


class BatchSimulationEngine:
    """폴더 내 모든 파이썬 제어기 파일을 스캔해 3대 시나리오 일괄 시뮬레이션 수행"""

    SCENARIOS = [
        {
            "key": "S1",
            "name": "S1: 초기 각도 복원 (θ₀=+15°, x_ref=0m)",
            "theta0_deg": 15.0,
            "x_ref": 0.0,
            "dist_at_2s": False,
            "max_pts": 35.0,
            "settle_base": 0.0,
        },
        {
            "key": "S2",
            "name": "S2: 스텝 위치 추종 (θ₀=0°, x_ref=+0.5m)",
            "theta0_deg": 0.0,
            "x_ref": 0.5,
            "dist_at_2s": False,
            "max_pts": 35.0,
            "settle_base": 0.0,
        },
        {
            "key": "S3",
            "name": "S3: 충격 외란 제거 (t=2.0s, +12N)",
            "theta0_deg": 0.0,
            "x_ref": 0.0,
            "dist_at_2s": True,
            "max_pts": 30.0,
            "settle_base": 2.0,
        },
    ]

    EXCLUDED_PREFIXES = (
        "__init__",
        "controlSim_",
        "inverted_pendulum_evaluator",
        "generate_mock_submissions",
        "folder_batch_simulator",
        "template",
        "templete",
    )

    def __init__(self, dt=0.01, sim_duration=8.0,
                 timeout=DEFAULT_TIMEOUT, memory_limit_mb=DEFAULT_MEMORY_MB,
                 plant_mode=PLANT_MODE_AUTO, safe_mode=True, max_workers=1,
                 monotonic_scoring=False, roster_path=""):
        self.dt = float(dt)
        self.sim_duration = float(sim_duration)
        self.timeout = float(timeout)
        if not self.timeout > 0:
            raise ValueError("제한시간(timeout)은 0보다 커야 합니다.")
        if plant_mode not in VALID_PLANT_MODES:
            raise ValueError(f"지원하지 않는 플랜트 모드입니다: {plant_mode!r}")
        self.plant_mode = plant_mode
        self.memory_limit_mb = int(memory_limit_mb)
        self.safe_mode = bool(safe_mode)
        self.max_workers = max(1, int(max_workers))
        self.monotonic_scoring = bool(monotonic_scoring)
        self.roster_path = str(roster_path or "").strip()
        self.plant = InvertedPendulumPlant()

    def config(self):
        """작업 프로세스에서 같은 엔진을 다시 만들기 위한 설정값."""
        return {
            "dt": self.dt,
            "sim_duration": self.sim_duration,
            "timeout": self.timeout,
            "memory_limit_mb": self.memory_limit_mb,
            "plant_mode": self.plant_mode,
            "safe_mode": self.safe_mode,
            "monotonic_scoring": self.monotonic_scoring,
            "roster_path": self.roster_path,
        }

    # -----------------------------------------------------------------
    # 파일 탐색
    # -----------------------------------------------------------------
    @classmethod
    def is_excluded_file(cls, filename):
        lower = filename.lower()
        return any(lower.startswith(p.lower()) for p in cls.EXCLUDED_PREFIXES)

    @classmethod
    def _is_target(cls, filename):
        return filename.endswith(".py") and not filename.startswith("__") and not cls.is_excluded_file(filename)

    @classmethod
    def scan_python_files(cls, folder, recursive=False):
        """지정 폴더에서 시뮬레이션 대상 파이썬(.py / .py.py) 파일 목록 반환"""
        if not folder or not os.path.isdir(folder):
            return []

        internal = {os.path.normcase(os.path.join(PROJECT_DIR, d)) for d in _INTERNAL_DIRS}
        found = []
        if recursive:
            for root_dir, dir_names, files in os.walk(folder):
                dir_names[:] = sorted(
                    d for d in dir_names
                    if d != "__pycache__" and not d.startswith(".")
                    and os.path.normcase(os.path.abspath(os.path.join(root_dir, d))) not in internal
                    and not os.path.isfile(os.path.join(root_dir, d, "pyvenv.cfg"))
                )
                found += [os.path.join(root_dir, f) for f in files if cls._is_target(f)]
        else:
            for fname in os.listdir(folder):
                fpath = os.path.join(folder, fname)
                if os.path.isfile(fpath) and cls._is_target(fname):
                    found.append(fpath)
        return sorted(found)

    # -----------------------------------------------------------------
    # 지표 · 점수
    # -----------------------------------------------------------------
    @staticmethod
    def assign_letter_grade(total_score):
        if total_score >= 95.0:
            return "A+"
        if total_score >= 90.0:
            return "A0"
        if total_score >= 85.0:
            return "B+"
        if total_score >= 80.0:
            return "B0"
        if total_score >= 70.0:
            return "C+"
        if total_score >= 60.0:
            return "C0"
        return "F"

    def evaluate_metrics(self, t_arr, x_arr, xref_arr, theta_deg_arr, u_arr, failed_reason, settle_start_t=0.0):
        t_arr = np.asarray(t_arr, dtype=float)
        x_arr = np.asarray(x_arr, dtype=float)
        xref_arr = np.asarray(xref_arr, dtype=float)
        theta_deg_arr = np.asarray(theta_deg_arr, dtype=float)
        u_arr = np.asarray(u_arr, dtype=float)

        if len(t_arr) == 0:
            return {
                "passed": False,
                "failed_reason": failed_reason or "데이터 없음",
                "Ts": float("inf"),
                "max_theta_deg": 0.0,
                "max_x": 0.0,
                "ss_err_x": float("inf"),
                "ss_err_theta": float("inf"),
                "energy": 0.0,
            }

        max_abs_theta = float(np.max(np.abs(theta_deg_arr)))
        max_abs_x = float(np.max(np.abs(x_arr)))
        ss_err_x = float(abs(x_arr[-1] - xref_arr[-1]))
        ss_err_theta = float(abs(theta_deg_arr[-1]))
        ctrl_energy = float(np.sum(u_arr**2) * self.dt)

        settled_mask = (np.abs(theta_deg_arr) <= 1.0) & (np.abs(x_arr - xref_arr) <= 0.02)
        unsettled_indices = np.where(~settled_mask)[0]
        if len(unsettled_indices) == 0:
            ts = 0.0
        elif unsettled_indices[-1] == len(t_arr) - 1:
            ts = float("inf")
        else:
            ts = max(0.0, float(t_arr[unsettled_indices[-1]]) - settle_start_t)

        passed = failed_reason is None and ts <= 6.5 and ss_err_x <= 0.03 and ss_err_theta <= 1.5

        return {
            "passed": passed,
            "failed_reason": failed_reason,
            "Ts": ts,
            "max_theta_deg": max_abs_theta,
            "max_x": max_abs_x,
            "ss_err_x": ss_err_x,
            "ss_err_theta": ss_err_theta,
            "energy": ctrl_energy,
        }

    @staticmethod
    def score_scenario(m, max_pts, monotonic_scoring=False):
        if m["failed_reason"] is not None:
            return 0.0
        pts = max_pts * 0.40
        ts = m["Ts"]

        if ts <= 3.0:
            pts += max_pts * 0.40
        elif ts <= 5.0:
            pts += max_pts * 0.40 * (0.60 + 0.40 * (5.0 - ts) / 2.0)
        elif ts <= 7.0:
            pts += max_pts * 0.40 * (0.25 + 0.35 * (7.0 - ts) / 2.0)
        elif ts <= 8.0:
            pts += max_pts * 0.40 * (0.10 + 0.15 * (8.0 - ts) / 1.0)
        elif m["ss_err_theta"] <= 2.0 and m["ss_err_x"] <= 0.10:
            cap = 0.08 if monotonic_scoring else 0.15
            pts += max_pts * 0.40 * (cap * (0.10 - m["ss_err_x"]) / 0.10)

        if m["ss_err_x"] <= 0.02 and m["max_theta_deg"] <= 20.0:
            pts += max_pts * 0.20
        elif m["ss_err_x"] <= 0.05:
            pts += max_pts * 0.10
        elif m["ss_err_x"] <= 0.10 and m["ss_err_theta"] <= 2.0:
            pts += max_pts * 0.05
        return round(pts, 1)

    def run_scenarios(self, adapter, invert_sign=False, on_phase=None):
        """adapter(reset/compute)를 3대 시나리오로 시뮬레이션. 호출한 프로세스에서 실행됩니다."""
        metrics_dict = {}
        scores_dict = {}
        trajectories = {}
        steps = max(1, int(round(self.sim_duration / self.dt)))

        for scen in self.SCENARIOS:
            if on_phase is not None:
                on_phase(f"{scen['key']} 시뮬레이션" + (" (부호 보정)" if invert_sign else ""))

            t = 0.0
            state = np.array([0.0, 0.0, np.deg2rad(scen["theta0_deg"]), 0.0], dtype=float)
            x_ref_val = scen["x_ref"]
            dist_at_2s = scen["dist_at_2s"]

            t_list, x_list, xref_list, th_list, th_dot_list, u_list = [], [], [], [], [], []
            fail_msg = None
            error_kind = None
            error_trace = ""

            adapter.reset()

            for _ in range(steps):
                t_list.append(t)
                x_list.append(state[0])
                xref_list.append(x_ref_val)
                th_list.append(np.rad2deg(state[2]))
                th_dot_list.append(np.rad2deg(state[3]))

                u_dist = 12.0 if (dist_at_2s and 2.0 <= t <= 2.1) else 0.0
                state_in = state.copy()
                if invert_sign:
                    state_in[2] = -state_in[2]
                    state_in[3] = -state_in[3]

                try:
                    u_raw = adapter.compute(t, state_in, x_ref_val, self.dt)
                    if not np.isfinite(u_raw):
                        fail_msg, error_kind = "NaN/Inf 출력", "invalid_output"
                        u_list.append(0.0)
                        break
                except Exception as e:
                    fail_msg = f"런타임오류({type(e).__name__})"
                    error_kind, error_trace = "exception", traceback.format_exc()
                    u_list.append(0.0)
                    break

                state, u_sat = self.plant.step_rk4(state, u_raw, u_dist, self.dt)
                u_list.append(u_sat)
                t += self.dt

                if abs(state[2]) > self.plant.fail_angle:
                    fail_msg = f"진자전도({t:.2f}s)"
                    break
                if abs(state[0]) > self.plant.x_max:
                    fail_msg = f"트랙이탈({t:.2f}s)"
                    break

            m = self.evaluate_metrics(
                t_list, x_list, xref_list, th_list, u_list, fail_msg, scen["settle_base"]
            )
            m["error_kind"] = error_kind
            m["error_trace"] = error_trace
            sc = self.score_scenario(
                m, scen["max_pts"],
                monotonic_scoring=self.monotonic_scoring,
            )
            key = scen["key"]
            metrics_dict[key] = m
            scores_dict[key] = sc
            trajectories[key] = {
                "t": np.asarray(t_list, dtype=float),
                "x": np.asarray(x_list, dtype=float),
                "xref": np.asarray(xref_list, dtype=float),
                "theta_deg": np.asarray(th_list, dtype=float),
                "theta_dot_deg": np.asarray(th_dot_list, dtype=float),
                "u": np.asarray(u_list, dtype=float),
                "x_ref_val": x_ref_val,
                "dist_at_2s": dist_at_2s,
            }

        total_score = round(sum(scores_dict.values()), 1)
        return metrics_dict, scores_dict, trajectories, total_score

    def compute_pm_wgc(self, tf_info):
        if tf_info is None:
            return "-", "-"
        try:
            _, _, num_2nd, den_2nd = self.plant.get_pendulum_tf_polys()
            w = np.logspace(-1, 2.7, 1500)
            s = 1j * w
            G_jw = np.polyval(num_2nd, s) / np.polyval(den_2nd, s)
            C_jw = np.polyval(tf_info["b_th"], s) / np.polyval(tf_info["a_th"], s)
            L_jw = C_jw * G_jw
            mag_db = 20.0 * np.log10(np.abs(L_jw))
            pha_deg = np.rad2deg(np.unwrap(np.angle(L_jw)))
            gc_idx = int(np.argmin(np.abs(mag_db)))
            return f"{float(w[gc_idx]):.2f}", f"{float(180.0 + pha_deg[gc_idx]):.1f}°"
        except Exception:
            return "-", "-"

    # -----------------------------------------------------------------
    # 레코드 생성
    # -----------------------------------------------------------------
    @staticmethod
    def _paths(fpath, root_folder):
        fname = os.path.basename(fpath)
        rel_path = os.path.relpath(fpath, root_folder) if root_folder else fname
        return fname, rel_path

    def failure_record(self, idx, fpath, root_folder, status, remarks, ctrl_type,
                       detail="", student_id="", student_name=""):
        """시뮬레이션을 끝내지 못한 파일(TIMEOUT / ERROR)의 레코드."""
        fname, rel_path = self._paths(fpath, root_folder)
        parsed_id, parsed_name = parse_student_meta_from_filename(fname)
        rec = {
            "no": idx,
            "filename": fname,
            "rel_path": rel_path,
            "filepath": fpath,
            "status": status,
            "student_id": student_id or parsed_id or "로드오류",
            "student_name": student_name or parsed_name,
            "ctrl_type": ctrl_type,
            "invert_sign": False,
            "avg_energy": 0.0, "w_gc": "-", "pm_deg": "-",
            "total_score": 0.0,
            "grade": "F",
            "remarks": remarks,
            "reasons": [remarks],
            "metrics": {},
            "scores": {},
            "trajectories": {},
            "tf_info": None,
            "error_detail": detail,
            "output": "",
            "duration_s": 0.0,
            "plant_params": self.plant.to_params_dict(),
            "plant_token": "",
            "token_warning": "",
        }
        for n in (1, 2, 3):
            rec.update({f"s{n}_score": 0.0, f"s{n}_ts": "-", f"s{n}_max_th": "-", f"s{n}_ss_err": "-"})
        return rec

    def evaluate_loaded(self, adapter, allow_sign_rescue=True, on_phase=None, force_invert=False):
        """로드된 adapter 를 채점. 필요하면 부호 반전 구제 채점까지 수행.

        force_invert=True 는 사용자가 부호 반전을 직접 지정한 경우입니다.
        """
        metrics, scores, trajectories, total = self.run_scenarios(adapter, force_invert, on_phase)
        used_invert = force_invert

        if total < 50.0 and allow_sign_rescue and not force_invert:
            m_inv, s_inv, traj_inv, tot_inv = self.run_scenarios(adapter, True, on_phase)
            if tot_inv > total:
                metrics, scores, trajectories, total = m_inv, s_inv, traj_inv, tot_inv
                used_invert = True
        return metrics, scores, trajectories, total, used_invert

    def build_record(self, idx, fpath, root_folder, student_id, student_name, ctrl_type,
                     result, tf_info=None, plant_token="", token_warning=""):
        metrics, scores, trajectories, total, used_invert = result
        fname, rel_path = self._paths(fpath, root_folder)
        judgement = verdict.judge(total, metrics, used_invert)
        w_gc, pm = self.compute_pm_wgc(tf_info)
        remarks = judgement.remarks
        status = judgement.status
        reasons = list(judgement.reasons)
        if token_warning:
            remarks = f"{remarks} | ⚠️ {token_warning}"
            if "명단 학번·성명 불일치" in token_warning and status == verdict.PASS:
                status = verdict.WARN
                reasons.append(token_warning)

        rec = {
            "no": idx,
            "filename": fname,
            "rel_path": rel_path,
            "filepath": fpath,
            "status": status,
            "student_id": student_id,
            "student_name": student_name,
            "ctrl_type": ctrl_type,
            "invert_sign": used_invert,
            "avg_energy": round(sum(metrics[k]["energy"] for k in verdict.SCENARIO_KEYS) / 3.0, 1),
            "w_gc": w_gc,
            "pm_deg": pm,
            "total_score": total,
            "grade": self.assign_letter_grade(total),
            "remarks": remarks,
            "reasons": reasons,
            "metrics": metrics,
            "scores": scores,
            "trajectories": trajectories,
            "tf_info": tf_info,
            "error_detail": "\n".join(
                f"[{k}] {m['error_trace']}" for k, m in metrics.items() if m.get("error_trace")
            ),
            "output": "",
            "duration_s": 0.0,
            "plant_params": self.plant.to_params_dict(),
            "plant_token": plant_token,
            "token_warning": token_warning,
        }
        for n, key in enumerate(verdict.SCENARIO_KEYS, 1):
            m = metrics[key]
            rec.update({
                f"s{n}_score": scores[key],
                f"s{n}_ts": f"{m['Ts']:.2f}" if np.isfinite(m["Ts"]) else "Inf",
                f"s{n}_max_th": f"{m['max_theta_deg']:.1f}°",
                f"s{n}_ss_err": f"{m['ss_err_x']:.4f}",
            })
        return rec

    def evaluate_file_in_process(self, idx, fpath, root_folder, allow_sign_rescue=True,
                                 suppress_plots=True, on_phase=None, on_meta=None, force_invert=False):
        """단일 파일 로드·채점. 학생 코드가 현재 프로세스에서 실행되므로 작업 프로세스 전용."""
        adapter = StudentControllerAdapter()
        meta = ("", "")
        audit_guard = None
        try:
            if self.safe_mode:
                if on_phase is not None:
                    on_phase("보안 검사")
                violations = security.inspect_file_safety(fpath)
                if violations:
                    raise security.SecurityViolationError("; ".join(violations[:3]))
                audit_guard = security.RuntimeAuditGuard()
                audit_guard.enable()
            if on_phase is not None:
                on_phase("파일 로드")
            adapter.load_from_file(fpath, suppress_plots=suppress_plots)
            meta = (adapter.student_id, adapter.student_name)
            if on_meta is not None:
                on_meta(*meta)
            roster_warn = ""
            effective_fn_sid = adapter.filename_student_id
            if self.roster_path:
                roster_data = roster.load_roster_csv(self.roster_path)
                resolved_sid, roster_warn = roster.verify_against_roster(
                    roster_data,
                    code_student_id=adapter.student_id,
                    student_name=adapter.student_name,
                    filename_student_id=adapter.filename_student_id,
                )
                if resolved_sid:
                    effective_fn_sid = resolved_sid

            params, token_warning = resolve_plant_params(
                self.plant_mode,
                filename_student_id=effective_fn_sid,
                code_student_id=adapter.student_id,
                plant_token=adapter.plant_token,
            )
            if roster_warn:
                token_warning = f"{roster_warn}, {token_warning}" if token_warning else roster_warn
            orig_plant = self.plant
            self.plant = InvertedPendulumPlant.from_params(params)
            try:
                result = self.evaluate_loaded(adapter, allow_sign_rescue, on_phase, force_invert)
                if on_phase is not None:
                    on_phase("전달함수 추출")
                tf_info = adapter.extract_student_classical_tf()
                return self.build_record(
                    idx, fpath, root_folder, adapter.student_id, adapter.student_name,
                    adapter.controller_type, result, tf_info,
                    plant_token=adapter.plant_token, token_warning=token_warning,
                )
            finally:
                self.plant = orig_plant
                if audit_guard is not None:
                    audit_guard.disable()
        except security.SecurityViolationError as e:
            if audit_guard is not None:
                audit_guard.disable()
            return self.failure_record(
                idx, fpath, root_folder, verdict.ERROR,
                f"보안 차단: {str(e)[:60]}", "보안 정책 위반",
                detail=str(e), student_id=meta[0], student_name=meta[1],
            )
        except BaseException as e:  # sys.exit() · KeyboardInterrupt 도 해당 파일의 ERROR
            if audit_guard is not None:
                audit_guard.disable()
            return self.failure_record(
                idx, fpath, root_folder, verdict.ERROR,
                f"오류: {type(e).__name__} ({str(e)[:40]})", "로드/문법 오류",
                detail=traceback.format_exc(), student_id=meta[0], student_name=meta[1],
            )

    # -----------------------------------------------------------------
    # 공개 실행 API (프로세스 격리)
    # -----------------------------------------------------------------
    def evaluate_file(self, idx, fpath, root_folder, allow_sign_rescue=True, suppress_plots=True,
                      on_wait=None, cancel=None, force_invert=False):
        """단일 제어기 파일을 격리 프로세스에서 채점. 취소되면 None."""
        from .runner import IsolatedRunner
        with IsolatedRunner(self, suppress_plots=suppress_plots, prewarm=False) as runner:
            return runner.evaluate(
                idx, fpath, root_folder, allow_sign_rescue,
                on_wait=on_wait, cancel=cancel, force_invert=force_invert,
            )

    def run_folder(self, folder, recursive=False, allow_sign_rescue=True, suppress_plots=True,
                   progress_cb=None, record_cb=None, cancel=None, on_wait=None,
                   files=None, logger=None):
        """지정 폴더 내 모든 제어기 파일을 일괄 시뮬레이션. 파일 하나가 실패해도 계속합니다."""
        from .runner import IsolatedRunner
        if files is None:
            files = self.scan_python_files(folder, recursive=recursive)
        records = []
        total = len(files)
        started = time.monotonic()
        if logger is not None:
            logger.write(
                f"START folder={folder!r} files={total} timeout={self.timeout:g}s "
                f"duration={self.sim_duration:g}s "
                f"sign_rescue={allow_sign_rescue}"
            )
        if self.max_workers > 1 and total > 1:
            done_count = 0
            results_map = {}

            def _eval_one(item_idx, item_path):
                if cancel is not None and cancel.is_set():
                    return None
                with IsolatedRunner(self, suppress_plots=suppress_plots, prewarm=False) as runner:
                    return runner.evaluate(
                        item_idx, item_path, folder, allow_sign_rescue,
                        on_wait=on_wait, cancel=cancel, more=False,
                    )

            with ThreadPoolExecutor(max_workers=min(self.max_workers, total)) as pool:
                future_map = {
                    pool.submit(_eval_one, idx, fpath): (idx, fpath)
                    for idx, fpath in enumerate(files, 1)
                }
                for fut in as_completed(future_map):
                    idx, fpath = future_map[fut]
                    rec = fut.result()
                    if rec is None:
                        continue
                    done_count += 1
                    results_map[idx] = rec
                    if progress_cb is not None:
                        progress_cb(done_count, total, fpath)
                    if logger is not None:
                        logger.record(rec)
                    if record_cb is not None:
                        record_cb(rec)
            records = [results_map[i] for i in sorted(results_map)]
        else:
            with IsolatedRunner(self, suppress_plots=suppress_plots) as runner:
                for idx, fpath in enumerate(files, 1):
                    if cancel is not None and cancel.is_set():
                        break
                    if progress_cb is not None:
                        progress_cb(idx, total, fpath)
                    rec = runner.evaluate(
                        idx, fpath, folder, allow_sign_rescue,
                        on_wait=on_wait, cancel=cancel, more=idx < total,
                    )
                    if rec is None:
                        break
                    records.append(rec)
                    if logger is not None:
                        logger.record(rec)
                    if record_cb is not None:
                        record_cb(rec)

        # 배치 내 동일 학번·상이 성명(학번 도용/중복) 자동 탐지
        roster.detect_duplicate_id_different_names(records)

        if logger is not None:
            cancelled = f" CANCELLED({len(records)}/{total})" if len(records) < total else ""
            logger.write(
                f"END{cancelled} elapsed={time.monotonic() - started:.1f}s {verdict.format_counts(records)}"
            )
        return records

    @staticmethod
    def save_csv(records, filepath):
        """일괄 시뮬레이션 결과를 UTF-8 BOM CSV 파일로 저장"""
        reporting.write_csv(records, filepath)
