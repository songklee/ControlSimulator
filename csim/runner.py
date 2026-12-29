"""격리 실행기. 일괄 실행(IsolatedRunner)과 개별 실행(RemoteStudentController)이 같은 안전 정책을 씁니다."""
import os
import time
import traceback

from . import verdict
from .engine import DEFAULT_MEMORY_MB, DEFAULT_TIMEOUT
from .isolation import Cancelled, Worker, WorkerCrashed, WorkerTimeout

STEP_TIMEOUT = 2.0   # 개별 실행에서 제어 입력 1회 계산의 상한(초)


class IsolatedRunner:
    """제어기 파일마다 새 프로세스를 만들고, 제한시간이 지나면 프로세스 트리를 종료합니다.

    prewarm=True 이면 다음 파일용 프로세스를 미리 띄워 기동 시간을 겹칩니다(프로세스는 재사용하지 않음).
    """

    def __init__(self, engine, suppress_plots=True, prewarm=True):
        self.engine = engine
        self.suppress_plots = bool(suppress_plots)
        self.prewarm = prewarm
        self._spare = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._spare is not None:
            self._spare.close()
            self._spare = None

    def _new_worker(self):
        return Worker(self.suppress_plots, self.engine.memory_limit_mb)

    def evaluate(self, idx, fpath, root_folder, allow_sign_rescue=True,
                 on_wait=None, cancel=None, more=False, force_invert=False):
        """파일 1개를 채점해 record 를 반환. 사용자가 취소하면 None. 예외를 던지지 않습니다."""
        engine = self.engine
        phase = "프로세스 시작"
        meta = ("", "")
        worker = None
        started = time.monotonic()

        def failed(status, remarks, ctrl_type, detail=""):
            return engine.failure_record(
                idx, fpath, root_folder, status, remarks, ctrl_type,
                detail=detail, student_id=meta[0], student_name=meta[1],
            )

        try:
            worker, self._spare = self._spare or self._new_worker(), None
            if more and self.prewarm:
                self._spare = self._new_worker()
            worker.wait_ready(on_wait, cancel)

            started = time.monotonic()
            deadline = started + engine.timeout
            worker.send((
                "evaluate", engine.config(),
                {"idx": idx, "fpath": fpath, "root_folder": root_folder,
                 "allow_sign_rescue": allow_sign_rescue, "force_invert": force_invert},
            ))
            while True:
                msg = worker.recv(max(0.0, deadline - time.monotonic()), on_wait, cancel)
                if msg[0] == "phase":
                    phase = str(msg[1])
                elif msg[0] == "meta":
                    meta = (str(msg[1]), str(msg[2]))
                elif msg[0] == "result":
                    rec = msg[1]
                    break
                else:
                    raise ValueError(f"알 수 없는 응답: {msg[0]!r}")
        except Cancelled:
            return None
        except WorkerTimeout:
            limit = "프로세스 시작 제한" if phase == "프로세스 시작" else f"제한시간 {engine.timeout:g}초"
            rec = failed(
                verdict.ERROR if phase == "프로세스 시작" else verdict.TIMEOUT,
                f"{limit} 초과 (단계: {phase})", "제한시간 초과",
            )
        except WorkerCrashed as e:
            rec = failed(verdict.ERROR, f"오류: {e} (단계: {phase})", "프로세스 비정상 종료")
        except Exception as e:
            rec = failed(
                verdict.ERROR, f"시스템 오류: {type(e).__name__} ({str(e)[:40]})", "시스템 오류",
                detail=traceback.format_exc(),
            )
        finally:
            if worker is not None:
                worker.close()

        rec["duration_s"] = round(time.monotonic() - started, 3)
        return rec


class ControllerError(Exception):
    """개별 실행 중 제어기 코드에서 발생한 예외 (판정 ERROR)."""

    def __init__(self, type_name, message, trace=""):
        super().__init__(f"{type_name}: {message}")
        self.type_name = type_name
        self.trace = trace
        self.status = verdict.ERROR


class ControllerTimeout(ControllerError):
    """개별 실행 중 제한시간 초과 (판정 TIMEOUT)."""

    def __init__(self, message):
        super().__init__("TIMEOUT", message)
        self.status = verdict.TIMEOUT


class RemoteStudentController:
    """StudentControllerAdapter 와 같은 인터페이스를 가진 격리 프로세스 대리 객체.

    - 로드/초기화/선도 추출: 호출당 timeout 초
    - compute: 1회당 step_timeout 초, reset 이후 누적 대기 timeout 초
    제한을 넘으면 프로세스를 종료하고 ControllerTimeout 을 던집니다.
    """

    def __init__(self, timeout=DEFAULT_TIMEOUT, step_timeout=STEP_TIMEOUT, memory_limit_mb=DEFAULT_MEMORY_MB):
        self.timeout = float(timeout)
        self.step_timeout = float(step_timeout)
        self.memory_limit_mb = memory_limit_mb
        self._worker = None
        self._used = 0.0
        self.on_wait = None
        self._clear_meta()

    def _clear_meta(self):
        self.filepath = None
        self.student_id = "미지정"
        self.student_name = "미지정"
        self.controller_type = "미지정"
        self.filename_student_id = ""
        self.plant_token = ""
        self.is_loaded = False

    @property
    def worker_pid(self):
        return self._worker.pid if self._worker else None

    def close(self):
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        self._clear_meta()

    def _call(self, message, timeout):
        if self._worker is None:
            raise ControllerError("RuntimeError", "로드된 제어기가 없습니다. 파일을 다시 불러오세요.")
        try:
            self._worker.send(message)
            reply = self._worker.recv(timeout, self.on_wait)
        except WorkerTimeout:
            self.close()
            raise ControllerTimeout(f"제어기 응답이 제한시간 {timeout:.3g}초를 넘었습니다.") from None
        except WorkerCrashed as e:
            self.close()
            raise ControllerError("WorkerCrashed", str(e)) from None
        if reply[0] == "error":
            raise ControllerError(*reply[1:])
        return reply[1]

    def load_from_file(self, filepath, suppress_plots=True):
        self.close()
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"지정된 파일을 찾을 수 없습니다: {filepath}")
        worker = Worker(suppress_plots, self.memory_limit_mb)
        try:
            worker.wait_ready(self.on_wait)
        except BaseException:
            worker.close()
            raise
        self._worker = worker
        try:
            meta = self._call(("load", os.path.abspath(filepath), suppress_plots), self.timeout)
        except BaseException:
            self.close()
            raise
        self.filepath = filepath
        self.student_id = meta["student_id"]
        self.student_name = meta["student_name"]
        self.controller_type = meta["controller_type"]
        self.filename_student_id = meta.get("filename_student_id", "")
        self.plant_token = meta.get("plant_token", "")
        self.is_loaded = True
        self._used = 0.0

    def reset(self):
        if not self.is_loaded:
            return
        self._used = 0.0
        self._call(("reset",), self.timeout)

    def compute(self, t, state, x_ref, dt):
        if not self.is_loaded:
            raise ControllerError("RuntimeError", "로드된 제어기가 없습니다.")
        remaining = self.timeout - self._used
        if remaining <= 0:
            self.close()
            raise ControllerTimeout(f"누적 계산 시간이 제한시간 {self.timeout:g}초를 넘었습니다.")
        started = time.monotonic()
        value = self._call(("compute", t, state, x_ref, dt), min(self.step_timeout, remaining))
        self._used += time.monotonic() - started
        return value

    def extract_student_classical_tf(self):
        if not self.is_loaded:
            return None
        return self._call(("tf",), self.timeout)
