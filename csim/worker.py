"""작업 프로세스 본체. 부모와 Pipe 메시지로 통신합니다.

  ("evaluate", 설정, 인자)  → ("phase", 문자열) / ("meta", 학번, 성명) ... ("result", record)
  ("load", path, suppress) → ("ok", {...}) 이후 ("reset",) / ("compute", ...) / ("tf",) 반복
"""
import io
import os
import sys
import traceback

OUTPUT_LIMIT = 4000


class _BoundedOutput(io.TextIOBase):
    """학생 코드의 print 를 콘솔 대신 버퍼에 (앞부분 OUTPUT_LIMIT 자만) 모읍니다."""

    encoding = "utf-8"

    def __init__(self):
        self.parts = []
        self.size = 0

    def writable(self):
        return True

    def write(self, text):
        text = str(text)
        if self.size < OUTPUT_LIMIT:
            self.parts.append(text[:OUTPUT_LIMIT - self.size])
            self.size += len(self.parts[-1])
        return len(text)

    def getvalue(self):
        return "".join(self.parts)


def _setup_plotting(suppress_plots):
    backend = "Agg" if suppress_plots else "TkAgg"
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].switch_backend(backend)
    else:
        os.environ["MPLBACKEND"] = backend


def main(conn, suppress_plots=True):
    if hasattr(os, "setsid"):
        try:
            os.setsid()
        except OSError:
            pass
    try:
        _setup_plotting(suppress_plots)
        from .engine import BatchSimulationEngine  # numpy 등은 제한시간 시작 전에 미리 로드
        output = _BoundedOutput()
        sys.stdout = sys.stderr = output
        conn.send(("ready",))
        message = conn.recv()
        if message[0] == "evaluate":
            _evaluate(conn, BatchSimulationEngine, output, suppress_plots, *message[1:])
        else:
            _session(conn, message)
    except (EOFError, KeyboardInterrupt):
        pass


def _evaluate(conn, engine_cls, output, suppress_plots, config, job):
    engine = engine_cls(**config)
    rec = engine.evaluate_file_in_process(
        suppress_plots=suppress_plots,
        on_phase=lambda name: conn.send(("phase", name)),
        on_meta=lambda sid, name: conn.send(("meta", sid, name)),
        **job,
    )
    rec["output"] = output.getvalue()
    conn.send(("result", rec))


def _plain_tf(tf_info):
    """학생 객체가 섞이지 않도록 numpy 배열 · float · str 로만 변환."""
    if tf_info is None:
        return None
    import numpy as np
    out = {k: np.asarray(tf_info[k], dtype=float) for k in ("b_th", "a_th", "b_th_unit", "b_x", "a_x")}
    out["K_theta"] = float(tf_info["K_theta"])
    out["title"] = str(tf_info["title"])
    return out


def _session(conn, message):
    """개별 실행(실시간 시뮬레이션)용: 로드한 제어기를 유지하며 요청마다 응답."""
    from .adapter import StudentControllerAdapter
    adapter = StudentControllerAdapter()
    while True:
        command, args = message[0], message[1:]
        try:
            if command == "load":
                adapter.load_from_file(args[0], suppress_plots=args[1])
                value = {
                    "student_id": adapter.student_id,
                    "student_name": adapter.student_name,
                    "controller_type": adapter.controller_type,
                    "filename_student_id": adapter.filename_student_id,
                    "plant_token": adapter.plant_token,
                }
            elif command == "reset":
                adapter.reset()
                value = None
            elif command == "compute":
                value = adapter.compute(*args)
            elif command == "tf":
                value = _plain_tf(adapter.extract_student_classical_tf())
            else:
                raise ValueError(f"알 수 없는 명령: {command}")
            conn.send(("ok", value))
        except BaseException as e:
            conn.send(("error", type(e).__name__, str(e)[:500], traceback.format_exc()))
        message = conn.recv()
