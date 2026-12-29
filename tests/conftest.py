"""테스트 공통 설정과 시험용 제어기 코드."""
import multiprocessing
import os
import sys
import textwrap
import time

import pytest

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

from csim.engine import BatchSimulationEngine  # noqa: E402

# u = -K·[x-x_ref, x_dot, theta, theta_dot]
GOOD_K = "K = [-14.1421, -13.1950, -64.5512, -11.3324]\n"
# 각도 부호만 반대 → 구제 채점으로 100점, 판정은 WARN
INVERTED_K = "K = [-14.1421, -13.1950, 64.5512, 11.3324]\n"
ZERO_K = "K = [0.0, 0.0, 0.0, 0.0]\n"

_BASE = """
import numpy as np
STUDENT_ID = "{sid}"
STUDENT_NAME = "{name}"
_K = np.array([-14.1421, -13.1950, -64.5512, -11.3324])
def good(state, x_ref):
    return float(-_K @ np.array([state[0] - x_ref, state[1], state[2], state[3]]))
"""


def source(body="", sid="20990001", name="시험"):
    return _BASE.format(sid=sid, name=name) + textwrap.dedent(body)


NORMAL = source("""
class StudentController:
    def reset(self): pass
    def compute_control(self, t, state, x_ref, dt):
        return good(state, x_ref)
""")

# S3(외란)에서만 실패 → 총점 70 → WARN
SCORE_70 = source("""
class StudentController:
    def reset(self):
        self.in_s3 = False
    def compute_control(self, t, state, x_ref, dt):
        if t == 0.0:
            self.in_s3 = state[2] == 0.0 and x_ref == 0.0
        if self.in_s3 and t >= 2.0:
            return 20.0
        return good(state, x_ref)
""")

RAISES_IN_COMPUTE = source("""
def compute_control(t, state, x_ref, dt):
    if t > 0.5:
        raise ZeroDivisionError("boom")
    return good(state, x_ref)
""")

RAISES_ONLY_IN_S3 = source("""
in_s3 = False
def compute_control(t, state, x_ref, dt):
    global in_s3
    if t == 0.0:
        in_s3 = state[2] == 0.0 and x_ref == 0.0
    if in_s3 and t >= 2.0:
        raise ZeroDivisionError("boom")
    return good(state, x_ref)
""")

NAN_OUTPUT = source("""
def compute_control(t, state, x_ref, dt):
    return float("nan")
""")

HANG = {
    "hang_import": source("""
    while True:
        pass
    """),
    "hang_init": source("""
    class StudentController:
        def __init__(self):
            while True:
                pass
    """),
    "hang_reset": source("""
    class StudentController:
        def reset(self):
            if getattr(self, "ready", False):
                while True:
                    pass
            self.ready = True
        def compute_control(self, t, state, x_ref, dt):
            return 0.0
    """),
    "hang_compute": source("""
    def compute_control(t, state, x_ref, dt):
        while True:
            pass
    """),
    "slow_compute": source("""
    import time
    def compute_control(t, state, x_ref, dt):
        time.sleep(0.05)
        return good(state, x_ref)
    """),
    "heavy_c_loop": source("""
    def compute_control(t, state, x_ref, dt):
        return float(sum(range(10**13)))
    """),
    "swallow_everything": source("""
    def compute_control(t, state, x_ref, dt):
        while True:
            try:
                while True:
                    pass
            except BaseException:
                pass
    """),
}

ERRORS = {
    "raise_import": source("raise RuntimeError('import boom')\n"),
    "syntax_error": "def broken(:\n",
    "sys_exit": source("import sys\nsys.exit(0)\n"),
    "os_exit": source("import os\nos._exit(3)\n"),
    "abort": source("import os\nos.abort()\n"),
    "no_controller": "x = 1\n",
    "recursion": source("""
    def compute_control(t, state, x_ref, dt):
        return compute_control(t, state, x_ref, dt)
    """),
    "wants_input": source("name = input('이름: ')\n"),
}


def spawner(pid_file, then_hang):
    """자식 프로세스를 띄우는 제어기."""
    tail = "    while True:\n        pass\n" if then_hang else "    return good(state, x_ref)\n"
    return source(f"""
import subprocess, sys, pathlib
_child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
pathlib.Path({str(pid_file)!r}).write_text(str(_child.pid))
def compute_control(t, state, x_ref, dt):
""") + tail


def pid_alive(pid):
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(handle, ctypes.byref(code))
        k32.CloseHandle(handle)
        return code.value == 259
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_dead(pid, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not pid_alive(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def make(tmp_path):
    """tmp_path 에 제어기 파일을 만들고 경로를 반환."""
    def _make(filename, code):
        path = tmp_path / filename
        path.write_text(code, encoding="utf-8")
        return str(path)
    return _make


@pytest.fixture
def engine():
    return BatchSimulationEngine(timeout=60.0)


@pytest.fixture
def fast_engine():
    return BatchSimulationEngine(timeout=3.0)


@pytest.fixture(autouse=True)
def no_leftover_workers():
    """모든 테스트 뒤에 작업 프로세스가 남아 있으면 실패."""
    yield
    assert multiprocessing.active_children() == []
