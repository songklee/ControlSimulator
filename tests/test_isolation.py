"""정상 · 무한루프 · 시간 초과 · 예외 제어기의 격리 실행과 프로세스/자원 정리."""
import os
import subprocess
import sys
import threading
import time

import pytest

import conftest as c
from csim import verdict
from csim.engine import BatchSimulationEngine
from csim.runner import IsolatedRunner


@pytest.mark.parametrize("code,expected", [
    (c.NORMAL, verdict.PASS),
    (c.source(c.GOOD_K), verdict.PASS),
    (c.source(c.INVERTED_K), verdict.WARN),
    (c.SCORE_70, verdict.WARN),
    (c.source(c.ZERO_K), verdict.FAIL),
    (c.NAN_OUTPUT, verdict.FAIL),
    (c.RAISES_IN_COMPUTE, verdict.ERROR),
], ids=["class", "gain_K", "inverted_sign", "score_70", "falls", "nan", "raises"])
def test_completed_controllers(engine, make, tmp_path, code, expected):
    rec = engine.evaluate_file(1, make("20990001_시험_x.py", code), str(tmp_path))
    assert rec["status"] == expected, rec["remarks"]
    assert rec["trajectories"]


def test_exception_in_one_scenario_is_error(engine, make, tmp_path):
    rec = engine.evaluate_file(1, make("a.py", c.RAISES_ONLY_IN_S3), str(tmp_path))
    assert rec["total_score"] == 70.0
    assert rec["status"] == verdict.ERROR
    assert "ZeroDivisionError" in rec["error_detail"]


@pytest.mark.parametrize("name", list(c.HANG))
def test_timeout(fast_engine, make, tmp_path, name):
    started = time.monotonic()
    rec = fast_engine.evaluate_file(1, make(f"20990001_무한_{name}.py", c.HANG[name]), str(tmp_path))
    elapsed = time.monotonic() - started
    assert rec["status"] == verdict.TIMEOUT, rec["remarks"]
    assert rec["total_score"] == 0.0
    assert "제한시간 3초 초과" in rec["remarks"]
    assert elapsed < 20.0
    assert rec["student_id"] == "20990001"   # 시간 초과 기록도 학생 식별 가능


@pytest.mark.parametrize("name", list(c.ERRORS))
def test_error(engine, make, tmp_path, name):
    started = time.monotonic()
    rec = engine.evaluate_file(1, make(f"{name}.py", c.ERRORS[name]), str(tmp_path))
    assert rec["status"] == verdict.ERROR, rec["remarks"]
    assert not rec["trajectories"] or name == "recursion"
    assert time.monotonic() - started < 30.0


@pytest.mark.skipif(sys.platform != "win32", reason="메모리 상한은 Windows Job Object 기능")
def test_memory_hog_is_stopped(make, tmp_path):
    engine = BatchSimulationEngine(timeout=60.0, memory_limit_mb=600)
    code = c.source("data = []\nwhile True:\n    data.append(bytearray(50_000_000))\n")
    rec = engine.evaluate_file(1, make("hog.py", code), str(tmp_path))
    assert rec["status"] == verdict.ERROR
    assert "MemoryError" in rec["remarks"]


@pytest.mark.parametrize("then_hang,expected", [(True, verdict.TIMEOUT), (False, verdict.PASS)])
def test_grandchild_process_is_killed(make, tmp_path, then_hang, expected):
    pid_file = tmp_path / "pid.txt"
    engine = BatchSimulationEngine(timeout=8.0 if then_hang else 60.0, safe_mode=False)
    rec = engine.evaluate_file(1, make("spawn.py", c.spawner(pid_file, then_hang)), str(tmp_path))
    assert rec["status"] == expected, rec["remarks"]
    assert c.wait_dead(int(pid_file.read_text()))


def test_leftover_thread_does_not_block(engine, make, tmp_path):
    code = c.source("""
    import threading, time
    threading.Thread(target=lambda: time.sleep(600)).start()
    def compute_control(t, state, x_ref, dt):
        return good(state, x_ref)
    """)
    started = time.monotonic()
    rec = engine.evaluate_file(1, make("thread.py", code), str(tmp_path))
    assert rec["status"] == verdict.PASS
    assert time.monotonic() - started < 30.0


def test_print_is_captured_and_bounded(engine, make, tmp_path, capfd):
    code = c.source("""
    def compute_control(t, state, x_ref, dt):
        print("noisy" * 100)
        return good(state, x_ref)
    """)
    rec = engine.evaluate_file(1, make("noisy.py", code), str(tmp_path))
    assert rec["status"] == verdict.PASS
    assert 0 < len(rec["output"]) <= 4000
    assert "noisy" not in capfd.readouterr().out


def test_student_module_changes_do_not_leak(engine, make, tmp_path):
    """한 제어기가 공용 모듈을 망가뜨려도 다음 제어기에 영향이 없어야 함."""
    make("a_patch.py", c.source("""
    np.clip = None
    np.pi = 1.0
    def compute_control(t, state, x_ref, dt):
        return 0.0
    """))
    make("b_good.py", c.NORMAL)
    records = engine.run_folder(str(tmp_path))
    assert records[1]["status"] == verdict.PASS
    assert records[1]["total_score"] == 100.0


def test_cancel_kills_worker(make, tmp_path):
    engine = BatchSimulationEngine(timeout=60.0)
    cancel = threading.Event()
    threading.Timer(2.0, cancel.set).start()
    started = time.monotonic()
    rec = engine.evaluate_file(1, make("h.py", c.HANG["hang_compute"]), str(tmp_path), cancel=cancel)
    assert rec is None
    assert time.monotonic() - started < 15.0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows 핸들 수 확인")
def test_no_handle_leak(make, tmp_path):
    import ctypes

    def handles():
        count = ctypes.c_ulong()
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetProcessHandleCount.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        assert k32.GetProcessHandleCount(k32.GetCurrentProcess(), ctypes.byref(count))
        return count.value

    engine = BatchSimulationEngine(timeout=2.0)
    ok = make("ok.py", c.NORMAL)
    hang = make("hang.py", c.HANG["hang_compute"])
    with IsolatedRunner(engine, prewarm=False) as runner:
        for path in (ok, hang):
            runner.evaluate(1, path, str(tmp_path))
        before = handles()
        for i in range(8):
            runner.evaluate(i, ok if i % 2 else hang, str(tmp_path))
    assert handles() - before < 15


@pytest.mark.skipif(sys.platform != "win32", reason="메인 프로그램 강제 종료 시 작업 프로세스 정리는 Windows Job Object 기능")
def test_workers_die_when_main_program_is_killed(make, tmp_path):
    """채점 프로그램 자체가 강제 종료되어도 무한루프 작업 프로세스가 남지 않아야 함."""
    pid_file = tmp_path / "worker_pid.txt"
    hang = make("h.py", c.source(f"""
    import os, pathlib
    pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))
    while True:
        pass
    """))
    env = os.environ.copy()
    env["CSIM_TEST_ALLOW_UNSAFE"] = "1"
    parent = subprocess.Popen(
        [sys.executable, "-B", os.path.join(c.PROJECT_DIR, "folder_batch_simulator.py"),
         "--folder", str(tmp_path), "--timeout", "600", "--log-dir", str(tmp_path / "logs")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    )
    try:
        end = time.monotonic() + 30
        while not (pid_file.exists() and pid_file.read_text()):
            assert time.monotonic() < end and parent.poll() is None, hang
            time.sleep(0.05)
        worker = int(pid_file.read_text())
        assert c.pid_alive(worker)
    finally:
        parent.kill()
        parent.wait(timeout=10)
    assert c.wait_dead(worker, 10.0)
