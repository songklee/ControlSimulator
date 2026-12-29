"""개별 실행(실시간 시뮬레이션)용 격리 제어기."""
import os
import time

import numpy as np
import pytest

import conftest as c
from csim import verdict
from csim.adapter import StudentControllerAdapter
from csim.runner import ControllerError, ControllerTimeout, RemoteStudentController

STATE = np.array([0.1, 0.0, 0.2, 0.0])
ROOT_LOCUS = os.path.join(c.PROJECT_DIR, "test_submissions", "20261002_이근궤_root_locus.py")


@pytest.fixture
def remote():
    ctrl = RemoteStudentController(timeout=8.0, step_timeout=1.0)
    yield ctrl
    ctrl.close()


def test_matches_in_process_adapter(remote):
    local = StudentControllerAdapter()
    local.load_from_file(ROOT_LOCUS)
    remote.load_from_file(ROOT_LOCUS)
    assert (remote.student_id, remote.student_name) == (local.student_id, local.student_name)
    for i in range(20):
        assert remote.compute(i * 0.01, STATE, 0.0, 0.01) == local.compute(i * 0.01, STATE, 0.0, 0.01)
    remote.reset()
    local.reset()
    assert remote.compute(0.0, STATE, 0.0, 0.01) == local.compute(0.0, STATE, 0.0, 0.01)
    np.testing.assert_allclose(
        remote.extract_student_classical_tf()["b_th"], local.extract_student_classical_tf()["b_th"]
    )


@pytest.mark.parametrize("name", ["hang_import", "hang_init"])
def test_load_timeout(remote, make, name):
    remote.timeout = 2.0
    with pytest.raises(ControllerTimeout) as err:
        remote.load_from_file(make("h.py", c.HANG[name]))
    assert err.value.status == verdict.TIMEOUT
    assert not remote.is_loaded and remote.worker_pid is None


def test_step_timeout_then_reuse(remote, make):
    remote.load_from_file(make("h.py", c.HANG["hang_compute"]))
    pid = remote.worker_pid
    started = time.monotonic()
    with pytest.raises(ControllerTimeout):
        remote.compute(0.0, STATE, 0.0, 0.01)
    assert time.monotonic() - started < 5.0
    assert c.wait_dead(pid) and not remote.is_loaded
    remote.load_from_file(make("ok.py", c.NORMAL))   # 다음 제어기는 정상 실행
    assert np.isfinite(remote.compute(0.0, STATE, 0.0, 0.01))


def test_cumulative_budget(make):
    ctrl = RemoteStudentController(timeout=1.5, step_timeout=1.0)
    code = c.source("import time\ndef compute_control(t, s, r, dt):\n    time.sleep(0.2)\n    return 0.0\n")
    ctrl.load_from_file(make("slow.py", code))
    with pytest.raises(ControllerTimeout):
        for i in range(100):
            ctrl.compute(i * 0.01, STATE, 0.0, 0.01)
    assert not ctrl.is_loaded


def test_exception_is_error_and_session_survives(remote, make):
    remote.load_from_file(make("r.py", c.RAISES_IN_COMPUTE))
    with pytest.raises(ControllerError) as err:
        remote.compute(1.0, STATE, 0.0, 0.01)
    assert err.value.status == verdict.ERROR and "ZeroDivisionError" in str(err.value)
    assert np.isfinite(remote.compute(0.0, STATE, 0.0, 0.01))


@pytest.mark.parametrize("name", ["raise_import", "syntax_error", "sys_exit", "os_exit"])
def test_load_error(remote, make, name):
    with pytest.raises(ControllerError) as err:
        remote.load_from_file(make("e.py", c.ERRORS[name]))
    assert err.value.status == verdict.ERROR
    assert not remote.is_loaded
