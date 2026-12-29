"""작업 프로세스 1개의 생성 · 제한시간 대기 · 프로세스 트리 강제 종료.

Windows: Job Object 에 작업 프로세스를 넣어, 학생 코드가 띄운 자식 프로세스까지 함께 종료하고
프로그램이 비정상 종료돼도 OS 가 정리하도록 합니다.
POSIX: 작업 프로세스가 새 세션을 만들고, 종료 시 프로세스 그룹 전체에 SIGKILL 을 보냅니다.

주의: 이것은 '안정성 격리'이며 보안 샌드박스가 아닙니다. 학생 코드는 현재 사용자 권한으로 실행됩니다.
"""
import multiprocessing
import os
import signal
import sys
import time

from . import worker

STARTUP_TIMEOUT = 60.0   # 작업 프로세스가 준비되기까지의 상한(제어기 제한시간과 별개)
_POLL = 0.05


class WorkerTimeout(Exception):
    pass


class WorkerCrashed(Exception):
    def __init__(self, exitcode):
        super().__init__(f"작업 프로세스가 비정상 종료됨 (exit code {exitcode})")
        self.exitcode = exitcode


class Cancelled(Exception):
    pass


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]

    class _BASIC(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _EXTENDED(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BASIC),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class ProcessTree:
        def __init__(self, pid, memory_limit_mb=0):
            self._job = _k32.CreateJobObjectW(None, None)
            if not self._job:
                raise ctypes.WinError(ctypes.get_last_error())
            info = _EXTENDED()
            info.BasicLimitInformation.LimitFlags = 0x2000      # KILL_ON_JOB_CLOSE
            if memory_limit_mb > 0:
                info.BasicLimitInformation.LimitFlags |= 0x100  # PROCESS_MEMORY
                info.ProcessMemoryLimit = memory_limit_mb * 1024 * 1024
            proc = None
            try:
                if not _k32.SetInformationJobObject(self._job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                    raise ctypes.WinError(ctypes.get_last_error())
                proc = _k32.OpenProcess(0x0101, False, pid)     # SET_QUOTA | TERMINATE
                if not proc or not _k32.AssignProcessToJobObject(self._job, proc):
                    raise ctypes.WinError(ctypes.get_last_error())
            except OSError:
                self.close()
                raise
            finally:
                if proc:
                    _k32.CloseHandle(proc)

        def kill(self):
            if self._job:
                _k32.TerminateJobObject(self._job, 1)

        def close(self):
            if self._job:
                _k32.CloseHandle(self._job)
                self._job = None

else:
    class ProcessTree:
        def __init__(self, pid, memory_limit_mb=0):
            self._pid = pid

        def kill(self):
            if self._pid:
                try:
                    os.killpg(self._pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

        def close(self):
            self._pid = None


class Worker:
    """학생 코드를 실행하는 일회용 프로세스."""

    def __init__(self, suppress_plots=True, memory_limit_mb=0):
        ctx = multiprocessing.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.memory_limit_mb = memory_limit_mb
        self.tree = None
        self.proc = ctx.Process(target=worker.main, args=(child, suppress_plots), daemon=False)
        try:
            self.proc.start()
        finally:
            child.close()
        self.pid = self.proc.pid

    def wait_ready(self, on_wait=None, cancel=None):
        """준비 신호를 받은 뒤 트리 관리에 등록. 학생 코드는 이 다음에야 전달됩니다."""
        if self.tree is not None:
            return
        msg = self.recv(STARTUP_TIMEOUT, on_wait, cancel)
        if msg[0] != "ready":
            raise WorkerCrashed(self.proc.exitcode)
        self.tree = ProcessTree(self.pid, self.memory_limit_mb)

    def send(self, message):
        try:
            self.conn.send(message)
        except OSError as e:
            raise WorkerCrashed(self.proc.exitcode) from e

    def recv(self, timeout, on_wait=None, cancel=None):
        deadline = time.monotonic() + timeout
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            remaining = deadline - time.monotonic()
            try:
                if self.conn.poll(max(0.0, min(_POLL, remaining))):
                    return self.conn.recv()
                if not self.proc.is_alive() and not self.conn.poll(0):
                    raise WorkerCrashed(self.proc.exitcode)
            except (EOFError, OSError) as e:
                self.proc.join(2.0)
                raise WorkerCrashed(self.proc.exitcode) from e
            if remaining <= 0:
                raise WorkerTimeout()
            if on_wait is not None:
                on_wait()

    def close(self):
        """프로세스 트리를 강제 종료하고 핸들·파이프를 모두 반납합니다. 여러 번 호출해도 안전합니다."""
        if self.proc is None:
            return
        if self.tree is not None:
            self.tree.kill()
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join(10.0)
        if self.tree is not None:
            self.tree.close()
        self.conn.close()
        if self.proc.exitcode is not None:
            self.proc.close()
        self.proc = None
