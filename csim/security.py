"""학생 제어기 코드 정적 보안 검사 및 PEP 578 런타임 감사(Audit) 샌드박스 가드.

기존 프로세스 격리(isolation.py)가 hang/crash/메모리 폭주를 막는 데 더해,
이 모듈은 학생 코드의 위험한 시스템 호출(파일 삭제/쓰기, 명령 실행, 네트워크 접속 등)을
정적 AST 검사 및 런타임 audit hook으로 차단합니다.
"""
import ast
import os
import sys

# 학생 제어기 코드에서 금지할 위험 최상위 모듈
BLOCKED_MODULES = frozenset({
    "subprocess",
    "socket",
    "http",
    "urllib",
    "ftplib",
    "smtplib",
    "telnetlib",
    "xmlrpc",
    "webbrowser",
    "shutil",
    "ctypes",
    "winreg",
    "msvcrt",
    "multiprocessing",
    "pty",
    "fcntl",
    "resource",
})

# os/sys 등에서 금지할 위험 속성 호출
BLOCKED_OS_ATTRS = frozenset({
    "system",
    "popen",
    "spawnl",
    "spawnle",
    "spawnlp",
    "spawnlpe",
    "spawnv",
    "spawnve",
    "spawnvp",
    "spawnvpe",
    "execl",
    "execle",
    "execlp",
    "execlpe",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "remove",
    "unlink",
    "rmdir",
    "removedirs",
    "rename",
    "replace",
    "chmod",
    "chown",
    "kill",
    "startfile",
    "fork",
})

BLOCKED_BUILTINS = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
})

# 런타임 PEP 578 audit 이벤트 중 무조건 차단할 위험 이벤트
BLOCKED_AUDIT_EVENTS = frozenset({
    "os.system",
    "os.remove",
    "os.rmdir",
    "os.rename",
    "os.chmod",
    "os.kill",
    "os.startfile",
    "os.spawn",
    "os.exec",
    "subprocess.Popen",
    "shutil.rmtree",
    "socket.connect",
    "socket.bind",
    "socket.sendto",
    "socket.getaddrinfo",
    "webbrowser.open",
    "winreg.OpenKey",
    "winreg.CreateKey",
    "winreg.DeleteKey",
    "winreg.SetValue",
})


class SecurityViolationError(PermissionError):
    """학생 코드가 보안 정책을 위반했을 때 발생하는 예외."""


def inspect_source_safety(source_code: str) -> list[str]:
    """AST 정적 분석으로 위험한 import 및 함수 호출을 탐지하여 위반 사유 목록 반환."""
    violations: list[str] = []
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        # 문법 오류는 이후 로더에서 SyntaxError로 처리
        return []

    os_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in BLOCKED_MODULES:
                    violations.append(f"금지 모듈 import: '{alias.name}' (line {node.lineno})")
                if top == "os":
                    os_aliases.add(alias.asname or "os")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in BLOCKED_MODULES:
                violations.append(f"금지 모듈 import: 'from {node.module}' (line {node.lineno})")
            if mod == "os":
                for alias in node.names:
                    if alias.name in BLOCKED_OS_ATTRS or alias.name == "*":
                        violations.append(f"금지 os 함수 import: 'os.{alias.name}' (line {node.lineno})")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in BLOCKED_BUILTINS:
                    violations.append(f"금지 내장 함수 호출: '{func.id}()' (line {node.lineno})")
                elif func.id == "open":
                    # 쓰기/추가 모드 open() 차단
                    mode = _extract_open_mode(node)
                    if mode and any(ch in mode for ch in ("w", "a", "x", "+")):
                        violations.append(f"파일 쓰기 시도: open(..., mode={mode!r}) (line {node.lineno})")
            elif isinstance(func, ast.Attribute):
                if isinstance(func.value, ast.Name) and func.value.id in (os_aliases | {"os"}):
                    if func.attr in BLOCKED_OS_ATTRS:
                        violations.append(f"금지 시스템 호출: '{func.value.id}.{func.attr}()' (line {node.lineno})")
    return violations


def _extract_open_mode(call_node: ast.Call) -> str:
    if len(call_node.args) >= 2 and isinstance(call_node.args[1], ast.Constant) and isinstance(call_node.args[1].value, str):
        return call_node.args[1].value
    for kw in call_node.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return ""


def inspect_file_safety(filepath: str) -> list[str]:
    """파일 경로를 읽어 정적 보안 검사를 수행."""
    if not os.path.isfile(filepath):
        return []
    with open(filepath, "r", encoding="utf-8-sig", errors="replace") as f:
        return inspect_source_safety(f.read())


class RuntimeAuditGuard:
    """작업 프로세스 전용 PEP 578 런타임 보안 가드.

    activate() 이후 학생 코드 실행 중 위험한 OS/네트워크/파일쓰기 이벤트를 차단합니다.
    주의: sys.addaudithook은 프로세스 수명 동안 유지되므로 반드시 일회용 작업 프로세스 안에서만 사용합니다.
    """

    def __init__(self):
        self.active = False
        self._installed = False

    def install(self):
        if self._installed:
            return

        def _hook(event, args):
            if not self.active:
                return
            if event in BLOCKED_AUDIT_EVENTS:
                raise SecurityViolationError(f"보안 정책에 의해 차단된 런타임 호출: {event}")
            if event == "open":
                # args: (path, mode, flags)
                mode = args[1] if len(args) > 1 and isinstance(args[1], str) else ""
                flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
                write_flags = getattr(os, "O_WRONLY", 1) | getattr(os, "O_RDWR", 2) | getattr(os, "O_CREAT", 0) | getattr(os, "O_TRUNC", 0)
                if any(ch in mode for ch in ("w", "a", "x", "+")) or (flags & write_flags):
                    path_str = str(args[0]) if args else ""
                    raise SecurityViolationError(f"보안 정책에 의해 파일 쓰기가 차단됨: {os.path.basename(path_str)}")

        sys.addaudithook(_hook)
        self._installed = True

    def enable(self):
        self.install()
        self.active = True

    def disable(self):
        self.active = False
