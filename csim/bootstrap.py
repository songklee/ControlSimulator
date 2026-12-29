"""실행 시 필수/AI 라이브러리 자동 점검 및 누락 패키지 자동 설치 부트스트랩.

표준 라이브러리만 사용하므로 numpy/matplotlib/scipy/scikit-learn이 전혀 없는
깨끗한 Python 환경에서도 ImportError 없이 가장 먼저 실행됩니다.
"""
import importlib
import importlib.util
import os
import subprocess
import sys

# (import 이름, pip 패키지 스펙)
CORE_DEPENDENCIES = (
    ("numpy", "numpy>=1.24,<3"),
    ("matplotlib", "matplotlib>=3.7,<4"),
    ("scipy", "scipy>=1.10,<2"),
    ("sklearn", "scikit-learn>=1.3,<2"),
)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_missing_packages(deps=CORE_DEPENDENCIES) -> list[tuple[str, str]]:
    """현재 Python 인터프리터에 설치되지 않은 (import명, pip스펙) 목록 반환."""
    missing = []
    for mod_name, pip_spec in deps:
        if importlib.util.find_spec(mod_name) is None:
            missing.append((mod_name, pip_spec))
    return missing


def _notify_gui(title: str, message: str, is_error: bool = False):
    """GUI 실행 환경에서 tkinter 메시지 박스로 안내 (콘솔 전용이면 무시)."""
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        if is_error:
            messagebox.showerror(title, message)
        else:
            messagebox.showinfo(title, message)
        root.destroy()
    except Exception:
        pass


def ensure_dependencies(
    auto_install: bool = True,
    gui_notify: bool = False,
    deps=CORE_DEPENDENCIES,
    requirements_path: str | None = None,
) -> bool:
    """누락된 필수/AI 패키지를 확인하고 필요 시 pip으로 자동 설치합니다.

    - 이미 모두 설치되어 있으면 즉시 True 반환 (오버헤드 < 1ms).
    - 환경변수 CSIM_SKIP_BOOTSTRAP=1 이면 자동 설치를 건너뜁니다.
    - 설치 성공 시 importlib 캐시를 갱신하고 True 반환.
    - 실패 시 원인과 수동 설치 명령을 안내하고 False 반환.
    """
    missing = find_missing_packages(deps)
    if not missing:
        return True

    missing_names = ", ".join(spec for _, spec in missing)
    if not auto_install or os.environ.get("CSIM_SKIP_BOOTSTRAP") == "1":
        msg = (
            f"[환경 오류] 필수 라이브러리가 설치되어 있지 않습니다: {missing_names}\n"
            f"아래 명령으로 설치하십시오:\n"
            f"  \"{sys.executable}\" -m pip install -r requirements.txt\n"
            f"또는 --auto-install 옵션을 붙여 다시 실행하면 프로그램이 대신 설치합니다."
        )
        print(msg, file=sys.stderr)
        if gui_notify:
            _notify_gui("필수 라이브러리 누락", msg, is_error=True)
        return False

    print(f"[자동 설치] 누락된 필수 라이브러리를 감지했습니다: {missing_names}", flush=True)
    print(f"[자동 설치] '{sys.executable}' 환경에 자동 설치를 시작합니다...", flush=True)

    req_file = requirements_path or os.path.join(PROJECT_DIR, "requirements.txt")
    if os.path.isfile(req_file):
        cmd = [sys.executable, "-m", "pip", "install", "-r", req_file]
    else:
        cmd = [sys.executable, "-m", "pip", "install", *[spec for _, spec in missing]]

    try:
        proc = subprocess.run(cmd, check=False)
    except OSError as e:
        err_msg = (
            f"[자동 설치 실패] pip 실행 중 오류가 발생했습니다: {e}\n"
            f"수동 설치 명령:\n  \"{sys.executable}\" -m pip install -r requirements.txt"
        )
        print(err_msg, file=sys.stderr)
        if gui_notify:
            _notify_gui("라이브러리 자동 설치 실패", err_msg, is_error=True)
        return False

    if proc.returncode != 0:
        err_msg = (
            f"[자동 설치 실패] pip 종료 코드 {proc.returncode}.\n"
            f"인터넷 연결 또는 프록시/방화벽 설정을 확인한 뒤 아래 명령을 직접 실행하십시오:\n"
            f"  \"{sys.executable}\" -m pip install -r requirements.txt"
        )
        print(err_msg, file=sys.stderr)
        if gui_notify:
            _notify_gui("라이브러리 자동 설치 실패", err_msg, is_error=True)
        return False

    # 새로 설치된 user site-packages 경로가 sys.path에 없으면 추가하고 캐시 갱신
    import site
    for sp in (site.getusersitepackages(), *site.getsitepackages()):
        if isinstance(sp, str) and os.path.isdir(sp) and sp not in sys.path:
            sys.path.append(sp)
    importlib.invalidate_caches()

    still_missing = find_missing_packages(deps)
    if still_missing:
        names = ", ".join(spec for _, spec in still_missing)
        err_msg = (
            f"[자동 설치 확인 실패] 설치 후에도 다음 모듈을 찾을 수 없습니다: {names}\n"
            f"프로그램을 다시 실행하거나 수동으로 설치해 주세요."
        )
        print(err_msg, file=sys.stderr)
        if gui_notify:
            _notify_gui("라이브러리 확인 실패", err_msg, is_error=True)
        return False

    print("[자동 설치] 모든 필수 라이브러리 설치가 완료되었습니다. 프로그램을 시작합니다.\n", flush=True)
    return True
