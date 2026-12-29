"""제어기 1개를 실시간 애니메이션으로 확인하고 순차 채점·내장 제어기 비교를 하는 GUI 실행 파일.

실행: python inverted_pendulum_evaluator_v4.py
핵심 로직은 csim/ 패키지(csim/gui_single.py)에 있습니다.
"""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from csim.bootstrap import ensure_dependencies

    # 누락 라이브러리는 --auto-install 을 준 경우에만 설치합니다 (기본: 안내만 출력).
    if not ensure_dependencies(auto_install="--auto-install" in sys.argv[1:], gui_notify=True):
        sys.exit(1)
    from csim.gui_single import run_gui

    run_gui()
