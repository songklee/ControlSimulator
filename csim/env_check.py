"""설치 및 실행 환경 자동 점검 모듈."""
import importlib
import os
import platform
import sys
import tempfile

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED_PACKAGES = [
    ("numpy", "1.24", "수치 연산 및 비선형 시뮬레이션 필수"),
    ("matplotlib", "3.7", "그래프 및 애니메이션 시각화 필수"),
]

AI_PACKAGES = [
    ("scipy", "1.10", "LQR/Riccati 해법 및 최적화 알고리즘"),
    ("sklearn", "1.3", "머신러닝 성능 예측, Bayesian Optimization, 이상탐지"),
]

OPTIONAL_PACKAGES = [
    ("tkinter", None, "GUI 실행용 표준 라이브러리"),
    ("pytest", "8.0", "자동 테스트 실행용"),
]


def _parse_version(v_str: str) -> tuple[int, ...]:
    parts = []
    for tok in str(v_str).split(".")[:3]:
        num = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(num) if num else 0)
    return tuple(parts)


def check_environment(project_dir: str = PROJECT_DIR) -> dict:
    """실행 환경, 의존성, 템플릿, 쓰기 권한을 점검해 구조화 리포트 반환."""
    checks = []
    ok_all = True
    ai_ready = True

    # 1. Python 버전
    py_ver = sys.version_info
    py_ok = (py_ver.major, py_ver.minor) >= (3, 10)
    checks.append({
        "name": "Python 버전",
        "status": "OK" if py_ok else "FAIL",
        "detail": f"{py_ver.major}.{py_ver.minor}.{py_ver.micro} ({platform.system()} {platform.release()})",
        "fix": "" if py_ok else "Python 3.10 이상을 설치하십시오.",
    })
    ok_all = ok_all and py_ok

    # 2. 필수 패키지
    for mod_name, min_ver, desc in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "unknown")
            ver_ok = True if not min_ver or ver == "unknown" else _parse_version(ver) >= _parse_version(min_ver)
            checks.append({
                "name": f"필수 패키지: {mod_name}",
                "status": "OK" if ver_ok else "WARN",
                "detail": f"v{ver} ({desc})",
                "fix": "" if ver_ok else f"pip install --upgrade {mod_name}>={min_ver}",
            })
            if not ver_ok:
                ok_all = False
        except Exception as e:
            ok_all = False
            checks.append({
                "name": f"필수 패키지: {mod_name}",
                "status": "FAIL",
                "detail": f"미설치 ({type(e).__name__})",
                "fix": f"pip install -r requirements.txt",
            })

    # 3. AI 패키지
    for mod_name, min_ver, desc in AI_PACKAGES:
        pip_name = "scikit-learn" if mod_name == "sklearn" else mod_name
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "unknown")
            ver_ok = True if not min_ver or ver == "unknown" else _parse_version(ver) >= _parse_version(min_ver)
            checks.append({
                "name": f"AI 패키지: {pip_name}",
                "status": "OK" if ver_ok else "WARN",
                "detail": f"v{ver} ({desc})",
                "fix": "" if ver_ok else f"pip install --upgrade {pip_name}>={min_ver}",
            })
            ai_ready = ai_ready and ver_ok
        except Exception:
            ai_ready = False
            checks.append({
                "name": f"AI 패키지: {pip_name}",
                "status": "WARN",
                "detail": f"미설치 ({desc})",
                "fix": f"pip install {pip_name}",
            })

    # 4. 선택 패키지
    for mod_name, _, desc in OPTIONAL_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "built-in")
            checks.append({
                "name": f"선택 패키지: {mod_name}",
                "status": "OK",
                "detail": f"{ver} ({desc})",
                "fix": "",
            })
        except Exception:
            checks.append({
                "name": f"선택 패키지: {mod_name}",
                "status": "WARN",
                "detail": f"미설치 ({desc})",
                "fix": "Python 설치 시 tcl/tk 선택 또는 pip install pytest",
            })

    # 5. 템플릿 파일 존재 여부
    templates = ("template_ss.py", "template_bode.py", "template_rootlocus.py")
    missing_tmpl = [t for t in templates if not os.path.isfile(os.path.join(project_dir, t))]
    checks.append({
        "name": "배포 템플릿 파일",
        "status": "OK" if not missing_tmpl else "WARN",
        "detail": "3종 모두 존재" if not missing_tmpl else f"누락: {', '.join(missing_tmpl)}",
        "fix": "" if not missing_tmpl else "원본 배포 패키지에서 template_*.py 파일을 복원하십시오.",
    })

    # 6. 로그/결과 쓰기 권한
    log_dir = os.path.join(project_dir, "logs")
    try:
        os.makedirs(log_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=log_dir, delete=True) as tf:
            tf.write(b"ok")
        write_ok = True
        write_detail = f"쓰기 가능 ({log_dir})"
    except OSError as e:
        write_ok = False
        write_detail = f"쓰기 불가: {e}"
    checks.append({
        "name": "로그 폴더 쓰기 권한",
        "status": "OK" if write_ok else "FAIL",
        "detail": write_detail,
        "fix": "" if write_ok else "프로젝트 폴더 쓰기 권한을 확인하거나 --log-dir로 쓰기 가능한 경로를 지정하십시오.",
    })
    ok_all = ok_all and write_ok

    # 7. CPU 코어
    cpu_cnt = os.cpu_count() or 1
    checks.append({
        "name": "CPU 병렬 처리 지원",
        "status": "OK",
        "detail": f"논리 코어 {cpu_cnt}개 (권장 --workers {min(4, max(1, cpu_cnt // 2))})",
        "fix": "",
    })

    return {
        "ok": ok_all,
        "ai_ready": ai_ready,
        "python": sys.executable,
        "checks": checks,
    }


def format_env_report(report: dict) -> str:
    """환경 점검 결과를 읽기 쉬운 텍스트로 포맷."""
    lines = [
        "=" * 72,
        " Control Simulator AI Edition - 실행 환경 자동 점검 리포트",
        "=" * 72,
        f" Python 실행기: {report['python']}",
        f" 종합 판정    : {'정상 (AI 기능 포함 전체 사용 가능)' if (report['ok'] and report['ai_ready']) else ('기본 실행 가능 (일부 AI 패키지 권장)' if report['ok'] else '실행 불가 (필수 항목 해결 필요)')}",
        "-" * 72,
    ]
    for item in report["checks"]:
        mark = {"OK": "[OK]  ", "WARN": "[WARN]", "FAIL": "[FAIL]"}.get(item["status"], "[INFO]")
        lines.append(f" {mark} {item['name']:<24} : {item['detail']}")
        if item["fix"]:
            lines.append(f"        -> 해결 방법: {item['fix']}")
    lines.append("=" * 72)
    return "\n".join(lines)
