# Control Simulator (도립 진자 제어기 검증·채점 시뮬레이터) 4.0

학생이 작성한 도립 진자(카트-진자) 제어기 파이썬 파일을 시뮬레이션해 100점 만점으로 자동 채점하고, AI 진단·복사 검사·수업 대시보드까지 만들어 주는 프로그램입니다. 제어공학 수업(근궤적, 보드 선도, 상태공간 제어기 과제)용으로 만들었습니다.

## 빠른 시작 (GitHub에서 받아 바로 실행)

GUI 없이 명령줄만으로 확인할 수 있습니다. Python 3.11 이상이 필요합니다.

```bash
git clone https://github.com/songklee/ControlSimulator.git
cd ControlSimulator
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 가상 제출물 102개 일괄 채점 + 복사 검사 (4코어 기준 약 10~30초)
python folder_batch_simulator.py --folder student --roster student_roster.csv --check-copy --workers 4 \
    --csv result.csv --report result.md
```

- 기대 결과: 요약 줄에 `전체 102개 | PASS 59 | WARN 15 | FAIL 28`(평균 약 80.6점)이 나오고, 일부러 넣어 둔 복사 2쌍이 `복사 확정`으로 표시됩니다.
- GUI로 보려면 인자 없이 `python folder_batch_simulator.py` (일괄 채점), `python inverted_pendulum_evaluator_v4.py` (제어기 1개 애니메이션)을 실행합니다. tkinter가 필요합니다.
- 테스트: `pip install -r requirements-dev.txt` 후 `python -m pytest` (Linux 가상 화면에서 123개 통과, Windows 전용 3개는 건너뜀).
- AI 진단·대시보드 샘플은 `docs/class_dashboard_sample/`, AI 실험 결과(베이지안 최적화·강화학습 비교)는 `docs/ai_*`, 발표 자료는 `docs/*.pptx`에 있습니다.
- **시연 영상(약 2분 38초, 16 MB)**: [AI경진대회_시연영상_이송근.mp4](./AI%EA%B2%BD%EC%A7%84%EB%8C%80%ED%9A%8C_%EC%8B%9C%EC%97%B0%EC%98%81%EC%83%81_%EC%9D%B4%EC%86%A1%EA%B7%BC.mp4) — GitHub에서 열면 바로 재생됩니다.
- `student/`의 제출물과 `student_roster.csv`의 학번·성명은 모두 시연용 **가상 데이터**입니다(1.2절).


## 1. 목적과 주요 기능

카트-도립진자 모델에서 학생이 작성한 제어기 파이썬 파일(`.py`)을 시뮬레이션하고 100점 만점으로 채점합니다.

| 프로그램 | 용도 |
| --- | --- |
| `folder_batch_simulator.py` | 폴더 안의 제어기를 한 번에 채점 (GUI 또는 명령줄), AI 진단·대시보드 내보내기 |
| `inverted_pendulum_evaluator_v4.py` | 제어기 1개를 실시간 애니메이션으로 확인, 순차 채점, 내장 제어기 비교 (GUI) |

- 3가지 시나리오: S1 초기 각도 15° 복원(35점), S2 위치 0.5 m 추종(35점), S3 2초에 12 N 충격 외란 제거(30점)
- 제어기마다 별도 프로세스에서 실행, 제한시간 초과 시 `TIMEOUT` 기록 후 다음 파일 진행
- 판정 5종: `PASS`, `WARN`, `FAIL`, `TIMEOUT`, `ERROR`
- 결과 CSV, Markdown 보고서, 실행 로그, 그래프 PNG 저장
- 근궤적·보드·나이퀴스트 선도, 제출물 복사·유사도 검사
- 학번별 개인화 플랜트와 수강생 명단(`student_roster.csv`) 대조로 복사 제출 억제
- AI 기능(`csim/ai/`): 이상 동작 탐지, 한국어 진단·1:1 피드백 리포트(HTML), 베이지안 최적화 자동 튜닝, 강화학습 제어기 설계, 조기 성능 예측. 자세한 내용은 1.1절

### 1.1 AI 기능과 한계

| 기능 | 위치 | 알아둘 점 |
| --- | --- | --- |
| 이상 동작 탐지 | `csim/ai/anomaly.py` | IsolationForest와 물리 특징으로 채터링·포화 과다 등을 표시. 점수·판정은 바꾸지 않고 참고용 |
| 진단·1:1 피드백 | `csim/ai/advisor.py`, `html_reports.py` | 인터넷 없이 동작하는 규칙 기반 한국어 진단. 학생별 HTML 리포트와 수업 대시보드 생성 |
| 생성형 AI 코드 첨삭(선택) | `csim/ai/llm_coach.py` | Google Gemini 사용. API 키와 **전송 동의**가 있을 때만 외부로 보내며, 학번·성명은 가명으로 바꾸고 소스코드 속 학번·성명도 가려서 보냅니다. 키는 요청 헤더로만 전송. 동의·키가 없으면 오프라인 진단으로 대체 |
| 베이지안 최적화·강화학습 | `csim/ai/optimizer.py`, `rl_controller.py` | 자체 시뮬레이터 안에서 제어기 파라미터를 찾는 실험. `tools/run_ai_experiments.py`로 재현(학습 seed 42, 평가 seed 2026) |
| 조기 성능 예측 | `csim/ai/predictor.py` | 처음 0.8초 응답으로 최종 점수를 예측. **자체 시뮬레이터가 만든 합성 데이터로 학습·평가**한 값이며 실제 제출물로는 검증하지 않았습니다 |

### 1.2 예제 데이터 안내

`student/`의 102개 제출물과 `student_roster.csv`는 실제 학번 구조를 본뜬 **가상 데이터**입니다(`tools/generate_personalized_student_set.py`가 생성). 성적 분포와 복사 사례 2쌍은 시연을 위해 일부러 만든 것이어서, 이 데이터에서 나온 적발률·성적 분포를 실제 수업 결과로 인용하면 안 됩니다. 실제 수업 데이터를 쓸 때는 학번·성명을 비식별화하고 수강생 동의를 받으십시오.

## 2. 개발 환경과 필요한 것

| 항목 | 내용 |
| --- | --- |
| 운영체제 | Windows 10/11 (시험: Windows 11)이 기준입니다. Linux(Ubuntu, Python 3.12)에서도 명령줄 일괄 채점과 pytest, 가상 화면 GUI 테스트가 통과했습니다. macOS는 시험하지 않았습니다. 작업 프로세스 강제 정리·메모리 상한은 Windows 전용 기능입니다. |
| Python | 64비트 3.11 이상. 3.11.13과 3.14.6에서 시험했습니다. |
| 필수 라이브러리 | numpy, matplotlib, scipy, scikit-learn (`requirements.txt`) |
| 화면 | tkinter (python.org 설치 파일에 기본 포함) |
| 테스트용 | pytest (`requirements-dev.txt`) |

## 3. 설치 (처음 한 번)

1. <https://www.python.org/downloads/windows/> 에서 Python을 설치합니다. 설치 화면에서 **Add python.exe to PATH**와 **tcl/tk and IDLE**을 선택합니다.
2. 배포 파일 `Control_Simulator_4.0.0.zip`의 압축을 풉니다.
3. 압축을 푼 `Control_Simulator` 폴더를 탐색기로 열고, 주소창에 `powershell` 을 입력해 터미널을 엽니다.
4. 아래 명령을 한 줄씩 실행합니다. 인터넷 연결이 필요합니다. (프로그램이 라이브러리를 대신 설치하게 하려면 실행할 때 `--auto-install`을 붙입니다. 기본은 설치하지 않고 안내만 출력합니다.)

```powershell
py -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

5. 설치 확인. 가상 제출물 6개를 채점합니다.

```powershell
.\.venv\Scripts\python.exe folder_batch_simulator.py --folder test_submissions
```

마지막 부분에 `PASS 3 | WARN 1 | FAIL 1 | TIMEOUT 0 | ERROR 1` 이 나오면 정상입니다.

`py` 명령이 없다면 `py` 대신 `python` 을 쓰십시오. `.venv`를 만들면 컴퓨터에 설치된 다른 라이브러리와 섞이지 않습니다. 가상환경 "활성화"는 필요 없습니다. 위처럼 `.venv` 안의 python을 직접 실행하면 됩니다.

## 4. 실행과 사용법

### 4.1 일괄 채점 (GUI)

```powershell
.\.venv\Scripts\python.exe folder_batch_simulator.py
```

1. **폴더 선택**으로 제출물 폴더를 고릅니다. 기본값은 프로젝트의 `student` 폴더입니다.
2. 필요하면 **파일당 제한시간(s)**, **수렴지연 채점 완화**, **각도 부호 자동 보정**을 바꿉니다.
3. **폴더 전체 일괄 시뮬레이션**을 누릅니다. 실행 중에도 화면이 반응하며 **중지**할 수 있습니다.
4. 표의 행을 누르면 그래프와 상세 진단이 나옵니다. 더블클릭하면 애니메이션을 재생합니다.
5. **CSV 저장**, **보고서 저장**, **그래프 PNG 저장**, **복사/유사도 검사**를 쓸 수 있습니다.

### 4.2 일괄 채점 (명령줄)

```powershell
.\.venv\Scripts\python.exe folder_batch_simulator.py --folder student --csv result.csv --report result.md
```

| 옵션 | 설명 | 기본값 |
| --- | --- | --- |
| `--folder <경로>` | 채점할 폴더. 없으면 GUI 실행 | |
| `--recursive` | 하위 폴더까지 검색 | 끔 |
| `--csv <파일>` | 결과 CSV 저장 | |
| `--report <파일>` | Markdown 보고서 저장 | |
| `--log-dir <폴더>` | 실행 로그 폴더 | `logs` |
| `--timeout <초>` | 파일 1개당 제한시간 | 30 |
| `--duration <초>` | 시나리오당 시뮬레이션 시간 | 8 |
| `--strict-ts` | 엄격한 정착시간 기준 | 끔(완화 적용) |
| `--no-sign-rescue` | 각도 부호 자동 보정 끄기 | 끔(보정함) |
| `--check-copy`, `--copy-csv <파일>` | 복사·유사도 검사 | |
| `--roster <CSV>` | 수강생 명단(학번, 성명) 대조, 학번 도용 탐지 | |
| `--workers <N>` | 병렬 채점 워커 수 | 1 |
| `--ai-analyze`, `--ai-report <파일>` | AI 이상탐지·자연어 진단 출력/저장 | |
| `--export-dashboard <폴더>` | 수업 대시보드와 학생별 1:1 피드백 HTML 저장 | |
| `--ai-optimize pid\|state_space\|root_locus` | 베이지안 최적화로 파라미터 자동 탐색 | |
| `--auto-install` | 누락 라이브러리를 pip로 설치 | 끔(안내만 출력) |

### 4.3 개별 실행

```powershell
.\.venv\Scripts\python.exe inverted_pendulum_evaluator_v4.py
```

- **개별 학생 제어기 불러오기** 후 **시작**으로 실시간 확인, **3대 시나리오 즉시 채점**으로 점수와 판정을 봅니다.
- **전 학생 순차 애니메이션 실행 및 자동 채점**은 폴더를 골라 한 명씩 보여 줍니다. 실패한 파일이 있어도 다음으로 넘어갑니다.
- **일괄 채점 성적표 대시보드**에서 표로 보고 CSV로 저장합니다.
- 내장 근궤적·주파수·PID·LQR·극점배치 제어기를 골라 비교할 수 있습니다.
- **수렴지연 채점 완화 적용**은 기본으로 켜져 있어 일괄 실행과 점수가 같습니다. 끄면 수정 전 개별 프로그램과 같은 엄격한 점수가 됩니다.

개별 실행의 "즉시 채점"은 부호 자동 보정을 하지 않습니다. 부호가 반대인 제어기는 **부호 반전 적용**을 직접 선택해야 합니다. 일괄 실행과 순차 채점은 자동 보정을 합니다.

## 5. 제어기 추가와 수정

### 5.0 학생에게 배포: 템플릿 생성기와 채점 가이드

학생이 `template_generator.html`을 브라우저로 열어 학번·성명을 넣으면, 본인 물리 파라미터가 들어간 템플릿 3종이 만들어집니다. **ZIP 일괄 다운로드에는 템플릿 3종과 채점 가이드(`채점가이드_도립진자제어기.html`)가 함께 들어갑니다.** 파일을 하나씩 받을 때도 "4) 채점 가이드" 버튼으로 받을 수 있습니다. 가이드에는 학생 본인의 학번·성명·물리 파라미터, 시나리오별 배점, 정착시간별 점수표, PASS/WARN/FAIL 기준, 막히는 코드, 제출 전 점검표가 들어 있습니다.

가이드 원문은 `tools/student_grading_guide.html`입니다. 채점 기준(`csim/engine.py`, `csim/verdict.py`)이나 가이드 문구를 고친 뒤에는 아래를 실행해 생성기에 다시 넣으십시오. 점수표는 실제 채점 함수로 계산해서 들어갑니다.

```powershell
.\.venv\Scripts\python.exe tools\embed_grading_guide.py
```

제출 마감일·제출 방법·문의처 같은 공지는 `tools/guide_notice.json`에 적고 같은 명령을 실행하면 가이드 맨 위에 "교수자 공지"로 들어갑니다. 비워 둔 항목은 나타나지 않습니다.

고치고 이 명령을 빠뜨리면 `tests/test_template_generator.py`가 실패합니다.

### 5.1 템플릿으로 만들기

`template_ss.py`(상태변수), `template_bode.py`(주파수 응답), `template_rootlocus.py`(근궤적) 중 하나를 복사해 빈칸을 채웁니다. 파일 이름은 `학번_이름_유형.py` 형식입니다. 예: `202312345_홍길동_state_space.py`. 빈칸을 채우지 않은 템플릿은 `ERROR`가 됩니다.

### 5.2 지원하는 작성 형식

아래 중 하나가 파일에 있으면 됩니다.

```python
import numpy as np
STUDENT_ID = "202312345"
STUDENT_NAME = "홍길동"

class StudentController:
    def reset(self):                       # 시나리오 시작마다 호출 (선택)
        pass
    def compute_control(self, t, state, x_ref, dt):
        x, x_dot, theta, theta_dot = state  # m, m/s, rad(시계방향 +), rad/s
        return 0.0                          # 카트에 가할 힘(N), ±20 N에서 포화
```

- 클래스 없이 `compute_control(t, state, x_ref, dt)` 함수만 정의해도 됩니다.
- 게인만 정의해도 됩니다. `K = [k1, k2, k3, k4]`, 입력은 `u = -K·[x - x_ref, x_dot, theta, theta_dot]`.

`template`으로 시작하는 이름과 프로그램 파일 이름은 채점 대상에서 제외됩니다.

### 5.3 내장 제어기·채점 기준 수정

| 바꿀 것 | 파일 |
| --- | --- |
| 내장 비교 제어기 | `csim/builtin.py` |
| 플랜트 모델 | `csim/plant.py` |
| 시나리오와 점수 | `csim/engine.py` |
| 판정 기준 | `csim/verdict.py` |

수정한 뒤에는 7절의 테스트를 실행하십시오.

## 6. Timeout과 오류 처리, 결과 파일

### 6.1 판정 기준

모든 화면, CSV, 로그, 보고서는 `csim/verdict.py`에서 정한 같은 값을 사용합니다.

| 판정 | 조건 |
| --- | --- |
| `PASS` | 80점 이상이고 아래 경고 조건이 하나도 없음 |
| `WARN` | 70점 이상 80점 미만, 또는 70점 이상인데 일부 시나리오가 실패·기준 미달, 또는 각도 부호를 자동 보정해 채점 |
| `FAIL` | 70점 미만, 또는 제어기가 NaN/Inf를 출력 |
| `TIMEOUT` | 제한시간 초과 |
| `ERROR` | 문법·로드 오류, 제어기 예외, 작업 프로세스 비정상 종료, 메모리 상한 초과 |

- 실시간 개별 실행은 시나리오 1개만 보므로 점수가 없습니다. 그 시나리오의 수렴 기준을 만족하면 `PASS`, 아니면 `FAIL`, 예외는 `ERROR`, 시간 초과는 `TIMEOUT`입니다.
- 시뮬레이션 도중 예외가 난 파일은 `ERROR`이지만, 예외 전에 완료한 시나리오 점수는 남습니다.

### 6.2 제한시간과 격리

- 제어기 파일마다 새 프로세스를 만듭니다. 한 제어기가 멈추거나 죽거나 공용 모듈을 바꿔도 다음 파일에 영향이 없습니다.
- 제한시간(기본 30초)은 파일 로드부터 채점 끝까지의 합계입니다. 넘으면 그 프로세스와 자식 프로세스를 강제 종료하고 다음 파일로 넘어갑니다.
- 개별 실행에는 두 제한이 있습니다. 제어 입력 1회 계산은 2초, 실행 중 제어기 계산 시간의 누적은 설정한 제한시간입니다.
- 프로세스 시작에 60초 넘게 걸리면 `ERROR`로 기록합니다.
- Windows에서는 작업 프로세스의 메모리를 2 GB로 제한합니다. 채점 프로그램을 강제 종료해도 작업 프로세스는 함께 종료됩니다.

> **주의:** 프로세스 격리는 멈춤과 오류를 막는 장치이지 보안 장치가 아닙니다. 학생 코드는 현재 사용자 권한으로 파일을 읽고 쓰거나 네트워크에 접속할 수 있습니다. 믿을 수 없는 코드는 가상 컴퓨터나 별도 계정에서 채점하십시오.

### 6.3 결과 파일과 로그

| 파일 | 내용 |
| --- | --- |
| CSV | 26개 열, UTF-8(BOM)이라 Excel에서 바로 열립니다. `상태` 열이 판정입니다. `=`, `+` 등으로 시작하는 문자열은 수식 실행을 막기 위해 앞에 `'`가 붙습니다. |
| 보고서(`.md`) | 판정별 개수와 파일별 판정 표 |
| `logs/run_날짜_시각.log` | 실행(일괄, 순차, 즉시 채점, 로드 실패) 1회당 1개. 시작 설정, 파일별 `status=`, 점수, 소요 시간, 오류 traceback, 학생 코드의 `print` 출력(최대 4000자), 종료 요약 |

로그는 파일 하나를 처리할 때마다 바로 저장됩니다. 로그와 CSV에는 학번과 이름이 들어가므로 공유에 주의하십시오. 로그는 자동으로 지우지 않습니다.

## 7. 테스트

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

```powershell
.\.venv\Scripts\python.exe -m pytest
```

전체 테스트는 약 6분 걸립니다. GUI 테스트가 창을 잠깐 만들 수 있습니다. GUI를 빼려면 `-m "not gui"`를 붙입니다.

| 파일 | 확인하는 것 |
| --- | --- |
| `tests/test_verdict.py` | 판정 경계값, 비정상 판정에 `PASS`·`정상` 표현이 없는지 |
| `tests/test_isolation.py` | 정상·무한루프·시간 초과·예외 제어기, 메모리 폭주, 자식 프로세스·핸들 정리, 강제 종료 |
| `tests/test_batch.py` | 일부가 실패해도 일괄 실행 완료, CSV·로그·보고서·명령줄 판정 일치 |
| `tests/test_remote_controller.py` | 개별 실행용 격리 제어기 |
| `tests/test_regression.py` | 수정 전 프로그램과 점수·지표 일치, 템플릿, 유사도 검사 |
| `tests/test_personalized_plant.py` | 학번별 개인화 플랜트, 명단 대조 |
| `tests/test_template_generator.py` | 템플릿 생성기 ZIP에 채점 가이드가 들어가는지, 가이드 점수표가 채점 코드와 같은지 (zip 검사는 node 필요) |
| `tests/test_ai_and_security.py` | AI 진단·리포트, 정적 보안 검사, 의존성 점검, 생성형 AI 전송 시 동의·가명 처리·키 헤더 |
| `tests/test_gui.py`, `tests/test_gui_actions.py` | GUI 판정 표시와 버튼 동작 |

프로세스 격리 테스트(`tests/test_isolation.py`) 중 Windows 작업 객체(Job Object)를 확인하는 3건은 다른 운영체제에서 자동으로 건너뜁니다. Linux(Ubuntu, Python 3.12, 가상 화면)에서 전체 테스트를 실행하면 123개 통과, 3개 건너뜀이었습니다. 이 프로그램은 Windows 10/11에서 쓰도록 만들었습니다.

AI 실험 결과(`docs/`)는 `python tools/run_ai_experiments.py`로 다시 만들 수 있고, AI를 어떻게 활용했는지는 [docs/AI_USAGE_LOG.md](docs/AI_USAGE_LOG.md)에 기록합니다.

## 8. 문제 해결

| 증상 | 해결 |
| --- | --- |
| `py`/`python`을 찾을 수 없음 | Python을 다시 설치하며 **Add python.exe to PATH** 선택 |
| `No module named 'numpy'` | 3절의 `pip install`을 실행했는지, `.venv\Scripts\python.exe`로 실행했는지 확인 |
| `No module named 'tkinter'` | Python 설치 프로그램에서 **Modify** 후 **tcl/tk and IDLE** 선택 |
| `pip install` 실패 | 인터넷·프록시 확인. 학교망에서 막히면 다른 망에서 설치 |
| 정상 제어기가 `TIMEOUT` | 느린 컴퓨터이면 `--timeout 60` 처럼 늘리기. 제어기 안에서 매번 무거운 계산을 하는지 확인 |
| 첫 파일이 유난히 느림 | 백신이 새 Python 프로세스를 검사하는 경우가 있습니다 |
| CSV 저장 실패 | Excel에서 같은 파일을 열고 있으면 닫기 |
| 학생 코드의 `plt.show()` | 채점 중에는 창이 뜨지 않습니다 |
| 학생 코드의 `input()` | 입력을 받을 수 없어 `ERROR` |

## 9. 폴더 구조

```text
Control_Simulator/
├─ folder_batch_simulator.py          일괄 채점 실행 파일
├─ inverted_pendulum_evaluator_v4.py  개별 채점 실행 파일
├─ template_ss.py / template_bode.py / template_rootlocus.py   학생 배포용 템플릿
├─ csim/                              공통 코드
│  ├─ engine.py      시나리오·점수·파일 검색
│  ├─ verdict.py     판정 (유일한 기준)
│  ├─ runner.py      격리 실행, 제한시간
│  ├─ isolation.py   프로세스 트리 관리
│  ├─ worker.py      작업 프로세스
│  ├─ adapter.py     학생 파일 로드
│  ├─ reporting.py   CSV·로그·보고서
│  ├─ plagiarism.py  유사도 검사
│  ├─ plant.py / filters.py / builtin.py   모델·필터·내장 제어기
│  └─ gui_batch.py / gui_single.py / gui_common.py / plotting.py   화면
├─ tests/                             pytest
├─ test_submissions/                  가상 제출물 6개
├─ tools/                             가상 제출물 생성, AI 실험 재현, 발표자료 생성
└─ docs/                              AI 실험 결과(재생성 가능), AI 활용 기록
```

원본 작업 폴더에는 이 밖에 `student/`(제출물), `legacy/`(이전 버전), `logs/`, `dist/`가 있을 수 있습니다. 배포 패키지에는 넣지 않습니다.

