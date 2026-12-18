# Phase 9o·9p 위치 일반화 실험과 MuJoCo 재생 자료

[위치 실험](phase09_range.md) · [다섯 과거 장면](phase09_range_legacy.md) · [정책 비교](phase09_range_hybrid.md) · [채택 판단](../DECISIONS.md)

## Ubuntu MuJoCo Viewer

로컬 작업 폴더에서 아래 명령 중 하나를 실행한다. 설치된 MuJoCo 3.3.7과 기존 `lerobot/so101-tabletop-mujoco` 자산의 리비전 `4684f500b94d07194f2c860314c4e27cb9349e8c`를 사용한다. 기본 자산 경로는 `~/.cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots/` 아래 해당 리비전이다. 다른 곳에 있으면 `--assets`로 지정한다.

```bash
cd /home/rokey/SO101-Robot-Learning
./.venv/bin/python research/phase09_range_viewer.py --seed 3114026
./.venv/bin/python research/phase09_range_viewer.py --seed 53
./.venv/bin/python research/phase09_range_viewer.py --seed 3121008 --policy goal_history
./.venv/bin/python research/phase09_range_viewer.py --seed 3122020 --policy goal
```

첫 예시는 위치를 모두 바꾼 9o D의 성공이다. 둘째는 물리 안착 이후 시간 초과다. 셋째에서 3과 4를 누르고 각각 P로 이동하면 지지 실패와 평균 이력 적용 후 완료를 비교할 수 있다. 마지막 예시는 하강 거부다. 인수 없이 실행하면 9p A의 3121000 고전 FSM으로 시작한다.

| 조작 | 기능 |
|---|---|
| B | oA → oB → oC → oD → pA → pB → 3a → 3b 순환 |
| A / S | 이전 / 다음 시드 |
| M | 3a 진입, 이후 동일 시드의 3a ↔ 3b 전환 |
| 1 / 2 / 3 / 4 | FSM / ACT 집게 / Goal BC / Goal BC 평균 이력. 두 p 그룹에서만 제어기 전환 가능 |
| Y / N | 현재 조건·정책에서 다음 완료 / 실패. 사전 검사와 해당 결과가 없는 그룹은 안내 표시 |
| G / L / V / P / J / H | 파지 / 인양 / 운반 / 배치 / 안착 확인 / HOME 직전. 미진입 구간은 건너뛰지 않음 |
| T / W / F | 상단 / 손목 / 마우스 자유 카메라. 왼쪽 드래그로 회전, 오른쪽으로 이동, 휠로 확대·축소 |
| [ / ] | 0.25, 0.5, 1, 2, 4배속 |
| Space / R / X | 일시정지·계속 / 처음부터 / 종료 판정 |

화면의 **KAGGLE REPLAY**는 실제 Kaggle 연속 실행의 저장 상태 재생이다. 실시간 정책 추론과 물리 재적분을 하지 않는다. 마지막 장면에서 멈춘다. 0초에 멈춘 기록은 명령이 없는 경우다. 신호가 없는 초기 화면의 힘은 0으로 표시된다. `Bin origin`은 목표 통 원점이며 물체·통 좌표는 표시와 채점용이다. `HOME pose`는 최종 자세 조건이고 `Complete`는 종료 절차까지 평가한다.

## 원본 실행

네 비공개 CPU Notebook은 모두 저장 버전 1이며 `COMPLETE`와 출력 파일을 확인했다. 버전별 Kaggle 웹 출력 탭은 해당 계정 권한이 필요하다. 인터넷, GPU와 TPU는 꺼져 있다. 3개 물리 실행은 Python 3.13.18, MuJoCo 3.3.7, NumPy 2.1.3, PyTorch 2.11.0+cpu와 CPU 작업자 3개를 썼다. 작업별 입력은 [설정](../results/phase09-range-v1/notebooks.json)에 있다. 입력 `scale-gpu`는 기존 저장 출력이다.

| 실행·버전 | 범위 | Kaggle 출력 위치 |
|---|---|---|
| [positions v1](https://www.kaggle.com/code/geekdele/so101-phase09-positions/versions/1) | 9o 120 + 3a 5 + 3b 5 | `/kaggle/working/` 아래 물리 실행 파일 |
| [paired1 v1](https://www.kaggle.com/code/geekdele/so101-phase09-paired1/versions/1) | 9p 30배치 × 4 | `/kaggle/working/` 아래 물리 실행 파일 |
| [paired2 v1](https://www.kaggle.com/code/geekdele/so101-phase09-paired2/versions/1) | 9p 나머지 30배치 × 4 | `/kaggle/working/` 아래 물리 실행 파일 |
| [range-context v1](https://www.kaggle.com/code/geekdele/so101-phase09-range-context/versions/1) | 저장 기록·Train 입력 대조 | `/kaggle/working/context.csv`, `/kaggle/working/context.json` |

세 물리 실행의 공통 출력은 `/kaggle/working/trials.csv`, `events.csv`, `runtime.json`, `worker0.csv`~`worker2.csv`, `<track>.npz`와 이를 묶은 `traces.zip`이다. [시도 표](../results/phase09-range-v1/trials.csv)에서 `batch`는 버전 표의 실행 이름, `track`은 NPZ의 확장자 앞 파일명, `archive`는 해당 로컬 묶음이다. 예를 들어 3114026은 positions v1의 `/kaggle/working/oD_3114026_fsm.npz`다. 가중치와 매 적분 명령 원본의 보관처는 Kaggle이다. 로컬 그림, 분석표와 재생 파일은 이 결과로 만든 파생물이다.

- 저장 셀 103개씩과 마지막 분석의 2개를 제출본과 각각 대조했다. `source_sha256`은 각 셀의 소스를 연결하고 양끝 공백을 제거한 다음 줄바꿈 하나로 셀을 이어 UTF-8로 해시한 값이다. [원본·묶음 해시](../results/phase09-range-v1/runs.json)는 재생 파일까지 연결한다.
- [원본 검사](../research/phase09_range_archive.py)에서 실제 적분 명령 2,820,500개와 초기 조건, 시각, 전이와 채점을 대조했다. 365개 작업 중 190개가 명령을 실행했고 나머지 175개가 출발 전 중단됐다. 별도로 3b 5개는 관측 장면만 남겼다.
- 재생 NPZ의 `time, state, q, velocity, cube`는 초기부터 마지막까지 N+1개이며 관절 6개는 rad 및 rad/s, 큐브는 XYZ(m)와 wxyz다. `bin`은 고정 7차원 자세다. `command, sensor, audit`는 N개 구간의 마지막 6축 목표, 좌우 힘·하중(N), 양쪽 접촉·인양·안착·HOME 표본 조건이다. 관절과 물체, 명령, 힘은 재생용 float32로 줄였다. 시뮬레이터의 원본 명령 전체 해시를 압축 전에 계산했다. 저장 포즈에 `mj_forward`를 사용하며 영상이나 가중치가 필요 없다.

## 재현과 검증

기존 [goal-viewer v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-viewer/versions/1)의 Notebook과 메타데이터를 `SOURCE` 폴더에 준비한다. 같은 버전과 기존 입력 출력의 해시를 확인하고, 중복 실행 전 활성 작업과 저장 결과를 먼저 조회한다. `phase09_range_notebook.py`는 소스만 생성한다. 재실행이 필요할 때에만 원래 저장본을 보존한 별도 비공개 CPU 실행에서 첫 세 작업을 수행하고, 마지막 분석은 두 paired 실행과 goal-bc의 저장 출력을 읽는다.

```bash
for batch in positions paired1 paired2 range-context; do
  ./.venv/bin/python research/phase09_range_notebook.py "$SOURCE" "$OUTPUT/$batch" "$batch"
done
```

출력 회수 시 각 `geekdele/so101-phase09-<batch>/1`에 `kaggle kernels output`의 파일 필터를 적용한다. 원본 확인용 임시 `RAW` 경로의 `positions`, `paired1`, `paired2` 하위에 각각 trials.csv, events.csv, runtime.json, traces.zip을 둔다. context.csv·json은 결과 폴더에 원본대로 둔다. 원본을 다시 받을 필요 없이 저장소의 CSV와 ZIP만으로도 아래 두 번째 명령부터 실행할 수 있다. 그래프는 한글 글꼴이 필요하다.

```bash
./.venv/bin/python research/phase09_range_archive.py "$RAW"
./.venv/bin/python research/phase09_range_report.py
./.venv/bin/python research/phase09_range_plots.py
./.venv/bin/python research/phase09_range_viewer.py --check
./.venv/bin/python research/phase09_goal_viewer.py --check
source /opt/ros/jazzy/setup.bash
PYTHONPATH="scripts:$PYTHONPATH" ./.venv/bin/python -m unittest discover -s tests -v
```

Ubuntu에서 새 Viewer의 저장 궤적 370개와 기존 9p Viewer의 14개 종료 좌표를 확인했다. 전체 단위·회귀 테스트 218개가 통과했다. 이 로컬 환경은 ROS 2 Jazzy와 기존 의존성 외에 임시 Python 경로로 rosbags, pandas, OpenCV를 제공했다. 가중치 로딩이나 재학습은 하지 않았다.

### 재생기 변경과 검증 범위

처음에는 기존 9p 창의 비동기 표시 방식을 재사용했다. 자동 순회는 통과했지만 외부 키 입력을 연달아 보낸 별도 화면 시험에서 같은 프레임이 반복되고 메인 스레드는 MuJoCo 3.3.7의 `set_texts`에서 대기했다. 기존 9n과 9p 전용 재생기는 그대로 두고 새 재생기에서 GLFW 2.11.1 이벤트 처리와 MuJoCo의 `mjv_updateScene`, `mjr_render`, `mjr_overlay` 호출을 한 스레드에서 순서대로 처리한다. 숫자 키가 로봇 형상 표시를 바꾸지 않는다.

수정 후 Ubuntu 데스크톱에서 `--check`를 다시 실행해 370개 모두를 대조했다. 추가로 격리된 X 화면에서 실제 창에 키 입력을 보내 3121008의 3번 지지 실패와 4번 엄격 완료, 2번 재시작·일시정지, 3b 시드 11 상단 화면과 창 종료를 확인했다. 스크립트에 의한 입력 확인이며 사용자의 수동 검증은 남아 있다.

## 로컬 파일과 GitHub

### 보고서와 규약

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 결과·재생 파일 추적 범위 | `/home/rokey/SO101-Robot-Learning/.gitignore` | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) |
| 실행 규약 | `/home/rokey/SO101-Robot-Learning/AGENTS.md` | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| 능력 판정 | `/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md` | [CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) |
| 채택 판단 | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| 대조 설계 | `/home/rokey/SO101-Robot-Learning/DESIGN.md` | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| 실험 목록 | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| 남은 한계 | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| 채점 경계 | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) |
| 빠른 시작 | `/home/rokey/SO101-Robot-Learning/README.md` | [README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) |
| 연구 요약 | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |
| 기존 설계와 연결 | `/home/rokey/SO101-Robot-Learning/reports/phase09_randomized.md` | [phase09_randomized.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_randomized.md) |
| 9o 위치 요인 | `/home/rokey/SO101-Robot-Learning/reports/phase09_range.md` | [phase09_range.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_range.md) |
| 재현 및 파일 색인 | `/home/rokey/SO101-Robot-Learning/reports/phase09_range_files.md` | [phase09_range_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_range_files.md) |
| 9p 독립 평가 | `/home/rokey/SO101-Robot-Learning/reports/phase09_range_hybrid.md` | [phase09_range_hybrid.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_range_hybrid.md) |
| 과거 다섯 배치 | `/home/rokey/SO101-Robot-Learning/reports/phase09_range_legacy.md` | [phase09_range_legacy.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_range_legacy.md) |

### 구현과 검증

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| Kaggle 폐루프 계측 | `/home/rokey/SO101-Robot-Learning/research/phase09_range.py` | [phase09_range.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_range.py) |
| 명령 검증과 재생 자료 | `/home/rokey/SO101-Robot-Learning/research/phase09_range_archive.py` | [phase09_range_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_range_archive.py) |
| 동결 입력 대조 | `/home/rokey/SO101-Robot-Learning/research/phase09_range_context.py` | [phase09_range_context.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_range_context.py) |
| 시드와 배치 규약 | `/home/rokey/SO101-Robot-Learning/research/phase09_range_layout.py` | [phase09_range_layout.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_range_layout.py) |
| 비공개 CPU 소스 작성 | `/home/rokey/SO101-Robot-Learning/research/phase09_range_notebook.py` | [phase09_range_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_range_notebook.py) |
| 그래프 생성 | `/home/rokey/SO101-Robot-Learning/research/phase09_range_plots.py` | [phase09_range_plots.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_range_plots.py) |
| 채점표 재구성 | `/home/rokey/SO101-Robot-Learning/research/phase09_range_report.py` | [phase09_range_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_range_report.py) |
| 통합 재생기 | `/home/rokey/SO101-Robot-Learning/research/phase09_range_viewer.py` | [phase09_range_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_range_viewer.py) |
| 실험 규약과 재생 회귀 | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_range.py` | [test_phase09_range.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_range.py) |

### 결과와 그래프

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 정책과 대조 조건 | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/comparison.png` | [comparison.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/comparison.png) |
| 실패 분포 | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/failures.png` | [failures.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/failures.png) |
| 거리 및 방위각 | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/polar.png` | [polar.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/polar.png) |
| 위치별 완료율 | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/workspace.png` | [workspace.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/workspace.png) |
| 이력 보정 전후 동일 배치 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/closure_effect.csv` | [closure_effect.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/closure_effect.csv) |
| 입력 범위 진단 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/context.csv` | [context.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/context.csv) |
| Train 17개와 모델 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/context.json` | [context.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/context.json) |
| 대응 비교와 불일치 시드 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/discordance.csv` | [discordance.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/discordance.csv) |
| 상태 순서·지연 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/events.csv` | [events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/events.csv) |
| 중단 원인별 시드 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/failures.csv` | [failures.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/failures.csv) |
| 오차·힘·시간 분포 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/gauges.csv` | [gauges.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/gauges.csv) |
| 9c 기록과 대조 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/legacy.csv` | [legacy.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/legacy.csv) |
| 소스·버전 및 회수 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/notebooks.json` | [notebooks.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/notebooks.json) |
| 초기 조건·명령 대조 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/pairs.csv` | [pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/pairs.csv) |
| 전체·조건부 분모 및 95% 구간 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/rates.csv` | [rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/rates.csv) |
| 환경·모델·재생 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/runs.json` | [runs.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/runs.json) |
| 통 모양별 결과 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/shapes.csv` | [shapes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/shapes.csv) |
| 위치 구간별 결과 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/spatial.csv` | [spatial.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/spatial.csv) |
| 실험별 채점 합계 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/summary.json` | [summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/summary.json) |
| 상태별 계산 시간 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/timing.csv` | [timing.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/timing.csv) |
| 모든 개별 시행·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-range-v1/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-range-v1/trials.csv) |

### 30Hz 재생용 묶음

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 3a fsm · 11~71 (5건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/3a_fsm_0.zip` | [3a_fsm_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/3a_fsm_0.zip) |
| 3b fsm · 11~71 (5건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/3b_fsm_0.zip` | [3b_fsm_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/3b_fsm_0.zip) |
| oA fsm · 3111000~3111005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oA_fsm_0.zip` | [oA_fsm_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oA_fsm_0.zip) |
| oA fsm · 3111006~3111011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oA_fsm_1.zip` | [oA_fsm_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oA_fsm_1.zip) |
| oA fsm · 3111012~3111017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oA_fsm_2.zip` | [oA_fsm_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oA_fsm_2.zip) |
| oA fsm · 3111018~3111023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oA_fsm_3.zip` | [oA_fsm_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oA_fsm_3.zip) |
| oA fsm · 3111024~3111029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oA_fsm_4.zip` | [oA_fsm_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oA_fsm_4.zip) |
| oB fsm · 3112000~3112005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oB_fsm_0.zip` | [oB_fsm_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oB_fsm_0.zip) |
| oB fsm · 3112006~3112011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oB_fsm_1.zip` | [oB_fsm_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oB_fsm_1.zip) |
| oB fsm · 3112012~3112017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oB_fsm_2.zip` | [oB_fsm_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oB_fsm_2.zip) |
| oB fsm · 3112018~3112023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oB_fsm_3.zip` | [oB_fsm_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oB_fsm_3.zip) |
| oB fsm · 3112024~3112029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oB_fsm_4.zip` | [oB_fsm_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oB_fsm_4.zip) |
| oC fsm · 3113000~3113005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oC_fsm_0.zip` | [oC_fsm_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oC_fsm_0.zip) |
| oC fsm · 3113006~3113011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oC_fsm_1.zip` | [oC_fsm_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oC_fsm_1.zip) |
| oC fsm · 3113012~3113017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oC_fsm_2.zip` | [oC_fsm_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oC_fsm_2.zip) |
| oC fsm · 3113018~3113023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oC_fsm_3.zip` | [oC_fsm_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oC_fsm_3.zip) |
| oC fsm · 3113024~3113029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oC_fsm_4.zip` | [oC_fsm_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oC_fsm_4.zip) |
| oD fsm · 3114000~3114005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oD_fsm_0.zip` | [oD_fsm_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oD_fsm_0.zip) |
| oD fsm · 3114006~3114011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oD_fsm_1.zip` | [oD_fsm_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oD_fsm_1.zip) |
| oD fsm · 3114012~3114017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oD_fsm_2.zip` | [oD_fsm_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oD_fsm_2.zip) |
| oD fsm · 3114018~3114023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oD_fsm_3.zip` | [oD_fsm_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oD_fsm_3.zip) |
| oD fsm · 3114024~3114029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/oD_fsm_4.zip` | [oD_fsm_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/oD_fsm_4.zip) |
| pA act · 3121000~3121005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_act_0.zip` | [pA_act_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_act_0.zip) |
| pA act · 3121006~3121011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_act_1.zip` | [pA_act_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_act_1.zip) |
| pA act · 3121012~3121017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_act_2.zip` | [pA_act_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_act_2.zip) |
| pA act · 3121018~3121023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_act_3.zip` | [pA_act_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_act_3.zip) |
| pA act · 3121024~3121029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_act_4.zip` | [pA_act_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_act_4.zip) |
| pA fsm · 3121000~3121005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_fsm_0.zip` | [pA_fsm_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_fsm_0.zip) |
| pA fsm · 3121006~3121011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_fsm_1.zip` | [pA_fsm_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_fsm_1.zip) |
| pA fsm · 3121012~3121017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_fsm_2.zip` | [pA_fsm_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_fsm_2.zip) |
| pA fsm · 3121018~3121023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_fsm_3.zip` | [pA_fsm_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_fsm_3.zip) |
| pA fsm · 3121024~3121029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_fsm_4.zip` | [pA_fsm_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_fsm_4.zip) |
| pA goal · 3121000~3121005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_0.zip` | [pA_goal_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_0.zip) |
| pA goal · 3121006~3121011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_1.zip` | [pA_goal_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_1.zip) |
| pA goal · 3121012~3121017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_2.zip` | [pA_goal_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_2.zip) |
| pA goal · 3121018~3121023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_3.zip` | [pA_goal_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_3.zip) |
| pA goal · 3121024~3121029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_4.zip` | [pA_goal_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_4.zip) |
| pA goal_history · 3121000~3121005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_history_0.zip` | [pA_goal_history_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_history_0.zip) |
| pA goal_history · 3121006~3121011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_history_1.zip` | [pA_goal_history_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_history_1.zip) |
| pA goal_history · 3121012~3121017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_history_2.zip` | [pA_goal_history_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_history_2.zip) |
| pA goal_history · 3121018~3121023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_history_3.zip` | [pA_goal_history_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_history_3.zip) |
| pA goal_history · 3121024~3121029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pA_goal_history_4.zip` | [pA_goal_history_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pA_goal_history_4.zip) |
| pB act · 3122000~3122005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_act_0.zip` | [pB_act_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_act_0.zip) |
| pB act · 3122006~3122011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_act_1.zip` | [pB_act_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_act_1.zip) |
| pB act · 3122012~3122017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_act_2.zip` | [pB_act_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_act_2.zip) |
| pB act · 3122018~3122023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_act_3.zip` | [pB_act_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_act_3.zip) |
| pB act · 3122024~3122029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_act_4.zip` | [pB_act_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_act_4.zip) |
| pB fsm · 3122000~3122005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_fsm_0.zip` | [pB_fsm_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_fsm_0.zip) |
| pB fsm · 3122006~3122011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_fsm_1.zip` | [pB_fsm_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_fsm_1.zip) |
| pB fsm · 3122012~3122017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_fsm_2.zip` | [pB_fsm_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_fsm_2.zip) |
| pB fsm · 3122018~3122023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_fsm_3.zip` | [pB_fsm_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_fsm_3.zip) |
| pB fsm · 3122024~3122029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_fsm_4.zip` | [pB_fsm_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_fsm_4.zip) |
| pB goal · 3122000~3122005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_0.zip` | [pB_goal_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_0.zip) |
| pB goal · 3122006~3122011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_1.zip` | [pB_goal_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_1.zip) |
| pB goal · 3122012~3122017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_2.zip` | [pB_goal_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_2.zip) |
| pB goal · 3122018~3122023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_3.zip` | [pB_goal_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_3.zip) |
| pB goal · 3122024~3122029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_4.zip` | [pB_goal_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_4.zip) |
| pB goal_history · 3122000~3122005 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_history_0.zip` | [pB_goal_history_0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_history_0.zip) |
| pB goal_history · 3122006~3122011 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_history_1.zip` | [pB_goal_history_1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_history_1.zip) |
| pB goal_history · 3122012~3122017 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_history_2.zip` | [pB_goal_history_2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_history_2.zip) |
| pB goal_history · 3122018~3122023 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_history_3.zip` | [pB_goal_history_3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_history_3.zip) |
| pB goal_history · 3122024~3122029 (6건) | `/home/rokey/SO101-Robot-Learning/figures/phase09/range/pB_goal_history_4.zip` | [pB_goal_history_4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/range/pB_goal_history_4.zip) |
