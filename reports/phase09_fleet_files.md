# Phase 9o · 실험 경로와 재현

2026-12-19 · [단독 시험](phase09_fleet.md) · [다중 시험](phase09_fleet_sequence.md) · [결정](../DECISIONS.md)

모든 버전은 Kaggle 비공개 CPU에서 실행했다. GPU와 인터넷은 사용하지 않았다. 버전별 소스는 비공개 저장본이 기준이며, 저장소의 실행 소스는 v3의 본 시험과 v4의 진단에 대응한다. v1·v2는 각 버전의 Notebook에 내장된 원래 코드로 재현해야 한다. `summary.json`에서 내려받은 소스 셀과 실행 중 수집한 파일 해시를 대조한다. 공통 선행 마운트는 `geekdele/so101-phase09-scene-check`, `geekdele/so101-phase09-region-test`, `geekdele/so101-phase09-stable-reach`다. 기존 깊이 분류기와 모델은 해당 마운트에 유지한다.

| Kaggle 실행 | 목적 | 측정 및 기록 경로 |
|---|---|---|
| [v1](https://www.kaggle.com/code/geekdele/so101-phase09-fleet/versions/1) | 개발 240 | `/kaggle/working/{trials.csv,tracks.csv,proposals.csv,fleet.json}`, `/kaggle/working/fleet_<seed>.npz` |
| [v2](https://www.kaggle.com/code/geekdele/so101-phase09-fleet/versions/2) | 개발 30쌍 중 보완 조건 | 동일한 네 파일과 `/kaggle/working/fleet.zip` |
| [v3](https://www.kaggle.com/code/geekdele/so101-phase09-fleet/versions/3) | 독립 720, 회귀 5, 별도 개발 20 | 동일한 네 파일과 `/kaggle/working/fleet.zip` |
| [v4](https://www.kaggle.com/code/geekdele/so101-phase09-fleet/versions/4) | 기존 개발 11건 재현과 후퇴·첫 하강 접촉 진단 | `/kaggle/working/{clearance.csv,counterpart.csv,offending_contact.csv,clearance.json}` |

## 검증과 재현

저장된 버전을 조회하여 제출 없이 결과를 검증하는 절차다. 실행 환경에는 인증된 Kaggle CLI, NumPy, Matplotlib, SciPy와 기존 MuJoCo Viewer 환경을 사용한다. `phase09_fleet_report.py`를 실행하면 이미 같은 파일명이 있는 곳에 결과를 다시 집계하므로 원본 보존이 필요한 경우 별도 작업 복제본에서 실행한다.

```bash
cd /home/rokey/SO101-Robot-Learning/
work=$(mktemp -d)
ref=geekdele/so101-phase09-fleet
for v in 1 2 3 4
do
    kaggle kernels pull "$ref/$v" -m -p "$work/src$v"
    kaggle kernels files "$ref/$v"
    kaggle kernels output "$ref/$v" -p "$work/out$v" --file-pattern '^(trials[.]csv|tracks[.]csv|proposals[.]csv|fleet[.]json|fleet[.]zip|fleet_320030[18][.]npz|clearance[.](csv|json)|counterpart[.]csv|offending_contact[.]csv)$'
done
./.venv/bin/python research/phase09_fleet_report.py "$work"
./.venv/bin/python -m unittest discover -s tests -p 'test_phase09_fleet*.py'
./.venv/bin/python research/phase09_fleet_viewer.py --check
./.venv/bin/python research/phase09_fleet_viewer.py
```

최종 실행본을 새로 조립할 때는 이전 [goal-viewer v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-viewer/versions/1)을 바탕으로 다음 명령을 사용한다. 조립만으로 제출하지 않는다. 저장 버전의 소스를 그대로 확인하려면 위 `pull`을 사용한다.

```bash
kaggle kernels pull geekdele/so101-phase09-goal-viewer/1 -m -p "$work/base"
python3 research/phase09_fleet_notebook.py "$work/base" "$work/test" test block can brick glasses dark_case pen yellow_tube pink_bar
python3 research/phase09_fleet_notebook.py "$work/base" "$work/clearance" clearance
```

## 로컬 Viewer 키

처음에는 일시정지한다. 모든 기록은 30Hz 저장 프레임과 종료 시점에 대응한다. 원본 물리 관절·자유 물체 좌표를 그리는 재생기다. 새 물리 명령을 적분하거나 실시간 정책을 호출하지 않는다. 단일 정지 프레임은 명령 없이 끝난 시험이다.

| 키 | 기능 |
|---|---|
| Space, R, X | 재생/정지, 처음부터 재생, 끝 표시 |
| A/S, B | 이전/다음 장면, 다음 종류 |
| M, Q | 여러 물체 장면, 두 물체 중 첫 작업을 진행한 장면 |
| Y, N | 첫 과제 완료, 움직인 미완료 장면 |
| G/L/V/P/J/H | 폐쇄, 인양, 이송, 배치, 안착 확인, HOME 직전 |
| F/T/W | 자유 카메라, 상단, 손목 |
| [ 와 ] | 배속 조절 |
| O | 주황색 추정 중심, 자주색 계획 경유점, 청록색 실제 물체 중심 이동 궤적 |
| Esc | 종료 |

`Observation`은 최초 관측 추정 위치이며 `Audit`은 해당 시점 물체의 채점용 위치다. 화면에 나타나는 관측 ID는 장면 내부에서만 유효하다. 명령 없이 끝난 관측과 실제 구동을 구별한다. 두 물체 과제 표시는 1/2와 둘째 동작 보류를 구분해 보여준다. 대표 기록 선택은 [CSV](../results/phase09-fleet-v1/replay.csv)에 남겼다. 동작 시간을 줄이거나 성공 궤적을 합성하지 않았다. 입력 영상, 원본 가중치, 나머지 개별 궤적은 Kaggle을 기준으로 한다.

## 산출물 색인

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 실험 보고서 | `/home/rokey/SO101-Robot-Learning/reports/phase09_fleet.md` | [phase09_fleet.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_fleet.md) |
| 지정 선택과 순차 작업의 선행 조건 | `/home/rokey/SO101-Robot-Learning/reports/phase09_fleet_sequence.md` | [phase09_fleet_sequence.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_fleet_sequence.md) |
| 버전과 파일 색인 | `/home/rokey/SO101-Robot-Learning/reports/phase09_fleet_files.md` | [phase09_fleet_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_fleet_files.md) |
| 고정 시드와 주문별 첫 대상 비교 | `/home/rokey/SO101-Robot-Learning/research/phase09_fleet_protocol.py` | [phase09_fleet_protocol.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_protocol.py) |
| 단일 장면 실행과 채점 및 측정 기록 | `/home/rokey/SO101-Robot-Learning/research/phase09_fleet.py` | [phase09_fleet.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet.py) |
| 목표 형상, 독립 프리뷰와 인양 평가 | `/home/rokey/SO101-Robot-Learning/research/phase09_fleet_policy.py` | [phase09_fleet_policy.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_policy.py) |
| 적재 형상 외곽, 해제와 후퇴, 안착 평가 | `/home/rokey/SO101-Robot-Learning/research/phase09_fleet_place.py` | [phase09_fleet_place.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_place.py) |
| 두 물체 조건의 추가 안전 검사와 재관측 | `/home/rokey/SO101-Robot-Learning/research/phase09_fleet_sequence.py` | [phase09_fleet_sequence.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_sequence.py) |
| 비공개 CPU 노트북 생성 | `/home/rokey/SO101-Robot-Learning/research/phase09_fleet_notebook.py` | [phase09_fleet_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_notebook.py) |
| 버전 대조, 결과 집계, 그림 및 재생 기록 추출 | `/home/rokey/SO101-Robot-Learning/research/phase09_fleet_report.py` | [phase09_fleet_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_report.py) |
| 로컬 MuJoCo 재생 | `/home/rokey/SO101-Robot-Learning/research/phase09_fleet_viewer.py` | [phase09_fleet_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_viewer.py) |
| 프로토콜 및 산출물 회귀 테스트 | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_fleet.py` | [test_phase09_fleet.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_fleet.py) |
| dev · 장면별 성공과 중단 사유 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/dev_trials.csv` | [dev_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/dev_trials.csv) |
| dev · 시점별 추정 트랙 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/dev_tracks.csv` | [dev_tracks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/dev_tracks.csv) |
| dev · 파지 후보 및 거부 원인 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/dev_proposals.csv` | [dev_proposals.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/dev_proposals.csv) |
| dev · 실행 조건과 소스 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/dev_fleet.json` | [dev_fleet.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/dev_fleet.json) |
| shape · 장면별 성공과 중단 사유 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/shape_trials.csv` | [shape_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/shape_trials.csv) |
| shape · 시점별 추정 트랙 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/shape_tracks.csv` | [shape_tracks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/shape_tracks.csv) |
| shape · 파지 후보 및 거부 원인 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/shape_proposals.csv` | [shape_proposals.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/shape_proposals.csv) |
| shape · 실행 조건과 소스 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/shape_fleet.json` | [shape_fleet.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/shape_fleet.json) |
| test · 장면별 성공과 중단 사유 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/test_trials.csv` | [test_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/test_trials.csv) |
| test · 시점별 추정 트랙 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/test_tracks.csv` | [test_tracks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/test_tracks.csv) |
| test · 파지 후보 및 거부 원인 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/test_proposals.csv` | [test_proposals.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/test_proposals.csv) |
| test · 실행 조건과 소스 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/test_fleet.json` | [test_fleet.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/test_fleet.json) |
| 실행별 해시와 환경, 모드별 합계 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/summary.json` | [summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/summary.json) |
| 전체 및 단계 진입 분모, Wilson 구간 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/stages.csv` | [stages.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/stages.csv) |
| 개발 30쌍의 폭과 접촉, 유지 전환 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/paired.csv` | [paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/paired.csv) |
| 객체별 관측 대응과 오차 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/instances.csv` | [instances.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/instances.csv) |
| PCA와 최소 면적 사각형의 방향 비교 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/angles.csv` | [angles.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/angles.csv) |
| 접촉·상대 이동·계산량 분포 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/statistics.csv` | [statistics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/statistics.csv) |
| 조건별 비율과 95% 구간 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/rates.csv` | [rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/rates.csv) |
| 버전별 종료 사유 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/endpoints.csv` | [endpoints.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/endpoints.csv) |
| 선택된 재생 장면 대조표 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/replay.csv` | [replay.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/replay.csv) |
| 개발 폭 추정 및 유지 변화 | `/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/paired.png` | [paired.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/paired.png) |
| 독립 17종 단계별 결과 | `/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/funnel.png` | [funnel.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/funnel.png) |
| 네 물체 혼동행렬과 승인율 | `/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/selection.png` | [selection.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/selection.png) |
| 높이와 힘 표본 | `/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/motion.png` | [motion.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/motion.png) |
| 두 물체 성적과 잔류 하중 | `/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/occupied.png` | [occupied.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/occupied.png) |
| 검증된 대표 궤적 모음 | `/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/replay.zip) |
| 원통 및 접촉 채점 | `/home/rokey/SO101-Robot-Learning/research/phase09_fleet_clearance.py` | [phase09_fleet_clearance.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_clearance.py) |
| 원통 보수적 간격과 원시 진단 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/clearance.csv` | [clearance.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/clearance.csv) |
| 두 큐브 하강 오류 재현 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/counterpart.csv` | [counterpart.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/counterpart.csv) |
| 중단된 접촉 쌍과 법선력 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/offending_contact.csv` | [offending_contact.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/offending_contact.csv) |
| 추가 진단 실행 정보 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/clearance.json` | [clearance.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/clearance.json) |
| 후퇴 진단 통계와 제외 정보 | `/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/diagnostic.json` | [diagnostic.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/diagnostic.json) |
| 몸체 간격 추정 요인별 변화 | `/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/clearance.png` | [clearance.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/clearance.png) |

## v1~v4 기록 검증

각 버전의 `fleet.json`, 물리 초기 상태 지문, 실험별 시드와 관측 행의 참조, 실제 구동 시간, 소스 해시를 확인했다. v1 240건, 같은 배치 중 v2 30건, v3 745건으로 1,015행이다. 30쌍 중복을 제외하면 985개 배치다. v4는 이전 개발 11건의 원인 분석으로 별도 보존했다. 네 버전을 합치면 1,026행이며 신규 독립 배치 수는 720개 그대로다. 3개 병렬 CPU 작업자 내부에서 잰 장면별 처리 시간 합은 각각 316.20초, 629.70초, 2,833.73초다. 병렬 실행의 전체 벽시계 시간과 구분한다. v3의 저장 제출부터 완료 확인까지 약 18분 걸렸다.

로컬 Ubuntu에서 15개 자동 검사와 MuJoCo 3.3.7 `--check`로 최종 자세 59개를 검증했다. 저장된 15,477프레임에는 중간 궤적과 출발 전 정지 프레임이 포함된다. 최종 자세와 시간, 첫 물체의 채점, 장면 지문, 궤적 형식과 물체별 시작·종료 위치를 확인했다. 개별 물리 적분의 동등성까지 로컬에서 재실행해 검증하지는 않았다.

| 시드 | 관측할 장면 |
|---|---|
| 3204200, 3204102, 3204000 | 직육면체, 원통, 큐브가 각각 단독으로 HOME까지 완료 |
| 3204100 | 원통을 해제한 다음 후퇴 여유 부족으로 중단 |
| 3200301, 3200308 | 개발 당시 안경 하강 충돌 |
| 3203000, 3203100 | 이종·동종 두 물체에서 첫 큐브만 완료하고 둘째 출발 보류 |
| 3203105 | 동일 큐브 두 개에서 첫 하강 충돌 |
| 11, 23, 37, 53, 71 | 네 물체 원래 회귀 장면의 출발 전 관측 정지 |

원하는 시드는 `./.venv/bin/python research/phase09_fleet_viewer.py --seed 3203000`처럼 직접 연다.
