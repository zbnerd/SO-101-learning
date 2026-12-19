# 10k · 경로 대조 산출물

비공개 [CPU v1 실패 이력](https://www.kaggle.com/code/geekdele/so101-phase10-routes/versions/1)과 [CPU v2 실제 시험](https://www.kaggle.com/code/geekdele/so101-phase10-routes/versions/2)은 분리했다. v2의 출력은 `/kaggle/working/`에 있다. `full.zip`은 600 Hz 하위 명령을 포함해 원격에만 보관하고 검증에 사용한 30 Hz `replay.zip`과 지표, CSV는 아래에 연결했다. 사후 분석 표와 그래프는 저장한 지표로 다시 만든다.

[GPU v1](https://www.kaggle.com/code/geekdele/so101-phase10-route-ddim/versions/1)은 비공개 T4 두 장 수동 실행용이다. 아직 저장한 모델이나 생성 경로가 없다. 실행 후 목표 경로는 `/kaggle/working/routes_ddim/results.json`이다.

## 문서

| 용도 | GitHub | 로컬 경로 |
|---|---|---|
| 사각·원형 대응과 하강 검사 | [phase10_routes.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_routes.md) | `/home/rokey/SO101-Robot-Learning/reports/phase10_routes.md` |
| 확산 경유점 생성 가설과 모델 | [phase10_routes_diffusion.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_routes_diffusion.md) | `/home/rokey/SO101-Robot-Learning/reports/phase10_routes_diffusion.md` |
| 산출물 색인 | [phase10_routes_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_routes_files.md) | `/home/rokey/SO101-Robot-Learning/reports/phase10_routes_files.md` |

## 구현

| 용도 | GitHub | 로컬 경로 |
|---|---|---|
| 분리면 및 안착 위치 후보 | [phase10_routes.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_routes.py` |
| 12개 경로 대조 | [phase10_routes_paths.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_paths.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_routes_paths.py` |
| 실행과 복사 장면 거리 질의 | [phase10_routes_roll.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_roll.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_routes_roll.py` |
| CPU 실행본 생성 | [phase10_routes_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_notebook.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_routes_notebook.py` |
| 출력 검증과 대응 통계 | [phase10_routes_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_archive.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_routes_archive.py` |
| 경로 비용과 그래프 | [phase10_routes_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_report.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_routes_report.py` |
| 확산 모델과 경유점 검사 | [phase10_routes_diffusion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_diffusion.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_routes_diffusion.py` |
| GPU 시드별 학습과 재개 | [phase10_routes_gpu.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_gpu.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_routes_gpu.py` |
| 수동 GPU 노트북 생성과 대조 | [phase10_routes_draft.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_draft.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_routes_draft.py` |

## 자동 테스트

| 용도 | GitHub | 로컬 경로 |
|---|---|---|
| 분리면·경로 호출·명령·저장본 검증 | [test_phase10_routes.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_routes.py) | `/home/rokey/SO101-Robot-Learning/tests/test_phase10_routes.py` |

## 실험별 출력

| 용도 | GitHub | 로컬 경로 |
|---|---|---|
| 실행별 성공·실패·손실 | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/trials.csv` |
| 상태 전이 | [events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/events.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/events.csv` |
| 실행 계획 후보와 거부 사유 | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/decisions.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/decisions.csv` |
| 정지 장면 경로 승인과 비용 | [paths.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/paths.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/paths.csv` |
| 경로별 TCP·잔여 간격 | [points.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/points.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/points.csv` |
| 복사 장면 벽 거리·접촉 시점 | [walls.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/walls.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/walls.csv` |
| 실행 환경·시드·소스 해시 | [runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/runtime.json) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/runtime.json` |

## 사후 분석표

| 용도 | GitHub | 로컬 경로 |
|---|---|---|
| 출력 대조·채택 판정과 실패 이력 | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/run.json) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/run.json` |
| 완료·Strict와 Wilson 구간 | [summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/summary.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/summary.csv` |
| 동일 배치 전환과 McNemar 검정 | [pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/pairs.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/pairs.csv` |
| 계획별 승인·계산 시간 | [methods.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/methods.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/methods.csv` |
| 첫 거부와 최소 벽 거리 | [clearances.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/clearances.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/clearances.csv` |
| 비용 항목 제거 결과 | [costs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/costs.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/costs.csv` |
| 비용별 최저 후보 | [choices.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/choices.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/choices.csv` |
| 9r 집게 명령과 인양 유지 | [jaw_3304003.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/jaw_3304003.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/jaw_3304003.csv` |
| 수동 노트북 저장본 확인 | [planner_gpu.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/planner_gpu.json) | `/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/planner_gpu.json` |

## 그래프와 리플레이

| 용도 | GitHub | 로컬 경로 |
|---|---|---|
| 운반 및 하강 예측과 실행 비용 | [planning.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/routes/planning.png) | `/home/rokey/SO101-Robot-Learning/figures/phase10/routes/planning.png` |
| 가상 하강 중 부위별 거리 | [clearance.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/routes/clearance.png) | `/home/rokey/SO101-Robot-Learning/figures/phase10/routes/clearance.png` |
| 3304003 같은 자세에서 후보 비교 | [proposals.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/routes/proposals.png) | `/home/rokey/SO101-Robot-Learning/figures/phase10/routes/proposals.png` |
| 48회 30 Hz 저장 궤적 | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/routes/replay.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase10/routes/replay.zip` |
