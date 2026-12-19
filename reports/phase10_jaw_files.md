# Phase 10i · 잔차 제어 자료

비공개 [CPU 실행 v1](https://www.kaggle.com/code/geekdele/so101-phase10-jaw-development/versions/1)의 출력 경로는 `/kaggle/working/`이다. `jaw_ppo.pt`·`jaw_sac.pt`와 중간 `.pt`, 600Hz 원본 `full.zip`은 Kaggle에만 남긴다. 동결 기본 모델은 [9r GPU 저장 v2](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-progress/versions/2)의 `/kaggle/working/diffusion_{scratch,full}_17_43.pt`다. `run.json`과 통계·그림은 보관한 기록에서 생성한다.

## 보고서·구현·자동 검사

| 용도 | GitHub | 로컬 경로 |
|---|---|---|
| 연구 목적·절차·결과·한계·재현 | [phase10_jaw.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_jaw.md) | `/home/rokey/SO101-Robot-Learning/reports/phase10_jaw.md` |
| 산출물·원격 저장 경로 | [phase10_jaw_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_jaw_files.md) | `/home/rokey/SO101-Robot-Learning/reports/phase10_jaw_files.md` |
| 시드·관측·보정 한도·채택 규칙 | [phase10_jaw_spec.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_spec.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_jaw_spec.py` |
| 동결 모델과 2회 잔차 인계 | [phase10_jaw.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_jaw.py` |
| 훈련·개발·센서 대조와 검증 기록 | [phase10_jaw_run.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_run.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_jaw_run.py` |
| 비공개 CPU 노트북 구성 | [phase10_jaw_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_notebook.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_jaw_notebook.py` |
| 해시와 30Hz 궤적 검사 | [phase10_jaw_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_archive.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_jaw_archive.py` |
| 대응 통계·비용 분석·그림 | [phase10_jaw_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_report.py) | `/home/rokey/SO101-Robot-Learning/research/phase10_jaw_report.py` |
| 분할·명령·거부·보상·궤적 검증 | [test_phase10_jaw.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_jaw.py) | `/home/rokey/SO101-Robot-Learning/tests/test_phase10_jaw.py` |

## Kaggle v1 결과와 검증

| 용도 | GitHub | 로컬 경로 |
|---|---|---|
| Kaggle 입력·소스·출력 해시 | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/run.json) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/run.json` |
| 9r v2 체크포인트 40개 해시 | [dose_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/dose_input.json) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/dose_input.json` |
| 인양 유지 훈련 시도 | [jaw_train.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_train.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_train.csv` |
| 훈련 집게 명령·잔차·센서 | [jaw_fit_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_fit_steps.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_fit_steps.csv` |
| 알고리즘별 네트워크 손실 | [jaw_updates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_updates.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_updates.csv` |
| 검증과 센서 오류 주입 시도 | [jaw_validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_validation.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_validation.csv` |
| 검증 집게 명령·잔차·센서 | [jaw_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_steps.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_steps.csv` |
| 검증 상태 전이 | [jaw_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_events.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_events.csv` |
| 후보별 선별·실행 시간·가중치 해시 | [jaw_gate.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_gate.json) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_gate.json` |
| 30Hz 저장 궤적과 실제 명령 | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/replay.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/replay.zip` |

## 대응 통계와 시각화

| 용도 | GitHub | 로컬 경로 |
|---|---|---|
| 개발 성공률·조건부 성공·비용 | [summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/summary.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/summary.csv` |
| 쌍별 추가·손실 시드와 정확 검정 | [pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/pairs.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/pairs.csv` |
| 잔차 결정 직전 접촉력과 최초 접촉 프레임 | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/decisions.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/decisions.csv` |
| 직접 잔차와 후속 예측·실측 변화 | [response.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/response.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/response.csv` |
| 한 항목씩 부과한 회차별 점수 | [sensitivity.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/sensitivity.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/sensitivity.csv` |
| 비용 9개 및 계수 4개 민감도 | [ablation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/ablation.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/ablation.csv` |
| 초기화별 훈련 목표·손실 | [training.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/training.png) | `/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/training.png` |
| 완료율 및 단계별 건수 | [validation.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/validation.png) | `/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/validation.png` |
| 집게 보정량과 양쪽 중 약한 패드 하중 | [pulses.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/pulses.png) | `/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/pulses.png` |
| 검증 배치별 누적 접촉 이력과 가상 결정 여유 | [timing.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/timing.csv) | `/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/timing.csv` |
| 프레임별 접촉 이력과 실제 결정 경계 | [timing.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/timing.png) | `/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/timing.png` |
| 항목별 점수 영향 | [costs.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/costs.png) | `/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/costs.png` |
