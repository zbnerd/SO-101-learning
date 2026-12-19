# 9r-d/e · 모델 40개와 후속 물리 평가 자료

[연구 결과와 재현 방법](phase09_adapt_grid.md) · [결정 기록](../DECISIONS.md) · [MuJoCo 재생](phase10_viewer.md)

## 비공개 Kaggle 보관본

저장 경로는 각 버전의 `/kaggle/working/`이다. GPU 학습 가중치와 전체 물리 원본은 원격에 보관한다. 각 CPU 실행에는 `dose_input.json`, `dose_trials.csv`, `dose_steps.csv`, `dose_events.csv`, `replay.zip`과 600 Hz의 `full.zip`이 있다. 아래 접두어를 사용해 기존 실행과 구분했다.

|실행본|역할|저장소 접두어|
|---|---|---|
|[adapt-progress v2](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-progress/versions/2)|사용자 저장 T4 × 2 · `adapt_gpu.json`, `progress.json`, 모델명별 `.pt`와 `_curve.json`|`grid_`|
|[adapt-dose v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-dose/versions/1)|개발 3302000~3302005 · 138회|`grid_dev_`|
|[adapt-exam-a v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-exam-a/versions/1)|독립 3304000~3304009 · 80회|`grid_a_`|
|[adapt-exam-b v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-exam-b/versions/1)|독립 3304010~3304019 · 80회|`grid_b_`|
|[adapt-exam-c v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-exam-c/versions/1)|독립 3304020~3304029 · 80회|`grid_c_`|

## 파일과 경로

`scores`는 검증 명령 오차, `curves`는 갱신 구간별 표본, `workers`는 장치별 처리량, `differences`는 같은 학습 시드의 차이다. `freeze`는 선별과 평가 규약, `efficiency`는 시연 수별 도달 결과, `overlap`은 기존 실험과의 대조다.

`trials`는 전체 시도, `steps`는 정책 출력과 실행 여부, `events`는 FSM 전이, `input`은 가중치 검증, `run`은 소스와 출력 지문, `contact`는 폐쇄 과정, `summary`는 단계별 집계, `pairs`는 배치별 성공 전환, `replay`는 30 Hz 재생용이다.

### 보고서와 설계 문서

|GitHub|로컬 경로|
|---|---|
|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|
|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|
|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|
|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|
|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|
|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|
|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|
|[README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md)|`/home/rokey/SO101-Robot-Learning/README.md`|
|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|
|[phase09_adapt_efficiency.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_adapt_efficiency.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_adapt_efficiency.md`|
|[phase09_adapt_grid.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_adapt_grid.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_adapt_grid.md`|
|[phase09_adapt_grid_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_adapt_grid_files.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_adapt_grid_files.md`|
|[phase10_viewer.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_viewer.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_viewer.md`|

### 분석·실행·검증 코드

|GitHub|로컬 경로|
|---|---|
|[phase09_adapt_dose.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_dose.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_dose.py`|
|[phase09_adapt_exam.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_exam.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_exam.py`|
|[phase09_adapt_exam_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_exam_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_exam_notebook.py`|
|[phase09_adapt_grid.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_grid.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_grid.py`|
|[phase09_adapt_grid_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_grid_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_grid_archive.py`|
|[phase09_adapt_grid_contact.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_grid_contact.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_grid_contact.py`|
|[phase09_adapt_grid_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_grid_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_grid_report.py`|
|[phase09_adapt_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_notebook.py`|
|[phase09_adapt_roll.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_roll.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_roll.py`|
|[phase10_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_viewer.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_viewer.py`|
|[test_phase09_adapt_grid.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_adapt_grid.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_adapt_grid.py`|

### 그림과 저장 궤적

|GitHub|로컬 경로|
|---|---|
|[grid.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/grid.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/grid.png`|
|[grid_a_replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/grid_a_replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/grid_a_replay.zip`|
|[grid_b_replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/grid_b_replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/grid_b_replay.zip`|
|[grid_c_replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/grid_c_replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/grid_c_replay.zip`|
|[grid_contact.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/grid_contact.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/grid_contact.png`|
|[grid_dev_replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/grid_dev_replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/grid_dev_replay.zip`|
|[grid_learning.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/grid_learning.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/grid_learning.png`|
|[grid_outcomes.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/grid_outcomes.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/grid_outcomes.png`|

### 학습과 물리 실험 수치

|GitHub|로컬 경로|
|---|---|
|[grid.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid.json`|
|[grid_a_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_a_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_a_events.csv`|
|[grid_a_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_a_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_a_input.json`|
|[grid_a_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_a_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_a_run.json`|
|[grid_a_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_a_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_a_steps.csv`|
|[grid_a_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_a_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_a_trials.csv`|
|[grid_b_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_b_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_b_events.csv`|
|[grid_b_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_b_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_b_input.json`|
|[grid_b_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_b_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_b_run.json`|
|[grid_b_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_b_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_b_steps.csv`|
|[grid_b_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_b_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_b_trials.csv`|
|[grid_c_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_c_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_c_events.csv`|
|[grid_c_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_c_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_c_input.json`|
|[grid_c_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_c_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_c_run.json`|
|[grid_c_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_c_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_c_steps.csv`|
|[grid_c_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_c_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_c_trials.csv`|
|[grid_curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_curves.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_curves.csv`|
|[grid_dev_contact.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_dev_contact.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_dev_contact.csv`|
|[grid_dev_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_dev_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_dev_events.csv`|
|[grid_dev_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_dev_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_dev_input.json`|
|[grid_dev_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_dev_pairs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_dev_pairs.csv`|
|[grid_dev_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_dev_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_dev_run.json`|
|[grid_dev_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_dev_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_dev_steps.csv`|
|[grid_dev_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_dev_summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_dev_summary.csv`|
|[grid_dev_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_dev_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_dev_trials.csv`|
|[grid_differences.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_differences.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_differences.csv`|
|[grid_efficiency.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_efficiency.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_efficiency.json`|
|[grid_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_freeze.json`|
|[grid_overlap.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_overlap.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_overlap.csv`|
|[grid_scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_scores.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_scores.csv`|
|[grid_test_contact.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_test_contact.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_test_contact.csv`|
|[grid_test_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_test_pairs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_test_pairs.csv`|
|[grid_test_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_test_summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_test_summary.csv`|
|[grid_workers.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/grid_workers.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/grid_workers.csv`|
