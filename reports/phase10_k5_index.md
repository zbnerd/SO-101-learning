# ICROS 2027 · 5×5 실험 산출물

[재현 절차](phase10_k5_repro.md) · [기존 연구](phase10_loop_index.md)

## 검증한 비공개 Kaggle CPU 출력

비공개 저장본의 /kaggle/working 디렉터리에 blocks, verified, full.zip과 실행별 표가 있다. 모델과 RGB-D 원본은 비공개로 유지한다.

- [k5-a v1](https://www.kaggle.com/code/geekdele/so101-rpl-k5-a/versions/1) · [파일 목록과 해시](../results/phase10-k5-v1/k5-a/run.json)
- [k5-b v1](https://www.kaggle.com/code/geekdele/so101-rpl-k5-b/versions/1) · [파일 목록과 해시](../results/phase10-k5-v1/k5-b/run.json)
- [k5-c v1](https://www.kaggle.com/code/geekdele/so101-rpl-k5-c/versions/1) · [파일 목록과 해시](../results/phase10-k5-v1/k5-c/run.json)

## 로컬 경로와 GitHub

|파일|경로|
|---|---|
|.gitignore|[`/home/rokey/SO101-Robot-Learning/.gitignore`](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|
|CAPABILITY_MATRIX.md|[`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|DECISIONS.md|[`/home/rokey/SO101-Robot-Learning/DECISIONS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|EXPERIMENTS.md|[`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|GAP_ANALYSIS.md|[`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|RESEARCH_SUMMARY.md|[`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|
|replay.zip|[`/home/rokey/SO101-Robot-Learning/figures/phase10/k5/k5-a/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/k5/k5-a/replay.zip)|
|replay.zip|[`/home/rokey/SO101-Robot-Learning/figures/phase10/k5/k5-b/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/k5/k5-b/replay.zip)|
|replay.zip|[`/home/rokey/SO101-Robot-Learning/figures/phase10/k5/k5-c/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/k5/k5-c/replay.zip)|
|paired.png|[`/home/rokey/SO101-Robot-Learning/figures/phase10/k5/paired.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/k5/paired.png)|
|recovery.png|[`/home/rokey/SO101-Robot-Learning/figures/phase10/k5/recovery.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/k5/recovery.png)|
|stages.png|[`/home/rokey/SO101-Robot-Learning/figures/phase10/k5/stages.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/k5/stages.png)|
|phase10_k5.md|[`/home/rokey/SO101-Robot-Learning/reports/phase10_k5.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_k5.md)|
|phase10_k5_index.md|[`/home/rokey/SO101-Robot-Learning/reports/phase10_k5_index.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_k5_index.md)|
|phase10_k5_paper.md|[`/home/rokey/SO101-Robot-Learning/reports/phase10_k5_paper.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_k5_paper.md)|
|phase10_k5_repro.md|[`/home/rokey/SO101-Robot-Learning/reports/phase10_k5_repro.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_k5_repro.md)|
|phase10_k5_collect.py|[`/home/rokey/SO101-Robot-Learning/research/phase10_k5_collect.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_k5_collect.py)|
|phase10_k5_cpu.py|[`/home/rokey/SO101-Robot-Learning/research/phase10_k5_cpu.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_k5_cpu.py)|
|phase10_k5_figures.py|[`/home/rokey/SO101-Robot-Learning/research/phase10_k5_figures.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_k5_figures.py)|
|phase10_k5_restore.py|[`/home/rokey/SO101-Robot-Learning/research/phase10_k5_restore.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_k5_restore.py)|
|phase10_k5_roll.py|[`/home/rokey/SO101-Robot-Learning/research/phase10_k5_roll.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_k5_roll.py)|
|phase10_k5_stats.py|[`/home/rokey/SO101-Robot-Learning/research/phase10_k5_stats.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_k5_stats.py)|
|approval_flow.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/approval_flow.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/approval_flow.csv)|
|contrasts.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/contrasts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/contrasts.csv)|
|failures.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/failures.csv)|
|adoptions.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-a/adoptions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-a/adoptions.csv)|
|events.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-a/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-a/events.csv)|
|observations.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-a/observations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-a/observations.csv)|
|receipts.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-a/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-a/receipts.csv)|
|run.json|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-a/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-a/run.json)|
|runtime.json|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-a/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-a/runtime.json)|
|trials.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-a/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-a/trials.csv)|
|views.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-a/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-a/views.csv)|
|adoptions.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-b/adoptions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-b/adoptions.csv)|
|events.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-b/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-b/events.csv)|
|observations.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-b/observations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-b/observations.csv)|
|receipts.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-b/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-b/receipts.csv)|
|run.json|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-b/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-b/run.json)|
|runtime.json|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-b/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-b/runtime.json)|
|trials.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-b/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-b/trials.csv)|
|views.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-b/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-b/views.csv)|
|adoptions.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-c/adoptions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-c/adoptions.csv)|
|events.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-c/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-c/events.csv)|
|observations.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-c/observations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-c/observations.csv)|
|receipts.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-c/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-c/receipts.csv)|
|run.json|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-c/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-c/run.json)|
|runtime.json|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-c/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-c/runtime.json)|
|trials.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-c/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-c/trials.csv)|
|views.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/k5-c/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/k5-c/views.csv)|
|manifest.json|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/manifest.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/manifest.json)|
|observations.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/observations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/observations.csv)|
|pairs.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/pairs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/pairs.csv)|
|recovery14.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/recovery14.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/recovery14.csv)|
|stages.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/stages.csv)|
|summary.json|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/summary.json)|
|table1.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/table1.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/table1.csv)|
|table2.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/table2.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/table2.csv)|
|table3.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/table3.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/table3.csv)|
|trials.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/trials.csv)|
|visits.csv|[`/home/rokey/SO101-Robot-Learning/results/phase10-k5-v1/visits.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-k5-v1/visits.csv)|
|test_phase10_k5.py|[`/home/rokey/SO101-Robot-Learning/tests/test_phase10_k5.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_k5.py)|
