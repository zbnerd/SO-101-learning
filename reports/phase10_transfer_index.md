# Phase 10 · 전이 파일럿 산출물

[연구계획과 판정](phase10_sim2real.md) · [기존 합성 및 운반 실험](phase10_rpl_index.md) · [테스트](../tests/test_phase10_transfer.py)

## 비공개 Kaggle 버전

GPU는 코드만 등록했다. CPU 표본·영상과 향후 가중치는 비공개 저장본에만 보관한다. 웹 편집 주소에는 /edit를 사용한다.

|Kaggle|검사 범위|/kaggle/working 하위 경로|
|---|---|---|
|[coverage v1](https://www.kaggle.com/code/geekdele/so101-rpl-coverage/versions/1)|전체 캐시 집계|coverage.csv, coverage.json|
|[real-views v3](https://www.kaggle.com/code/geekdele/so101-rpl-real-views/versions/3)|실물 표본|train_rgb.npz, validation_rgb.npz, tasks.json, sample.json, train_chart.png|
|[real-labels v1](https://www.kaggle.com/code/geekdele/so101-rpl-real-labels/versions/1)|약한 라벨과 별도 검토 표본|real_bin.npz, review.npz, quality.json, counts.csv, weak_chart.png, review_chart.png|
|[transfer-check v2](https://www.kaggle.com/code/geekdele/so101-rpl-transfer-check/versions/2)|실물·합성·혼합 CPU 검사|transfer.json|
|[sim2real v1](https://www.kaggle.com/code/geekdele/so101-rpl-sim2real/versions/1)|T4 두 장, 사용자 Run All 대기|예정 rpl_bin_{B,A,C,D,E,G}/ 아래 best.pt, final.pt, resume-0.pt, resume-1.pt, progress.json, train.log|
|[domain v2](https://www.kaggle.com/code/geekdele/so101-rpl-domain/versions/2)|개발 분포|domain.json, appearance.csv, clones.csv|
|[cross v2](https://www.kaggle.com/code/geekdele/so101-rpl-cross/versions/2)|정적 목적지 유무 쌍|cross.csv, 시드-존재여부.npz|
|[field-check v1](https://www.kaggle.com/code/geekdele/so101-rpl-field-check/versions/1)|별도 채점 인터페이스|interface.json|

## 로컬 절대 경로와 원격 링크

|용도|절대 경로|GitHub|
|---|---|---|
|연구 문서|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|
|밝기·대비·선명도|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/sim2real_shift.png`|[sim2real_shift.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/sim2real_shift.png)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md`|[phase10_rpl.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/reports/phase10_sim2real.md`|[phase10_sim2real.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_sim2real.md)|
|연구 문서|`/home/rokey/SO101-Robot-Learning/reports/phase10_transfer_index.md`|[phase10_transfer_index.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_transfer_index.md)|
|One real overhead destination per retained image. No simulator or unlabelled negatives.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_bin.py`|[phase10_rpl_bin.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_bin.py)|
|Match Kaggle versions against prepared sources and audit every reduced playback.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_collect.py`|[phase10_rpl_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_collect.py)|
|Metadata census only. Never load a camera pixel or export episode IDs.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_coverage.py`|[phase10_rpl_coverage.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_coverage.py)|
|Render paired held-out bin-present and bin-absent observations. No arm commands.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_cross.py`|[phase10_rpl_cross.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_cross.py)|
|Private diagnostic. No policy, hardware, learning, control commands or physics rollouts.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_domain.py`|[phase10_rpl_domain.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_domain.py)|
|Create private offline GPU drafts and CPU input checks. Does not submit any kernel.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_draft.py`|[phase10_rpl_draft.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_draft.py)|
|Frozen final-epoch comparison. Only RGB enters the network. No policy or online selection.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_field.py`|[phase10_rpl_field.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_field.py)|
|Kaggle CPU. Provisional plastic-bin footprint labels from Train, never simulator labels.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_labels.py`|[phase10_rpl_labels.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_labels.py)|
|Prepare independent private CPU and manual GPU notebooks for cached real observations.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_live.py`|[phase10_rpl_live.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_live.py)|
|Phase 10. Build new Kaggle notebooks only. Never submit from this module.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_notebook.py`|[phase10_rpl_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_notebook.py)|
|One notebook display for two torchrun workers. Full stdout/stderr stay in the saved output.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_progress.py`|[phase10_rpl_progress.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_progress.py)|
|Sample the frozen two-camera cache on private CPU. Keep frame IDs and RGB on Kaggle.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_real.py`|[phase10_rpl_real.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_real.py)|
|Audit the metadata and small progress files of a user-saved GPU version only.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_saved.py`|[phase10_rpl_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_saved.py)|
|Summarize the frozen CPU sensor experiment. No private frames are used in the chart.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_shift.py`|[phase10_rpl_shift.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_shift.py)|
|Offline field-observable interface. No simulator, command transport or execution permission.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_student.py`|[phase10_rpl_student.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_student.py)|
|Shared two-rank trainer. Only the user's Kaggle Run All starts this file.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_train.py`|[phase10_rpl_train.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_train.py)|
|Same binary destination task on MuJoCo RGB and SO-101 overhead RGB.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_transfer.py`|[phase10_rpl_transfer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_transfer.py)|
|Read-only interface check for the two sources, prior to manual DDP training.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_transfer_check.py`|[phase10_rpl_transfer_check.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_transfer_check.py)|
|Private RGB instance segmentation. Sensor and teacher files are bound by an immutable index.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_vision.py`|[phase10_rpl_vision.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_vision.py)|
|전체 캐시 집계|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/coverage/coverage.csv`|[coverage.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/coverage/coverage.csv)|
|전체 캐시 집계|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/coverage/coverage.json`|[coverage.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/coverage/coverage.json)|
|전체 캐시 집계 입력·버전·해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/coverage/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/coverage/run.json)|
|시드와 장면 동결|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/cross.json`|[cross.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/cross.json)|
|정적 목적지 유무 쌍|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/cross/cross.csv`|[cross.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/cross/cross.csv)|
|정적 목적지 유무 쌍 입력·버전·해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/cross/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/cross/run.json)|
|시드와 장면 동결|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/domain.json`|[domain.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/domain.json)|
|개발 분포|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/domain/appearance.csv`|[appearance.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/domain/appearance.csv)|
|개발 분포|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/domain/clones.csv`|[clones.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/domain/clones.csv)|
|개발 분포|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/domain/domain.json`|[domain.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/domain/domain.json)|
|개발 분포 입력·버전·해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/domain/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/domain/run.json)|
|별도 채점 인터페이스|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/field-check/interface.json`|[interface.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/field-check/interface.json)|
|별도 채점 인터페이스 입력·버전·해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/field-check/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/field-check/run.json)|
|약한 라벨과 별도 검토 표본|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/real-labels/counts.csv`|[counts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/real-labels/counts.csv)|
|약한 라벨과 별도 검토 표본|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/real-labels/quality.json`|[quality.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/real-labels/quality.json)|
|약한 라벨과 별도 검토 표본 입력·버전·해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/real-labels/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/real-labels/run.json)|
|실물 표본 입력·버전·해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/real-views/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/real-views/run.json)|
|실물 표본|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/real-views/sample.json`|[sample.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/real-views/sample.json)|
|T4 두 장, 사용자 Run All 대기 입력·버전·해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/sim2real/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/sim2real/run.json)|
|실물·합성·혼합 CPU 검사 입력·버전·해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/transfer-check/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/transfer-check/run.json)|
|실물·합성·혼합 CPU 검사|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/transfer-check/transfer.json`|[transfer.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/transfer-check/transfer.json)|
|자동 테스트|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_rpl.py`|[test_phase10_rpl.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_rpl.py)|
|자동 테스트|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_transfer.py`|[test_phase10_transfer.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_transfer.py)|
