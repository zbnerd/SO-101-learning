# Phase 10.2 전체 혼합 및 통 부재 학습 산출물

[상세 보고서](phase10_whole.md) · [GPU 재개](https://www.kaggle.com/code/geekdele/so101-rpl-whole-resume/edit)

## Kaggle 비공개 보관

|용도|실행본|출력 경로|
|---|---|---|
|최신 재개본 · 사용자 실행용|[whole-resume v1](https://www.kaggle.com/code/geekdele/so101-rpl-whole-resume/versions/1)|`/kaggle/working/rpl_whole_mix/` · 백업 검사표 및 기존 학습 출력 예정|
|저장본 CPU 검증|[whole-backup-check v1](https://www.kaggle.com/code/geekdele/so101-rpl-whole-backup-check/versions/1)|`/kaggle/working/backup.json`|
|비공개 입력 v1|[whole-backup-45400](https://www.kaggle.com/datasets/geekdele/so101-rpl-whole-backup-45400/versions/1)|`resume-0.pt`, `resume-1.pt` · 입력에서 두 파일의 SHA-256 확인|
|기존 저장 시도|[whole-mix v2](https://www.kaggle.com/code/geekdele/so101-rpl-whole-mix/versions/2) · [v3](https://www.kaggle.com/code/geekdele/so101-rpl-whole-mix/versions/3)|조회 당시 원격 출력 0개|
|기존 최초 등록본|[whole-mix v1](https://www.kaggle.com/code/geekdele/so101-rpl-whole-mix/versions/1)|`/kaggle/working/rpl_whole_mix/{final.pt,best.pt,resume-0.pt,resume-1.pt,train.log,history.jsonl,progress.json,precision.jsonl(재시도 시)}`|
|실물과 합성 혼합 입력 검사 완료|[whole-check v1](https://www.kaggle.com/code/geekdele/so101-rpl-whole-check/versions/1)|`/kaggle/working/whole_check.json`|
|사용자 실행 및 저장 확인|[mix-negative v2](https://www.kaggle.com/code/geekdele/so101-rpl-mix-negative/versions/2)|`/kaggle/working/rpl_negative_{random,hard}_s{803,804,805}/{final.pt,best.pt,resume-0.pt,resume-1.pt,train.log,progress.json}`|
|무작위 교체 저장본과 예측 검사|[negative-random v1](https://www.kaggle.com/code/geekdele/so101-rpl-negative-random/versions/1)|`/kaggle/working/mix_receipt.json, timing.json, screen_pairs.csv`|
|높은 점수 순 저장본과 예측 검사|[negative-hard v1](https://www.kaggle.com/code/geekdele/so101-rpl-negative-hard/versions/1)|`/kaggle/working/mix_receipt.json, timing.json, screen_pairs.csv`|
|805 정규화 통계 대조|[negative-buffers v1](https://www.kaggle.com/code/geekdele/so101-rpl-negative-buffers/versions/1)|`/kaggle/working/probe.csv, probe.json`|

## 저장소

|용도|로컬 절대 경로|GitHub main|
|---|---|---|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|
|손실 곡선|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/negative_loss.png`|[negative_loss.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/negative_loss.png)|
|시드별 적중·오경보|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/negative_scores.png`|[negative_scores.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/negative_scores.png)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/reports/phase10_repeat.md`|[phase10_repeat.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_repeat.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md`|[phase10_rpl.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md)|
|상세 연구 보고서|`/home/rokey/SO101-Robot-Learning/reports/phase10_whole.md`|[phase10_whole.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_whole.md)|
|전체 색인|`/home/rokey/SO101-Robot-Learning/reports/phase10_whole_index.md`|[phase10_whole_index.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_whole_index.md)|
|재개 슬롯 확인|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_receipt.py`|[phase10_mix_receipt.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_receipt.py)|
|통계 대조|`/home/rokey/SO101-Robot-Learning/research/phase10_negative_probe.py`|[phase10_negative_probe.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_negative_probe.py)|
|음성 학습 분석|`/home/rokey/SO101-Robot-Learning/research/phase10_negative_report.py`|[phase10_negative_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_negative_report.py)|
|음성 저장 검증|`/home/rokey/SO101-Robot-Learning/research/phase10_negative_saved.py`|[phase10_negative_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_negative_saved.py)|
|결과 회수|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_collect.py`|[phase10_rpl_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_collect.py)|
|버전별 소스 보존|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_draft.py`|[phase10_rpl_draft.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_draft.py)|
|저장본 대조|`/home/rokey/SO101-Robot-Learning/research/phase10_screen_saved.py`|[phase10_screen_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_screen_saved.py)|
|혼합 노트북 구성|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_book.py`|[phase10_whole_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_book.py)|
|실제 입력 경계 검사|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_check.py`|[phase10_whole_check.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_check.py)|
|혼합 데이터 공급|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_data.py`|[phase10_whole_data.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_data.py)|
|실시간 진행 표시|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_progress.py`|[phase10_whole_progress.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_progress.py)|
|DDP 학습과 복구|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_train.py`|[phase10_whole_train.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_train.py)|
|정규화 통계 대조|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/buffers.csv`|[buffers.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/buffers.csv)|
|원격 파일명|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/files.txt`|[files.txt](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/files.txt)|
|전환·구간 및 대응 검정|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/paired.csv`|[paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/paired.csv)|
|조건별 학습 곡선과 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_hard_s803/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_hard_s803/progress.json)|
|조건별 학습 곡선과 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_hard_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_hard_s804/progress.json)|
|조건별 학습 곡선과 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_hard_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_hard_s805/progress.json)|
|조건별 학습 곡선과 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_random_s803/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_random_s803/progress.json)|
|조건별 학습 곡선과 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_random_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_random_s804/progress.json)|
|조건별 학습 곡선과 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_random_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/rpl_negative_random_s805/progress.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/run.json)|
|조건별 지표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/scores.csv`|[scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/scores.csv)|
|합계 및 조건별 평균|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative-v2/summary.json`|[summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative-v2/summary.json)|
|통계 대조의 원본 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-buffers/probe.csv`|[probe.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-buffers/probe.csv)|
|통계 대조의 원본 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-buffers/probe.json`|[probe.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-buffers/probe.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-buffers/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-buffers/run.json)|
|저장본 및 가중치 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-hard/mix_receipt.json`|[mix_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-hard/mix_receipt.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-hard/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-hard/run.json)|
|검증 장면별 예측|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-hard/screen_pairs.csv`|[screen_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-hard/screen_pairs.csv)|
|CPU 채점 시간|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-hard/timing.json`|[timing.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-hard/timing.json)|
|저장본 및 가중치 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-random/mix_receipt.json`|[mix_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-random/mix_receipt.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-random/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-random/run.json)|
|검증 장면별 예측|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-random/screen_pairs.csv`|[screen_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-random/screen_pairs.csv)|
|CPU 채점 시간|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/negative-random/timing.json`|[timing.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/negative-random/timing.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-check/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-check/run.json)|
|두 순위 입력 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-check/whole_check.json`|[whole_check.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-check/whole_check.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-mix/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-mix/run.json)|
|회귀 테스트|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_whole.py`|[test_phase10_whole.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_whole.py)|
|CPU 상태 복원 검사|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_backup.py`|[phase10_whole_backup.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_backup.py)|
|두 비공개 노트북 구성|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_restart.py`|[phase10_whole_restart.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_restart.py)|
|백업 및 재개 회귀 검사|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_whole_restart.py`|[test_phase10_whole_restart.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_whole_restart.py)|
|CPU 복원 검사 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-backup-check/backup.json`|[backup.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-backup-check/backup.json)|
|CPU 입력과 소스 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-backup-check/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-backup-check/run.json)|
|수동 재개용 소스 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume/run.json)|
