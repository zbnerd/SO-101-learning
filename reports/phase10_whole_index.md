# Phase 10.2 전체 혼합 및 통 부재 학습 산출물

[상세 보고서](phase10_whole.md) · [학습 종료와 대조 결과](phase10_whole_results.md)

## Kaggle 비공개 보관

|용도|실행본|출력 경로|
|---|---|---|
|학습·검증 완료|[Whole Resume v2](https://www.kaggle.com/code/geekdele/so101-rpl-whole-resume/versions/2)|`/kaggle/working/rpl_whole_mix/{final.pt,best.pt,resume-0.pt,resume-1.pt,backup.json,history.jsonl,precision.jsonl,progress.json,train.log}`|
|CPU 저장본 검사와 1,024장 평가|[Whole Verify v1](https://www.kaggle.com/code/geekdele/so101-rpl-whole-verify/versions/1)|`/kaggle/working/{whole_receipt.json,whole.csv,whole.json}`|
|실패 9개 배치 진단|[Whole Errors v1](https://www.kaggle.com/code/geekdele/so101-rpl-whole-errors/versions/1)|`/kaggle/working/{diagnostic.csv,diagnostic.json}`|
|재개본 · 등록 이력|[whole-resume v1](https://www.kaggle.com/code/geekdele/so101-rpl-whole-resume/versions/1)|`/kaggle/working/rpl_whole_mix/` · 백업 검사표 및 기존 학습 출력 예정|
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
|재개 구간과 검증 손실|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/whole_curve.png`|[whole_curve.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/whole_curve.png)|
|적중 및 오경보 그래프|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/whole_scores.png`|[whole_scores.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/whole_scores.png)|
|최종 혼합 결과 보고서|`/home/rokey/SO101-Robot-Learning/reports/phase10_whole_results.md`|[phase10_whole_results.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_whole_results.md)|
|저신뢰 후보 진단|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_diagnose.py`|[phase10_whole_diagnose.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_diagnose.py)|
|저장 가중치와 검증 마스크 검사|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_eval.py`|[phase10_whole_eval.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_eval.py)|
|대응 분석 및 차트|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_report.py`|[phase10_whole_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_report.py)|
|사용자 저장본 수집과 CPU 구성|`/home/rokey/SO101-Robot-Learning/research/phase10_whole_saved.py`|[phase10_whole_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_whole_saved.py)|
|저점수 검출 진단 36장|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-errors/diagnostic.csv`|[diagnostic.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-errors/diagnostic.csv)|
|저점수 검출 진단 36장|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-errors/diagnostic.json`|[diagnostic.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-errors/diagnostic.json)|
|비공개 실행 구성과 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-errors/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-errors/run.json)|
|면적 편향 대조|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/areas.csv`|[areas.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/areas.csv)|
|모델별 적중 및 95% 구간|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/comparison.csv`|[comparison.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/comparison.csv)|
|오류 배치 진단|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/errors.csv`|[errors.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/errors.csv)|
|재개 이후 저장 이력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/history.jsonl`|[history.jsonl](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/history.jsonl)|
|대응 표본 전환 및 검정|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/paired.csv`|[paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/paired.csv)|
|재개 후 FP32 재시도|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/precision.jsonl`|[precision.jsonl](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/precision.jsonl)|
|학습 종료 지표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/progress.json)|
|비공개 실행 구성과 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/run.json)|
|사후 면적별 비교|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/size.csv`|[size.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/size.csv)|
|요약과 비용|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-resume-v2/summary.json`|[summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-resume-v2/summary.json)|
|비공개 실행 구성과 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-verify/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-verify/run.json)|
|1,024장 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-verify/whole.csv`|[whole.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-verify/whole.csv)|
|1,024장 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-verify/whole.json`|[whole.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-verify/whole.json)|
|모델 재개 및 내보내기 결과 대조|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/whole-verify/whole_receipt.json`|[whole_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/whole-verify/whole_receipt.json)|
|저장 및 평가 회귀 검사|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_whole_saved.py`|[test_phase10_whole_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_whole_saved.py)|
