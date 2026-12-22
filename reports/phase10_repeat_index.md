# Phase 10.2 혼합 시드 반복 산출물

[상세 보고서](phase10_repeat.md) · [사용자 실행용 GPU](https://www.kaggle.com/code/geekdele/so101-rpl-mix-negative/edit)

## Kaggle 비공개 보관

|용도|실행본|출력 경로|
|---|---|---|
|사용자 실행 완료|[mix-repeat v2](https://www.kaggle.com/code/geekdele/so101-rpl-mix-repeat/versions/2)|`/kaggle/working/rpl_screen_*_s80[45]/{final.pt,best.pt,resume-0.pt,resume-1.pt,train.log,progress.json}`|
|저장본과 예측 검사|[repeat-804 v1](https://www.kaggle.com/code/geekdele/so101-rpl-repeat-804/versions/1)|`/kaggle/working/mix_receipt.json, timing.json, screen_pairs.csv`|
|저장본과 예측 검사|[repeat-805 v1](https://www.kaggle.com/code/geekdele/so101-rpl-repeat-805/versions/1)|`/kaggle/working/mix_receipt.json, timing.json, screen_pairs.csv`|
|확인 전용 합성 120쌍|[mix-panel v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-panel/versions/1)|`/kaggle/working/panel.csv, panel_info.json, sensor/, truth/`|
|동결된 검출 합의 확인|[mix-vote v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-vote/versions/1)|`/kaggle/working/vote.csv, vote.json`|
|Train 전용 통 제거|[mix-absent v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-absent/versions/1)|`/kaggle/working/absent.csv, absent_info.json, absent_bank/`|
|점수 보존 후 경로 오류|[mix-mine v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-mine/versions/1)|`/kaggle/working/negative_scores.csv`|
|점수 복구 및 학습 입력 검증|[mix-neg-check v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-neg-check/versions/1)|`/kaggle/working/mining.json, negative_scores.csv`|
|수동 실행용 코드만 등록|[mix-negative v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-negative/versions/1)|`/kaggle/working/rpl_negative_{random,hard}_s{803,804,805}/ (예정)`|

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
|새 장면 적중과 오경보|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/repeat_confirm.png`|[repeat_confirm.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/repeat_confirm.png)|
|학습 곡선|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/repeat_loss.png`|[repeat_loss.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/repeat_loss.png)|
|초기화 및 시드별 분할|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/repeat_scores.png`|[repeat_scores.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/repeat_scores.png)|
|상세 연구 보고서|`/home/rokey/SO101-Robot-Learning/reports/phase10_repeat.md`|[phase10_repeat.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_repeat.md)|
|전체 색인|`/home/rokey/SO101-Robot-Learning/reports/phase10_repeat_index.md`|[phase10_repeat_index.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_repeat_index.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md`|[phase10_rpl.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md)|
|연구 관리 및 연계|`/home/rokey/SO101-Robot-Learning/reports/phase10_screen.md`|[phase10_screen.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_screen.md)|
|훈련용 통 제거|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_absent.py`|[phase10_mix_absent.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_absent.py)|
|혼합 데이터 구성|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_data.py`|[phase10_mix_data.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_data.py)|
|오경보 채점|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_mine.py`|[phase10_mix_mine.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_mine.py)|
|음성 선별|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_negative.py`|[phase10_mix_negative.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_negative.py)|
|확인 배치 렌더링|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_panel.py`|[phase10_mix_panel.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_panel.py)|
|재개 슬롯 확인|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_receipt.py`|[phase10_mix_receipt.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_receipt.py)|
|검출 합의|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_vote.py`|[phase10_mix_vote.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_vote.py)|
|후속 비공개 노트북|`/home/rokey/SO101-Robot-Learning/research/phase10_negative_book.py`|[phase10_negative_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_negative_book.py)|
|시드 반복 검사 노트북|`/home/rokey/SO101-Robot-Learning/research/phase10_repeat_book.py`|[phase10_repeat_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_repeat_book.py)|
|반복 실험 요약|`/home/rokey/SO101-Robot-Learning/research/phase10_repeat_report.py`|[phase10_repeat_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_repeat_report.py)|
|결과 회수|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_collect.py`|[phase10_rpl_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_collect.py)|
|버전별 소스 보존|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_draft.py`|[phase10_rpl_draft.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_draft.py)|
|비공개 CPU 렌더링 구성|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_notebook.py`|[phase10_rpl_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_notebook.py)|
|저장본 검증|`/home/rokey/SO101-Robot-Learning/research/phase10_screen_saved.py`|[phase10_screen_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_screen_saved.py)|
|독립 확인 분석|`/home/rokey/SO101-Robot-Learning/research/phase10_vote_report.py`|[phase10_vote_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_vote_report.py)|
|통 제거 데이터 생성|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-absent/absent_info.json`|[absent_info.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-absent/absent_info.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-absent/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-absent/run.json)|
|부재 학습 후보의 예측|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-mine/negative_scores.csv`|[negative_scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-mine/negative_scores.csv)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-mine/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-mine/run.json)|
|학습 입력 검사|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-neg-check/mining.json`|[mining.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-neg-check/mining.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-neg-check/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-neg-check/run.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-negative/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-negative/run.json)|
|동결 규칙 및 시드|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-panel.json`|[mix-panel.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-panel.json)|
|확인 장면 메타데이터|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-panel/panel.csv`|[panel.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-panel/panel.csv)|
|확인 장면 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-panel/panel_info.json`|[panel_info.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-panel/panel_info.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-panel/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-panel/run.json)|
|장면별 반복 대조|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/common25.csv`|[common25.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/common25.csv)|
|개발 합의 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/consensus.csv`|[consensus.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/consensus.csv)|
|원격 파일명|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/files.txt`|[files.txt](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/files.txt)|
|동일 장면 중복|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/overlap.json`|[overlap.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/overlap.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_025_1_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_025_1_s804/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_025_1_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_025_1_s805/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_050_0_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_050_0_s804/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_050_0_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_050_0_s805/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_050_1_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_050_1_s804/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_050_1_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_050_1_s805/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_075_1_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_075_1_s804/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_075_1_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_075_1_s805/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_090_1_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_090_1_s804/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_090_1_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_common_090_1_s805/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_025_1_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_025_1_s804/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_025_1_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_025_1_s805/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_050_1_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_050_1_s804/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_050_1_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_050_1_s805/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_075_1_s804/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_075_1_s804/progress.json)|
|조건별 학습 곡선 및 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_075_1_s805/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/rpl_screen_full_075_1_s805/progress.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/run.json)|
|24개 구성별 지표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/summary.csv`|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/summary.csv)|
|E 대비 전환|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat-v2/vs_E.csv`|[vs_E.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat-v2/vs_E.csv)|
|새 장면별 대응 통계|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-vote/comparison.csv`|[comparison.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-vote/comparison.csv)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-vote/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-vote/run.json)|
|단일 모델 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-vote/singles.json`|[singles.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-vote/singles.json)|
|확인 시험 예측 및 비용|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-vote/vote.csv`|[vote.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-vote/vote.csv)|
|확인 시험 예측 및 비용|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-vote/vote.json`|[vote.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-vote/vote.json)|
|저장본 및 가중치 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/repeat-804/mix_receipt.json`|[mix_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/repeat-804/mix_receipt.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/repeat-804/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/repeat-804/run.json)|
|검증 장면별 예측|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/repeat-804/screen_pairs.csv`|[screen_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/repeat-804/screen_pairs.csv)|
|CPU 추론과 채점 비용|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/repeat-804/timing.json`|[timing.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/repeat-804/timing.json)|
|저장본 및 가중치 검증|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/repeat-805/mix_receipt.json`|[mix_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/repeat-805/mix_receipt.json)|
|실행 버전과 구성 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/repeat-805/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/repeat-805/run.json)|
|검증 장면별 예측|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/repeat-805/screen_pairs.csv`|[screen_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/repeat-805/screen_pairs.csv)|
|CPU 추론과 채점 비용|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/repeat-805/timing.json`|[timing.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/repeat-805/timing.json)|
|회귀 테스트|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_repeat.py`|[test_phase10_repeat.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_repeat.py)|
