# Phase 10.2~10.4 · 저장, 환경 전이 진단과 다음 학습 자료

[결과와 재현](phase10_finish.md) · [중단 이전 산출물](phase10_resume_index.md) · [캐시 계약과 파일럿](phase10_full_index.md)

## 비공개 Kaggle 실행본

GPU 저장 버전은 사용자 실행본과 코드만 등록한 상태를 구별한다. 파일명은 /kaggle/working/ 아래 경로다. 입력 버전 및 소스 해시는 각 run.json에 있다.

|용도|버전|출력|
|---|---|---|
|중단 원본|[full-real v2](https://www.kaggle.com/code/geekdele/so101-rpl-full-real/versions/2)|`rpl_full_real/`|
|사용자 학습 완료|[full-continue v2](https://www.kaggle.com/code/geekdele/so101-rpl-full-continue/versions/2)|`rpl_full_real/{final.pt,best.pt,resume-0.pt,resume-1.pt,labels/,progress.json,history.jsonl,precision.jsonl,inventory.json,recovery.json}`|
|저장 검증|[full-continue-receipt-v2 v1](https://www.kaggle.com/code/geekdele/so101-rpl-full-continue-receipt-v2/versions/1)|`full_receipt.json`|
|3개 가중치 비교|[full-shift v1](https://www.kaggle.com/code/geekdele/so101-rpl-full-shift/versions/1)|`shift.csv, shift.json`|
|패키지 경로 오류|[full-twins v1](https://www.kaggle.com/code/geekdele/so101-rpl-full-twins/versions/1)|`실패 로그만 보존`|
|통 유무 비교|[full-twins v2](https://www.kaggle.com/code/geekdele/so101-rpl-full-twins/versions/2)|`twins.csv`|
|대조 장면|[mix-bank v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-bank/versions/1)|`mix_bank/, bank.csv, bank_info.json`|
|시연별 실물 표본|[mix-select v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-select/versions/1)|`screen.npz, screen.json`|
|입력 확인|[mix-inputs v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-inputs/versions/1)|`inputs.json`|
|사용자 실행 대기|[actions-guard v1](https://www.kaggle.com/code/geekdele/so101-rpl-actions-guard/versions/1)|`예정 rpl_actions_real/`|
|사용자 실행 대기|[mix-screen v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-screen/versions/1)|`예정 rpl_screen_*/`|

## GitHub main과 로컬 산출물

|용도|파일|절대 경로|
|---|---|---|
|연구 기록|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|
|연구 기록|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|
|연구 기록|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|
|연구 기록|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|
|연구 기록|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|
|연구 기록|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|
|연구 기록|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|
|연구 기록|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|
|학습·검증 곡선|[full_finish.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/full_finish.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/full_finish.png`|
|적중과 오경보|[full_shift.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/full_shift.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/full_shift.png`|
|통 유무 대응 그래프|[full_twins.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/full_twins.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/full_twins.png`|
|연구 기록|[phase10_finish.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_finish.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_finish.md`|
|연구 기록|[phase10_finish_index.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_finish_index.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_finish_index.md`|
|연구 기록|[phase10_rpl.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md`|
|구현·분석|[phase10_action_progress.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_action_progress.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_action_progress.py`|
|구현·분석|[phase10_action_train.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_action_train.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_action_train.py`|
|구현·분석|[phase10_finish_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_finish_book.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_finish_book.py`|
|구현·분석|[phase10_finish_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_finish_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_finish_report.py`|
|구현·분석|[phase10_full_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_book.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_book.py`|
|구현·분석|[phase10_full_receipt.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_receipt.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_receipt.py`|
|구현·분석|[phase10_full_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_saved.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_saved.py`|
|구현·분석|[phase10_full_shift.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_shift.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_shift.py`|
|구현·분석|[phase10_full_twins.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_twins.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_twins.py`|
|구현·분석|[phase10_mix_check.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_check.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_check.py`|
|구현·분석|[phase10_mix_data.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_data.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_data.py`|
|구현·분석|[phase10_mix_select.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_select.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_select.py`|
|구현·분석|[phase10_resume_amp.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_resume_amp.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_resume_amp.py`|
|구현·분석|[phase10_rpl_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_collect.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_collect.py`|
|구현·분석|[phase10_rpl_draft.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_draft.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_draft.py`|
|구현·분석|[phase10_rpl_live.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_live.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_live.py`|
|구현·분석|[phase10_rpl_train.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_train.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_train.py`|
|소스·입력·버전|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-guard/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-guard/run.json`|
|가중치와 재개 상태 검사|[full_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue-receipt-v2/full_receipt.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue-receipt-v2/full_receipt.json`|
|소스·입력·버전|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue-receipt-v2/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue-receipt-v2/run.json`|
|저장별 손실과 검증|[curve.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue-v2/curve.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue-v2/curve.csv`|
|저장 목록 590개|[files.txt](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue-v2/files.txt)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue-v2/files.txt`|
|422개 저장 기록|[history.jsonl](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue-v2/history.jsonl)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue-v2/history.jsonl`|
|FP32 재시도|[precision.jsonl](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue-v2/precision.jsonl)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue-v2/precision.jsonl`|
|최종 커서|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue-v2/progress.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue-v2/progress.json`|
|복구 설정|[recovery.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue-v2/recovery.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue-v2/recovery.json`|
|소스·입력·버전|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue-v2/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue-v2/run.json`|
|위치·신뢰도|[localization.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-shift/localization.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-shift/localization.csv`|
|성공 및 회귀 전환|[pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-shift/pairs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-shift/pairs.csv`|
|소스·입력·버전|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-shift/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-shift/run.json`|
|모델별 판정|[shift.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-shift/shift.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-shift/shift.csv`|
|도메인별 통계와 시간|[shift.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-shift/shift.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-shift/shift.json`|
|조건별 집계|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-shift/summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-shift/summary.csv`|
|진단 실패 이력|[failed-v1.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-twins/failed-v1.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-twins/failed-v1.json`|
|소스·입력·버전|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-twins/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-twins/run.json`|
|조건별 집계|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-twins/summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-twins/summary.csv`|
|부재 대조 원장|[twins.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-twins/twins.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-twins/twins.csv`|
|CPU 입력 대조|[inputs.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-inputs/inputs.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-inputs/inputs.json`|
|소스·입력·버전|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-inputs/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-inputs/run.json`|
|소스·입력·버전|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen/run.json`|
|등록 요청 이력|[submissions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen/submissions.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen/submissions.json`|
|소스·입력·버전|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-select/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-select/run.json`|
|표본 계약|[screen.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-select/screen.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-select/screen.json`|
|검사 코드|[test_phase10_finish.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_finish.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_finish.py`|
