# Phase 10.2·10.3 · 저장본, 재현 코드 및 결과 색인

[보고서](phase10_screen.md) · [이전 색인](phase10_finish_index.md) · 2026-12-22 KST

## 비공개 원격 보관

가중치와 원본 영상은 로컬과 GitHub에 복사하지 않았다. 각 경로는 해당 버전의 Kaggle Output을 가리킨다. 파일 목록은 CLI의 기본 파일명 단위이며 중복 이름은 각 설정의 디렉터리 아래에 있다.

|용도|Kaggle 버전|원격 경로|
|---|---|---|
|사용자 학습 완료|[actions-guard v2](https://www.kaggle.com/code/geekdele/so101-rpl-actions-guard/versions/2)|/kaggle/working/rpl_actions_real/{bc,goal_bc,act,diffusion}-final.pt 및 resume-{0,1}.pt, history.jsonl, progress.json, train.log|
|사용자 학습 완료|[mix-screen v2](https://www.kaggle.com/code/geekdele/so101-rpl-mix-screen/versions/2)|/kaggle/working/rpl_screen_*/{best.pt,final.pt,resume-0.pt,resume-1.pt,progress.json,train.log}|
|행동 저장 검사|[actions-guard-receipt-v2 v1](https://www.kaggle.com/code/geekdele/so101-rpl-actions-guard-receipt-v2/versions/1)|/kaggle/working/full_receipt.json|
|행동 표본 대조|[actions-horizon v1](https://www.kaggle.com/code/geekdele/so101-rpl-actions-horizon/versions/1)|/kaggle/working/horizon.json|
|저장·패널과 대응 대조|[mix-screen-audit v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-screen-audit/versions/1)|/kaggle/working/mix_receipt.json, timing.json, screen_pairs.csv|
|[코드만 등록](https://www.kaggle.com/code/geekdele/so101-rpl-mix-repeat/edit)|[mix-repeat v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-repeat/versions/1)|/kaggle/working/rpl_screen_*_s80[45]/ (예정)|

## 저장소 파일

|용도|로컬 절대 경로|GitHub main|
|---|---|---|
|연구 기록|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|연구 기록|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|연구 기록|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|연구 기록|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|연구 기록|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|연구 기록|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|연구 기록|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|
|첫 명령 및 시간별 오차|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/guard_mae.png`|[guard_mae.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/guard_mae.png)|
|정책별 학습 곡선|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/guard_train.png`|[guard_train.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/guard_train.png)|
|설정별 손실 곡선|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/mix_loss.png`|[mix_loss.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/mix_loss.png)|
|무작위 환경 적중과 오경보|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/mix_rates.png`|[mix_rates.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/mix_rates.png)|
|연구 계획|`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md`|[phase10_rpl.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md)|
|상세 결과와 재현|`/home/rokey/SO101-Robot-Learning/reports/phase10_screen.md`|[phase10_screen.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_screen.md)|
|동작 예측 길이와 기준선 검증|`/home/rokey/SO101-Robot-Learning/research/phase10_actions_horizon.py`|[phase10_actions_horizon.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_actions_horizon.py)|
|기존 실험 소스 호환|`/home/rokey/SO101-Robot-Learning/research/phase10_finish_book.py`|[phase10_finish_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_finish_book.py)|
|혼합 표본과 시드 분리|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_data.py`|[phase10_mix_data.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_data.py)|
|저장 검사와 영상 대조|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_receipt.py`|[phase10_mix_receipt.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_receipt.py)|
|CPU 지표와 등록본 대조|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_collect.py`|[phase10_rpl_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_collect.py)|
|비공개 노트북 구성과 이전 버전 보존|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_draft.py`|[phase10_rpl_draft.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_draft.py)|
|후속 CPU·GPU 생성|`/home/rokey/SO101-Robot-Learning/research/phase10_screen_book.py`|[phase10_screen_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_screen_book.py)|
|수치 집계와 시각화|`/home/rokey/SO101-Robot-Learning/research/phase10_screen_report.py`|[phase10_screen_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_screen_report.py)|
|사용자 실행본 원장 검사|`/home/rokey/SO101-Robot-Learning/research/phase10_screen_saved.py`|[phase10_screen_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_screen_saved.py)|
|행동 가중치·재개본 무결성|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-guard-receipt-v2/full_receipt.json`|[full_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-guard-receipt-v2/full_receipt.json)|
|버전·입력·소스 서명|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-guard-receipt-v2/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-guard-receipt-v2/run.json)|
|모델별 명령 오차|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-guard-v2/errors.csv`|[errors.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-guard-v2/errors.csv)|
|원격 출력 이름 목록|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-guard-v2/files.txt`|[files.txt](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-guard-v2/files.txt)|
|저장 시점별 학습 로그|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-guard-v2/history.jsonl`|[history.jsonl](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-guard-v2/history.jsonl)|
|행동 학습·검증 최종 지표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-guard-v2/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-guard-v2/progress.json)|
|버전·입력·소스 서명|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-guard-v2/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-guard-v2/run.json)|
|행동 기준선과 8시점 오차|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-horizon/horizon.json`|[horizon.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-horizon/horizon.json)|
|버전·입력·소스 서명|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-horizon/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-horizon/run.json)|
|버전·입력·소스 서명|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-repeat/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-repeat/run.json)|
|26개 설정의 재개본·가중치 검사|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-audit/mix_receipt.json`|[mix_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-audit/mix_receipt.json)|
|버전·입력·소스 서명|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-audit/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-audit/run.json)|
|검토 패널과 대응 장면별 예측 지표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-audit/screen_pairs.csv`|[screen_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-audit/screen_pairs.csv)|
|추론·채점 소요 시간|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-audit/timing.json`|[timing.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-audit/timing.json)|
|원격 출력 이름 목록|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/files.txt`|[files.txt](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/files.txt)|
|위치별 대응표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/location_vs_E.csv`|[location_vs_E.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/location_vs_E.csv)|
|기존 E 대응표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/paired_vs_E.csv`|[paired_vs_E.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/paired_vs_E.csv)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_000_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_000_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_000_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_000_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_010_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_010_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_010_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_010_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_025_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_025_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_025_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_025_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_050_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_050_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_050_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_050_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_075_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_075_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_075_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_075_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_090_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_090_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_090_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_090_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_100_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_common_100_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_000_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_000_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_000_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_000_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_010_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_010_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_010_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_010_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_025_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_025_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_025_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_025_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_050_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_050_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_050_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_050_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_075_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_075_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_075_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_075_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_090_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_090_0/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_090_1/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_090_1/progress.json)|
|조건별 학습 곡선과 검증 결과|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_100_0/progress.json`|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/rpl_screen_full_100_0/progress.json)|
|버전·입력·소스 서명|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/run.json)|
|전체 선별 지표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/summary.csv`|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/summary.csv)|
|전체 선별 지표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-screen-v2/summary.json`|[summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-screen-v2/summary.json)|
|자동 회귀 검사|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_screen.py`|[test_phase10_screen.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_screen.py)|
|산출물 색인|`/home/rokey/SO101-Robot-Learning/reports/phase10_screen_index.md`|[phase10_screen_index.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_screen_index.md)|
