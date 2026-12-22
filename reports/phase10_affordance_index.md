# Phase 10.4 확장과 10.5·10.6 산출물

[보고서](phase10_affordance.md) · [검증 범위](../CAPABILITY_MATRIX.md) · [결정](../DECISIONS.md)

## 비공개 Kaggle CPU 저장본

경로는 각 실행의 `/kaggle/working/` 기준이다. 버전별 run.json이 원격 전체 파일 목록과 로컬로 회수한 결과의 SHA-256을 제공한다. 원본 RGB-D, 600 Hz 상태와 가중치는 Kaggle에서만 보관한다.

|실행본|주요 원격 출력|
|---|---|
|[pilot v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-pilot/versions/1)|메타데이터 오류로 제외|
|[BC v2](https://www.kaggle.com/code/geekdele/so101-bc-act-4367-offline/versions/2)|상단 인코더 입력 `real4367_bc_resume.pt`|
|[aff-data-a v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-data-a/versions/1)|`actions.csv` · `baseline.csv` · `previews.csv` · `receipts.csv` · `runtime.json` · `branches/<seed>/record.npz` · `branches/<seed>/receipt.json`|
|[aff-data-b v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-data-b/versions/1)|`actions.csv` · `baseline.csv` · `previews.csv` · `receipts.csv` · `runtime.json` · `branches/<seed>/record.npz` · `branches/<seed>/receipt.json`|
|[aff-data-c v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-data-c/versions/1)|`actions.csv` · `baseline.csv` · `previews.csv` · `receipts.csv` · `runtime.json` · `branches/<seed>/record.npz` · `branches/<seed>/receipt.json`|
|[aff-fit v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-fit/versions/1)|`affordance.joblib` · `affordance.json` · `diagnostic_forecast.csv` · `diagnostic_policies.csv` · `diagnostic_quality.csv` · `diagnostic_selection.csv` · `diagnostic_steps.csv` · `runtime.json` · `validation_forecast.csv` · `validation_policies.csv` · `validation_quality.csv` · `validation_selection.csv` · `validation_steps.csv`|
|[aff-hard v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-hard/versions/1)|`actions.csv` · `previews.csv` · `receipts.csv` · `runtime.json` · `branches/<seed>/record.npz` · `branches/<seed>/receipt.json`|
|[aff-live v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-live/versions/1)|`live.csv` · `runtime.json`|
|[aff-pilot v2](https://www.kaggle.com/code/geekdele/so101-rpl-aff-pilot/versions/2)|`extra.joblib` · `forecast.csv` · `quality.csv` · `runtime.json` · `selection.csv` · `so101_view_d1rd2eqt/decisions.csv` · `so101_view_d1rd2eqt/metrics.json` · `so101_view_d1rd2eqt/view_models.joblib`|
|[aff-probe v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-probe/versions/1)|`actions.csv` · `baseline.csv` · `previews.csv` · `receipts.csv` · `runtime.json` · `branches/<seed>/record.npz` · `branches/<seed>/receipt.json`|
|[aff-score v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-score/versions/1)|`runtime.json` · `test_forecast.csv` · `test_policies.csv` · `test_quality.csv` · `test_selection.csv` · `test_steps.csv`|
|[aff-test-a v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-test-a/versions/1)|`actions.csv` · `baseline.csv` · `live.csv` · `previews.csv` · `receipts.csv` · `runtime.json` · `branches/<seed>/record.npz` · `branches/<seed>/receipt.json`|
|[aff-test-b v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-test-b/versions/1)|`actions.csv` · `baseline.csv` · `live.csv` · `previews.csv` · `receipts.csv` · `runtime.json` · `branches/<seed>/record.npz` · `branches/<seed>/receipt.json`|
|[aff-test-c v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-test-c/versions/1)|`actions.csv` · `baseline.csv` · `live.csv` · `previews.csv` · `receipts.csv` · `runtime.json` · `branches/<seed>/record.npz` · `branches/<seed>/receipt.json`|
|[aff-turn v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-turn/versions/1)|`runtime.json` · `turns.csv` · `turn-<seed>-<action>.npz`|

## 로컬 경로와 GitHub

이번 변경 139개 파일을 모았다. 링크는 main의 해당 파일로 열린다.

### 연구 관리

|용도|파일|
|---|---|
|민감한 원장 제외|[`/home/rokey/SO101-Robot-Learning/.gitignore`](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|
|단계별 운영 지침|[`/home/rokey/SO101-Robot-Learning/AGENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|능력별 검증 범위|[`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|모델 및 실험 판단|[`/home/rokey/SO101-Robot-Learning/DECISIONS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|모듈과 정보 경계|[`/home/rokey/SO101-Robot-Learning/DESIGN.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|실측과 오류|[`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|미검증 범위|[`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|관측 요청의 입출력|[`/home/rokey/SO101-Robot-Learning/PIPELINE.md`](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|진행 요약|[`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|

### figures/phase10/affordance

|용도|파일|
|---|---|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/figures/phase10/affordance/test_actions.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/affordance/test_actions.png)|
|모델 확률 신뢰도|[`/home/rokey/SO101-Robot-Learning/figures/phase10/affordance/test_curves.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/affordance/test_curves.png)|
|신뢰구간과 득실|[`/home/rokey/SO101-Robot-Learning/figures/phase10/affordance/test_paired.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/affordance/test_paired.png)|
|팔 이동과 관측 결과|[`/home/rokey/SO101-Robot-Learning/figures/phase10/affordance/turns.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/affordance/turns.png)|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/figures/phase10/affordance/validation_actions.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/affordance/validation_actions.png)|
|모델 확률 신뢰도|[`/home/rokey/SO101-Robot-Learning/figures/phase10/affordance/validation_curves.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/affordance/validation_curves.png)|
|신뢰구간과 득실|[`/home/rokey/SO101-Robot-Learning/figures/phase10/affordance/validation_paired.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/affordance/validation_paired.png)|

### reports

|용도|파일|
|---|---|
|연구 보고와 트러블슈팅|[`/home/rokey/SO101-Robot-Learning/reports/phase10_affordance.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_affordance.md)|
|산출물 색인|[`/home/rokey/SO101-Robot-Learning/reports/phase10_affordance_index.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_affordance_index.md)|
|후속 연구 계획|[`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md)|

### research

|용도|파일|
|---|---|
|10b 입력 일치와 노트북 구성|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_book.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_book.py)|
|장면별 분기와 정지 관측 수집|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_capture.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_capture.py)|
|비공개 출력 대조|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_collect.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_collect.py)|
|장면 분할과 CPU 노트북 조립|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_cpu.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_cpu.py)|
|이력·중단 조건·보상|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_decide.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_decide.py)|
|순차 카메라 요청|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_live.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_live.py)|
|확률 및 순위 지표|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_metrics.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_metrics.py)|
|예비 재현과 트리 비교|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_pilot.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_pilot.py)|
|사후 분석과 시각화|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_report.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_report.py)|
|데이터 연결·모델 동결|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_study.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_study.py)|
|학습과 동결 채점|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_train.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_train.py)|
|사전 검사 후 LOOK 복제 실험|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_turn.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_turn.py)|
|관측 정책 비교 화면|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_viewer.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_viewer.py)|
|센서 특징과 행동|[`/home/rokey/SO101-Robot-Learning/research/phase10_aff_views.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_aff_views.py)|

### results/phase10-affordance-v1/aff-data-a

|용도|파일|
|---|---|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-a/actions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-a/actions.csv)|
|9y G 관측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-a/baseline.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-a/baseline.csv)|
|팔 동작 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-a/previews.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-a/previews.csv)|
|원격 원장 지문과 용량|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-a/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-a/receipts.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-a/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-a/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-a/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-a/runtime.json)|

### results/phase10-affordance-v1/aff-data-b

|용도|파일|
|---|---|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-b/actions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-b/actions.csv)|
|9y G 관측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-b/baseline.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-b/baseline.csv)|
|팔 동작 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-b/previews.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-b/previews.csv)|
|원격 원장 지문과 용량|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-b/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-b/receipts.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-b/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-b/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-b/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-b/runtime.json)|

### results/phase10-affordance-v1/aff-data-c

|용도|파일|
|---|---|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-c/actions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-c/actions.csv)|
|9y G 관측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-c/baseline.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-c/baseline.csv)|
|팔 동작 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-c/previews.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-c/previews.csv)|
|원격 원장 지문과 용량|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-c/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-c/receipts.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-c/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-c/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-data-c/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-data-c/runtime.json)|

### results/phase10-affordance-v1/aff-fit

|용도|파일|
|---|---|
|행동별 확률·실측|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/diagnostic_forecast.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/diagnostic_forecast.csv)|
|시점 선택·비용·보상|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/diagnostic_policies.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/diagnostic_policies.csv)|
|ROC·AP·Brier·ECE|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/diagnostic_quality.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/diagnostic_quality.csv)|
|Top-K와 사후 상한|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/diagnostic_selection.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/diagnostic_selection.csv)|
|단계별 선택과 예측|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/diagnostic_steps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/diagnostic_steps.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/runtime.json)|
|행동별 확률·실측|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/validation_forecast.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/validation_forecast.csv)|
|시점 선택·비용·보상|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/validation_policies.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/validation_policies.csv)|
|ROC·AP·Brier·ECE|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/validation_quality.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/validation_quality.csv)|
|Top-K와 사후 상한|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/validation_selection.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/validation_selection.csv)|
|단계별 선택과 예측|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-fit/validation_steps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-fit/validation_steps.csv)|

### results/phase10-affordance-v1/aff-hard

|용도|파일|
|---|---|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-hard/actions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-hard/actions.csv)|
|팔 동작 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-hard/previews.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-hard/previews.csv)|
|원격 원장 지문과 용량|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-hard/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-hard/receipts.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-hard/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-hard/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-hard/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-hard/runtime.json)|

### results/phase10-affordance-v1/aff-live

|용도|파일|
|---|---|
|순차 카메라 요청|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-live/live.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-live/live.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-live/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-live/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-live/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-live/runtime.json)|

### results/phase10-affordance-v1/aff-pilot

|용도|파일|
|---|---|
|행동별 확률·실측|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-pilot/forecast.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-pilot/forecast.csv)|
|ROC·AP·Brier·ECE|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-pilot/quality.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-pilot/quality.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-pilot/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-pilot/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-pilot/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-pilot/runtime.json)|
|Top-K와 사후 상한|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-pilot/selection.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-pilot/selection.csv)|

### results/phase10-affordance-v1/aff-probe

|용도|파일|
|---|---|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-probe/actions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-probe/actions.csv)|
|9y G 관측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-probe/baseline.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-probe/baseline.csv)|
|팔 동작 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-probe/previews.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-probe/previews.csv)|
|원격 원장 지문과 용량|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-probe/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-probe/receipts.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-probe/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-probe/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-probe/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-probe/runtime.json)|

### results/phase10-affordance-v1/aff-score

|용도|파일|
|---|---|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-score/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-score/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-score/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-score/runtime.json)|
|행동별 확률·실측|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-score/test_forecast.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-score/test_forecast.csv)|
|시점 선택·비용·보상|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-score/test_policies.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-score/test_policies.csv)|
|ROC·AP·Brier·ECE|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-score/test_quality.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-score/test_quality.csv)|
|Top-K와 사후 상한|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-score/test_selection.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-score/test_selection.csv)|
|단계별 선택과 예측|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-score/test_steps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-score/test_steps.csv)|

### results/phase10-affordance-v1/aff-test-a

|용도|파일|
|---|---|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-a/actions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-a/actions.csv)|
|9y G 관측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-a/baseline.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-a/baseline.csv)|
|순차 카메라 요청|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-a/live.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-a/live.csv)|
|팔 동작 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-a/previews.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-a/previews.csv)|
|원격 원장 지문과 용량|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-a/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-a/receipts.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-a/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-a/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-a/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-a/runtime.json)|

### results/phase10-affordance-v1/aff-test-b

|용도|파일|
|---|---|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-b/actions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-b/actions.csv)|
|9y G 관측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-b/baseline.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-b/baseline.csv)|
|순차 카메라 요청|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-b/live.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-b/live.csv)|
|팔 동작 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-b/previews.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-b/previews.csv)|
|원격 원장 지문과 용량|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-b/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-b/receipts.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-b/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-b/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-b/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-b/runtime.json)|

### results/phase10-affordance-v1/aff-test-c

|용도|파일|
|---|---|
|행동과 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-c/actions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-c/actions.csv)|
|9y G 관측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-c/baseline.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-c/baseline.csv)|
|순차 카메라 요청|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-c/live.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-c/live.csv)|
|팔 동작 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-c/previews.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-c/previews.csv)|
|원격 원장 지문과 용량|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-c/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-c/receipts.csv)|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-c/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-c/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-test-c/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-test-c/runtime.json)|

### results/phase10-affordance-v1/aff-turn

|용도|파일|
|---|---|
|실행본·원격 파일·해시|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-turn/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-turn/run.json)|
|실행 환경 및 설정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-turn/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-turn/runtime.json)|
|팔 이동과 관측 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/aff-turn/turns.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/aff-turn/turns.csv)|

### results/phase10-affordance-v1

|용도|파일|
|---|---|
|신규 개발 및 진단 배정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/allocation.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/allocation.json)|

### results/phase10-affordance-v1/analysis

|용도|파일|
|---|---|
|과거 연구 자료 감사|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/archives.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/archives.json)|
|수집 처리량과 크기|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/collection.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/collection.csv)|
|난조건별 진단|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/hard.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/hard.csv)|
|순차 카메라 요청|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/live.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/live.json)|
|정책별 요약|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/summary.json)|
|기존 실패 사유별 전환|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/test_causes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/test_causes.csv)|
|모델 확률 신뢰도|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/test_curves.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/test_curves.csv)|
|장면 대응 검정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/test_pairs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/test_pairs.csv)|
|위치별 성공률·비용|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/test_rates.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/test_rates.csv)|
|단계별 보상 기여 평균|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/test_rewards.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/test_rewards.csv)|
|장면별 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/test_scenes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/test_scenes.csv)|
|성공 손실과 신규 확인|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/test_switches.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/test_switches.csv)|
|정지·팔 관측 상한|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/turn_scenes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/turn_scenes.csv)|
|팔 이동과 관측 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/turns.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/turns.csv)|
|기존 실패 사유별 전환|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/validation_causes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/validation_causes.csv)|
|모델 확률 신뢰도|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/validation_curves.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/validation_curves.csv)|
|장면 대응 검정|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/validation_pairs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/validation_pairs.csv)|
|위치별 성공률·비용|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/validation_rates.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/validation_rates.csv)|
|단계별 보상 기여 평균|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/validation_rewards.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/validation_rewards.csv)|
|장면별 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/validation_scenes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/validation_scenes.csv)|
|성공 손실과 신규 확인|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/analysis/validation_switches.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/analysis/validation_switches.csv)|

### results/phase10-affordance-v1

|용도|파일|
|---|---|
|독립 평가 동결|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/freeze.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/freeze.json)|
|순차 카메라 요청|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/live.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/live.json)|
|예비 오류 복구 대조|[`/home/rokey/SO101-Robot-Learning/results/phase10-affordance-v1/pilot-repair.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-affordance-v1/pilot-repair.json)|

### tests

|용도|파일|
|---|---|
|자동 회귀 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase10_aff.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_aff.py)|
