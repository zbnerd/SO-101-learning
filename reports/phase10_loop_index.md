# Phase 10.2 · 폐루프 평가 산출물 색인

실험 ID는 `phase10-loop-v1`이다. [보고서](phase10_loop.md)에서 결과와 한계를 확인할 수 있다. 원본 관측, 가중치, 600 Hz 명령과 원장은 비공개 Kaggle에서 보존한다.

## Kaggle 저장본

아래 경로는 해당 실행의 `/kaggle/working/` 기준이다. 각 작업의 run.json에 전체 원격 목록과 회수 파일 지문을 기록했다.

|실행본|용도와 주요 출력 경로|
|---|---|
|[whole-resume v2](https://www.kaggle.com/code/geekdele/so101-rpl-whole-resume/versions/2)|동결 가중치 `rpl_whole_mix/final.pt`|
|[loop-dev v1](https://www.kaggle.com/code/geekdele/so101-rpl-loop-dev/versions/1)|개발 `trials.csv`와 `safety.csv`|
|[loop-proof v1](https://www.kaggle.com/code/geekdele/so101-rpl-loop-proof/versions/1)|개발 대조 `audit.csv`, `instances.csv`, `masks.csv`|
|[loop-visual v1](https://www.kaggle.com/code/geekdele/so101-rpl-loop-visual/versions/1)|첫 정지 진단 채점 오류로 제외|
|[loop-visual v2](https://www.kaggle.com/code/geekdele/so101-rpl-loop-visual/versions/2)|정지 대조 `visual.csv`|
|[loop-a v1](https://www.kaggle.com/code/geekdele/so101-rpl-loop-a/versions/1)|본실험 `trials.csv`, `observations.csv`, `adoptions.csv`, `replay.zip`, `full.zip`, `blocks/`|
|[loop-b v1](https://www.kaggle.com/code/geekdele/so101-rpl-loop-b/versions/1)|본실험 `trials.csv`, `observations.csv`, `adoptions.csv`, `replay.zip`, `full.zip`, `blocks/`|
|[loop-c v1](https://www.kaggle.com/code/geekdele/so101-rpl-loop-c/versions/1)|본실험 `trials.csv`, `observations.csv`, `adoptions.csv`, `replay.zip`, `full.zip`, `blocks/`|
|[loop-audit v1](https://www.kaggle.com/code/geekdele/so101-rpl-loop-audit/versions/1)|0스텝 사례의 하중 필드 오류로 제외|
|[loop-audit v2](https://www.kaggle.com/code/geekdele/so101-rpl-loop-audit/versions/2)|본실험 사후 검증 `audit.csv`, `instances.csv`, `masks.csv`|

## 로컬 절대경로와 GitHub

기준 커밋 이후 이번 연구에 추가·변경한 150개 파일이다. 경로를 누르면 해당 GitHub 파일이 열린다.

### 연구 관리 문서

|용도|파일|
|---|---|
|연구 범위와 제외 규칙|[`/home/rokey/SO101-Robot-Learning/AGENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|기능별 검증 범위|[`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|채택 근거|[`/home/rokey/SO101-Robot-Learning/DECISIONS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|실험 설계|[`/home/rokey/SO101-Robot-Learning/DESIGN.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|실측과 운영 이력|[`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|남은 기능 격차|[`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|인식과 제어 연결|[`/home/rokey/SO101-Robot-Learning/PIPELINE.md`](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|단계별 요약|[`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|

### figures/phase10/loop

|용도|파일|
|---|---|
|기본과 시각 무작위화|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/appearance.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/appearance.png)|

### figures/phase10/loop/development

|용도|파일|
|---|---|
|실패 단계 분포|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/development/failures.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/development/failures.png)|
|XYZ 오차와 T5|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/development/geometry.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/development/geometry.png)|
|완료율과 위치별 히트맵|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/development/outcomes.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/development/outcomes.png)|
|전 단계 도달률과 조건부 비율|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/development/pipeline.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/development/pipeline.png)|
|림 손실과 처리 지연|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/development/sensing.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/development/sensing.png)|

### figures/phase10/loop

|용도|파일|
|---|---|
|실패 단계 분포|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/failures.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/failures.png)|
|XYZ 오차와 T5|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/geometry.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/geometry.png)|

### figures/phase10/loop/loop-a

|용도|파일|
|---|---|
|축약 궤적 재생본|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/loop-a/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/loop-a/replay.zip)|

### figures/phase10/loop/loop-b

|용도|파일|
|---|---|
|축약 궤적 재생본|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/loop-b/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/loop-b/replay.zip)|

### figures/phase10/loop/loop-c

|용도|파일|
|---|---|
|축약 궤적 재생본|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/loop-c/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/loop-c/replay.zip)|

### figures/phase10/loop/loop-dev

|용도|파일|
|---|---|
|축약 궤적 재생본|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/loop-dev/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/loop-dev/replay.zip)|

### figures/phase10/loop

|용도|파일|
|---|---|
|완료율과 위치별 히트맵|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/outcomes.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/outcomes.png)|
|전 단계 도달률과 조건부 비율|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/pipeline.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/pipeline.png)|
|림 손실과 처리 지연|[`/home/rokey/SO101-Robot-Learning/figures/phase10/loop/sensing.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/loop/sensing.png)|

### reports

|용도|파일|
|---|---|
|실험 및 분석 보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase10_loop.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_loop.md)|
|index|[`/home/rokey/SO101-Robot-Learning/reports/phase10_loop_index.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_loop_index.md)|
|Phase 10 계획|[`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md)|

### research

|용도|파일|
|---|---|
|원장과 자세 검증|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_audit.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_audit.py)|
|실행본 및 축약본 확인|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_collect.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_collect.py)|
|비공개 작업 구성|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_cpu.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_cpu.py)|
|버전별 목록과 결과 회수|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_fetch.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_fetch.py)|
|과거 시드·장면 지문 검사|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_overlap.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_overlap.py)|
|그래프 생성|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_plots.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_plots.py)|
|실시간 제어와 기록|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_roll.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_roll.py)|
|동결 가중치·마스크 제안|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_sensor.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_sensor.py)|
|네 조건의 대응 분석|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_stats.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_stats.py)|
|Ubuntu 재생기|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_viewer.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_viewer.py)|
|정지 외관 및 통 부재 대조|[`/home/rokey/SO101-Robot-Learning/research/phase10_loop_visual.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_loop_visual.py)|

### results/phase10-loop-v1/analysis

|용도|파일|
|---|---|
|기본과 시각 무작위화|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/appearance.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/appearance.csv)|
|마스크의 추가 거부와 완료 변화|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/arbitration.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/arbitration.csv)|
|마스크 적중 후 미완료|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/blocked.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/blocked.csv)|
|시도별 통합 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/cases.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/cases.csv)|
|도달 조건별 비율|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/conditional.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/conditional.csv)|
|McNemar 대응 검정|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/contrasts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/contrasts.csv)|
|실패별 세부 증거|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/diagnosis.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/diagnosis.csv)|
|실패 단계 분포|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/failures.csv)|
|주 비교의 성공과 실패 전환|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/flips.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/flips.csv)|
|호출 간격과 30 Hz 비교|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/gaps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/gaps.csv)|
|최종 검증 내역|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/integrity.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/integrity.json)|
|계획 질의|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/queries.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/queries.csv)|
|전체 및 위치별 성과|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/rates.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/rates.csv)|
|후보와 최종 거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/reasons.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/reasons.csv)|
|호출과 실제 반영 연결|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/reflection.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/reflection.csv)|
|동일 Depth 테두리 비교|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/rim.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/rim.csv)|
|단계와 판정|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/stages.csv)|
|종합 통계와 무결성|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/summary.json)|
|지연·간격·오차 분포|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/timing.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/timing.csv)|
|동일 배치 성공·실패 전환|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/analysis/transitions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/analysis/transitions.csv)|

### results/phase10-loop-v1

|용도|파일|
|---|---|
|원장 감사 수정 이력|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/audit-repair.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/audit-repair.json)|
|개발 규약|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development.json)|

### results/phase10-loop-v1/development

|용도|파일|
|---|---|
|마스크의 추가 거부와 완료 변화|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/arbitration.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/arbitration.csv)|
|마스크 적중 후 미완료|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/blocked.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/blocked.csv)|
|시도별 통합 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/cases.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/cases.csv)|
|도달 조건별 비율|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/conditional.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/conditional.csv)|
|McNemar 대응 검정|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/contrasts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/contrasts.csv)|
|실패별 세부 증거|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/diagnosis.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/diagnosis.csv)|
|실패 단계 분포|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/failures.csv)|
|호출 간격과 30 Hz 비교|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/gaps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/gaps.csv)|
|계획 질의|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/queries.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/queries.csv)|
|전체 및 위치별 성과|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/rates.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/rates.csv)|
|후보와 최종 거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/reasons.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/reasons.csv)|
|호출과 실제 반영 연결|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/reflection.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/reflection.csv)|
|동일 Depth 테두리 비교|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/rim.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/rim.csv)|
|단계와 판정|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/stages.csv)|
|종합 통계와 무결성|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/summary.json)|
|지연·간격·오차 분포|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/timing.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/timing.csv)|
|동일 배치 성공·실패 전환|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/development/transitions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/development/transitions.csv)|

### results/phase10-loop-v1

|용도|파일|
|---|---|
|중복 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/exclusions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/exclusions.csv)|
|중복 검사|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/exclusions.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/exclusions.json)|
|평가 동결|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/freeze.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/freeze.json)|

### results/phase10-loop-v1/loop-a

|용도|파일|
|---|---|
|FSM 반영 시각과 추정값|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/adoptions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/adoptions.csv)|
|각도 탐색 기록|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/angles.csv)|
|T5 후보와 기각 사유|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/choices.csv)|
|FSM 전이|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/events.csv)|
|관측 동작과 거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/looks.csv)|
|시각·Depth·제안·거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/observations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/observations.csv)|
|후보 경유점|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/poses.csv)|
|압축 원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/receipts.csv)|
|재관측·재계획|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/requests.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/requests.csv)|
|저장본과 SHA-256|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/run.json)|
|Kaggle 실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/runtime.json)|
|단계와 판정|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/stages.csv)|
|시도별 물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/trials.csv)|
|시야별 증거|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-a/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-a/views.csv)|

### results/phase10-loop-v1/loop-audit

|용도|파일|
|---|---|
|원장과 자세 검증|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-audit/audit.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-audit/audit.csv)|
|큐브 인식 사후 정합|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-audit/instances.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-audit/instances.csv)|
|분할 결과와 림 증거|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-audit/masks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-audit/masks.csv)|
|저장본과 SHA-256|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-audit/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-audit/run.json)|
|Kaggle 실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-audit/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-audit/runtime.json)|

### results/phase10-loop-v1/loop-b

|용도|파일|
|---|---|
|FSM 반영 시각과 추정값|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/adoptions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/adoptions.csv)|
|각도 탐색 기록|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/angles.csv)|
|T5 후보와 기각 사유|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/choices.csv)|
|FSM 전이|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/events.csv)|
|관측 동작과 거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/looks.csv)|
|시각·Depth·제안·거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/observations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/observations.csv)|
|후보 경유점|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/poses.csv)|
|압축 원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/receipts.csv)|
|재관측·재계획|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/requests.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/requests.csv)|
|저장본과 SHA-256|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/run.json)|
|Kaggle 실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/runtime.json)|
|단계와 판정|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/stages.csv)|
|시도별 물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/trials.csv)|
|시야별 증거|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-b/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-b/views.csv)|

### results/phase10-loop-v1/loop-c

|용도|파일|
|---|---|
|FSM 반영 시각과 추정값|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/adoptions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/adoptions.csv)|
|각도 탐색 기록|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/angles.csv)|
|T5 후보와 기각 사유|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/choices.csv)|
|FSM 전이|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/events.csv)|
|관측 동작과 거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/looks.csv)|
|시각·Depth·제안·거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/observations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/observations.csv)|
|후보 경유점|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/poses.csv)|
|압축 원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/receipts.csv)|
|재관측·재계획|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/requests.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/requests.csv)|
|저장본과 SHA-256|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/run.json)|
|Kaggle 실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/runtime.json)|
|단계와 판정|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/stages.csv)|
|시도별 물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/trials.csv)|
|시야별 증거|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-c/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-c/views.csv)|

### results/phase10-loop-v1/loop-dev

|용도|파일|
|---|---|
|FSM 반영 시각과 추정값|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/adoptions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/adoptions.csv)|
|T5 후보와 기각 사유|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/choices.csv)|
|FSM 전이|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/events.csv)|
|관측 동작과 거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/looks.csv)|
|시각·Depth·제안·거부|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/observations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/observations.csv)|
|후보 경유점|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/poses.csv)|
|압축 원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/receipts.csv)|
|재관측·재계획|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/requests.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/requests.csv)|
|저장본과 SHA-256|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/run.json)|
|Kaggle 실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/runtime.json)|
|음성 대조|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/safety.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/safety.csv)|
|단계와 판정|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/stages.csv)|
|시도별 물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/trials.csv)|
|시야별 증거|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-dev/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-dev/views.csv)|

### results/phase10-loop-v1/loop-proof

|용도|파일|
|---|---|
|원장과 자세 검증|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-proof/audit.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-proof/audit.csv)|
|큐브 인식 사후 정합|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-proof/instances.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-proof/instances.csv)|
|분할 결과와 림 증거|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-proof/masks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-proof/masks.csv)|
|저장본과 SHA-256|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-proof/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-proof/run.json)|
|Kaggle 실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-proof/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-proof/runtime.json)|

### results/phase10-loop-v1/loop-visual

|용도|파일|
|---|---|
|저장본과 SHA-256|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-visual/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-visual/run.json)|
|Kaggle 실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-visual/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-visual/runtime.json)|
|정지 외관 및 통 부재 대조|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/loop-visual/visual.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/loop-visual/visual.csv)|

### results/phase10-loop-v1

|용도|파일|
|---|---|
|외관 대조 수정 이력|[`/home/rokey/SO101-Robot-Learning/results/phase10-loop-v1/visual-repair.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-loop-v1/visual-repair.json)|

### tests

|용도|파일|
|---|---|
|신규 테스트|[`/home/rokey/SO101-Robot-Learning/tests/test_phase10_loop.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_loop.py)|
