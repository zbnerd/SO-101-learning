# Phase 9m 산출물 색인

[연구 보고서](phase09_fsm.md) · [판정](../DECISIONS.md) · [비공개 정상·복구·정지 시연](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7)

아래 경로는 작업 브랜치 main의 파일이다. 본 실험과 Control은 비공개 Kaggle CPU 노트북이다. 시연 원본과 영상은 Kaggle에서만 보관한다.

## 상세 보고서

|용도|로컬 절대 경로|GitHub|Kaggle 출력 또는 작성 위치|
|---|---|---|---|
|연구 가설·수식·결과·한계|`/home/rokey/SO101-Robot-Learning/reports/phase09_fsm.md`|[phase09_fsm.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_fsm.md)|저장소|
|전체 산출물 색인|`/home/rokey/SO101-Robot-Learning/reports/phase09_fsm_files.md`|[phase09_fsm_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_fsm_files.md)|저장소|

## 그래프

|용도|로컬 절대 경로|GitHub|Kaggle 출력 또는 작성 위치|
|---|---|---|---|
|두 HOME 계획과 실제 복귀 궤적|`/home/rokey/SO101-Robot-Learning/figures/phase09/fsm/home.png`|[home.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fsm/home.png)|Kaggle 지표의 로컬 집계|
|최초·복구·안전 정지와 상태군별 비율|`/home/rokey/SO101-Robot-Learning/figures/phase09/fsm/outcomes.png`|[outcomes.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fsm/outcomes.png)|Kaggle 지표의 로컬 집계|
|정상 순서와 복구·종료 조건|`/home/rokey/SO101-Robot-Learning/figures/phase09/fsm/states.png`|[states.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fsm/states.png)|Kaggle 지표의 로컬 집계|
|정상·실패·복구 시각 비교|`/home/rokey/SO101-Robot-Learning/figures/phase09/fsm/timeline.png`|[timeline.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fsm/timeline.png)|Kaggle 지표의 로컬 집계|

## CSV와 JSON

|용도|로컬 절대 경로|GitHub|Kaggle 출력 또는 작성 위치|
|---|---|---|---|
|9l 순차와 FSM의 일치 여부|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/comparison.csv`|[comparison.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/comparison.csv)|Kaggle 지표의 로컬 집계|
|작업 시간과 후퇴 비용 통계|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/cost.csv`|[cost.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/cost.csv)|Kaggle 지표의 로컬 집계|
|평가 오류 · 시드별 작업 지표|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/fault.csv`|[fault.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/fault.csv)|[본 실험 v3](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/3) `/kaggle/working/fault.csv`|
|평가 오류 · 시각·상태 전이|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/fault_events.csv`|[fault_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/fault_events.csv)|[본 실험 v3](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/3) `/kaggle/working/fault_events.csv`|
|기존 하중 위 합성 신호 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/increments.csv`|[increments.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/increments.csv)|[본 실험 v5](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/5) `/kaggle/working/increments.csv`|
|시연 해시와 영상 디코딩 검증|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/media.json`|[media.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/media.json)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/working/media.json`|
|개발 오류 · 시드별 작업 지표|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/pilot.csv`|[pilot.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/pilot.csv)|[본 실험 v2](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/2) `/kaggle/working/pilot.csv`|
|개발 오류 · 시각·상태 전이|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/pilot_events.csv`|[pilot_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/pilot_events.csv)|[본 실험 v2](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/2) `/kaggle/working/pilot_events.csv`|
|성공률과 Wilson 95% 구간|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/rates.csv`|[rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/rates.csv)|Kaggle 지표의 로컬 집계|
|복구별 원인과 재진입 결과|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/recovery.csv`|[recovery.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/recovery.csv)|Kaggle 지표의 로컬 집계|
|순차 실행 30개 시드별 서명|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/reference.csv`|[reference.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/reference.csv)|[본 실험 v1](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/1) `/kaggle/working/reference.csv`|
|FSM 회귀 · 시드별 작업 지표|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/regression.csv`|[regression.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/regression.csv)|[Control v3](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/3) `/kaggle/working/regression.csv`|
|FSM 회귀 · 시각·상태 전이|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/regression_events.csv`|[regression_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/regression_events.csv)|[Control v3](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/3) `/kaggle/working/regression_events.csv`|
|복수 큐브와 점유 통의 독립 관측|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/repeat.csv`|[repeat.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/repeat.csv)|[본 실험 v5](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/5) `/kaggle/working/repeat.csv`|
|상태별 진입·정지·재시도와 체류 시간|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/states.csv`|[states.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/states.csv)|Kaggle 지표의 로컬 집계|
|신규 Test · 시드별 작업 지표|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/test.csv`|[test.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/test.csv)|[Control v6](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/6) `/kaggle/working/test.csv`|
|신규 Test · 시각·상태 전이|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/test_events.csv`|[test_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/test_events.csv)|[Control v6](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/6) `/kaggle/working/test_events.csv`|
|신규 Test · 실제 HOME 궤적·오차|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/test_home.csv`|[test_home.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/test_home.csv)|[Control v6](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/6) `/kaggle/working/test_home.csv`|
|신규 Test · 두 HOME 계획|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/test_plans.csv`|[test_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/test_plans.csv)|[Control v6](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/6) `/kaggle/working/test_plans.csv`|
|신규 Test · 실행 환경|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/test_runtime.json`|[test_runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/test_runtime.json)|[Control v6](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/6) `/kaggle/working/test_runtime.json`|
|두 번째 위치별 트랙·경로 진단|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/tracks.csv`|[tracks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/tracks.csv)|[Control v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/7) `/kaggle/working/tracks.csv`|
|Validation · 시드별 작업 지표|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/validation.csv`|[validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/validation.csv)|[Control v5](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/5) `/kaggle/working/validation.csv`|
|Validation · 시각·상태 전이|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/validation_events.csv`|[validation_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/validation_events.csv)|[Control v5](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/5) `/kaggle/working/validation_events.csv`|
|Validation · 실제 HOME 궤적·오차|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/validation_home.csv`|[validation_home.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/validation_home.csv)|[Control v5](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/5) `/kaggle/working/validation_home.csv`|
|Validation · 두 HOME 계획|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/validation_plans.csv`|[validation_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/validation_plans.csv)|[Control v5](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/5) `/kaggle/working/validation_plans.csv`|
|Validation · 실행 환경|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/validation_runtime.json`|[validation_runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/validation_runtime.json)|[Control v5](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/5) `/kaggle/working/validation_runtime.json`|
|비공개 실행본·환경·지표 해시|`/home/rokey/SO101-Robot-Learning/results/phase09-fsm-v1/versions.json`|[versions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fsm-v1/versions.json)|Kaggle 지표의 로컬 집계|

## 실행·분석 소스

|용도|로컬 절대 경로|GitHub|Kaggle 출력 또는 작성 위치|
|---|---|---|---|
|인양·유지 경계의 선택적 호출|`/home/rokey/SO101-Robot-Learning/research/phase09_carry_stability.py`|[phase09_carry_stability.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry_stability.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_carry_stability.py`|
|Kaggle 실행 모드·시드·해시|`/home/rokey/SO101-Robot-Learning/research/phase09_fsm.py`|[phase09_fsm.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_fsm.py`|
|작업 데이터, 상태 전이와 독립적 명령 차단|`/home/rokey/SO101-Robot-Learning/research/phase09_fsm_core.py`|[phase09_fsm_core.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm_core.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_fsm_core.py`|
|오프라인 분리축 검사 비용 비교|`/home/rokey/SO101-Robot-Learning/research/phase09_fsm_cost.py`|[phase09_fsm_cost.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm_cost.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_fsm_cost.py`|
|오류 주입군과 별도 채점|`/home/rokey/SO101-Robot-Learning/research/phase09_fsm_fault.py`|[phase09_fsm_fault.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm_fault.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_fsm_fault.py`|
|복귀 경유·RRT와 사전 검사|`/home/rokey/SO101-Robot-Learning/research/phase09_fsm_home.py`|[phase09_fsm_home.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm_home.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_fsm_home.py`|
|시연·시각 정합과 영상 기록|`/home/rokey/SO101-Robot-Learning/research/phase09_fsm_media.py`|[phase09_fsm_media.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm_media.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_fsm_media.py`|
|복수 트랙·점유·증분의 독립 진단|`/home/rokey/SO101-Robot-Learning/research/phase09_fsm_repeat.py`|[phase09_fsm_repeat.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm_repeat.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_fsm_repeat.py`|
|회수 지표 집계와 그래프 작성|`/home/rokey/SO101-Robot-Learning/research/phase09_fsm_report.py`|[phase09_fsm_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm_report.py)|저장소|
|파지·안착과 감시 연결, 복구|`/home/rokey/SO101-Robot-Learning/research/phase09_fsm_task.py`|[phase09_fsm_task.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm_task.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_fsm_task.py`|
|운반·해제·후퇴 단계의 선택적 실행 승인|`/home/rokey/SO101-Robot-Learning/research/phase09_place_task.py`|[phase09_place_task.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_task.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_place_task.py`|
|후퇴 IK·궤적과 경계 검사 구간 측정|`/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_motion.py`|[phase09_withdraw_motion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_motion.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_withdraw_motion.py`|
|후퇴 카메라와 점군 비용 분리|`/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_policy.py`|[phase09_withdraw_policy.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_policy.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_withdraw_policy.py`|
|후퇴 간격 검사의 비용 대조 연결|`/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_sweep.py`|[phase09_withdraw_sweep.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_sweep.py)|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7) `/kaggle/temp/so101_full/phase09_withdraw_sweep.py`|

## 자동 테스트

|용도|로컬 절대 경로|GitHub|Kaggle 출력 또는 작성 위치|
|---|---|---|---|
|상태 거부 및 보관 결과 회귀 검사|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_fsm.py`|[test_phase09_fsm.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_fsm.py)|저장소|

## 운영과 설계 문서

|용도|로컬 절대 경로|GitHub|Kaggle 출력 또는 작성 위치|
|---|---|---|---|
|시연·원본 제외, 검증 지표 허용|`/home/rokey/SO101-Robot-Learning/.gitignore`|[.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|저장소|
|9m 승인과 중단 범위|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|저장소|
|물체별 복귀와 반복 판정|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|저장소|
|채택·기각과 재검토 조건|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|저장소|
|정보 경계와 복구 가설|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|저장소|
|분할과 실행 결과|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|저장소|
|기능별 잔여 검증|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|저장소|
|27상태와 23단계 대응표|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|저장소|
|프로젝트 진입점|`/home/rokey/SO101-Robot-Learning/README.md`|[README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md)|저장소|
|연구 요약|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|저장소|

## 실행 이력과 실패 보존

[기준 9k 환경](https://www.kaggle.com/code/geekdele/so101-phase09-cube-path/versions/8)에서 만든 사본으로 실행했다. 셀 해시와 최종 소스 차이는 [버전 명세](../results/phase09-fsm-v1/versions.json)에 남겼다. 실패한 실행과 대체한 중간본은 신규 성공률 계산에 사용하지 않았다.

|버전|상태|용도 또는 실패 사유|
|---|---|---|
|[Control v1](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/1)|ERROR|파지 채점 status 누락|
|[Control v2](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/2)|COMPLETE|회귀 중간본. 원본 9i 복원 전|
|[Control v3](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/3)|COMPLETE|최종 회귀|
|[Control v4](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/4)|ERROR|환경 구성 전 MuJoCo import|
|[Control v5](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/5)|COMPLETE|복귀 개발·계산 비용|
|[Control v6](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/6)|COMPLETE|정상 독립 Test|
|[Control v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm-control/versions/7)|COMPLETE|추가 위치 진단|
|[본 실험 v1](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/1)|COMPLETE|9l 순차 기준|
|[본 실험 v2](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/2)|COMPLETE|오류 개발|
|[본 실험 v3](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/3)|COMPLETE|오류 독립 평가|
|[본 실험 v4](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/4)|ERROR|초기화 중 XML 읽기 실패|
|[본 실험 v5](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/5)|COMPLETE|직렬 점유·복수·증분 대조|
|[본 실험 v6](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/6)|ERROR|저장된 물리 시간과 이론 간격 불일치|
|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7)|COMPLETE|실제 적분 간격 기준 시연과 영상|

## 비공개 원본과 시연

모두 [본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-fsm/versions/7)의 Output에 있다. 원본 RGB·깊이와 정답은 저장소에 넣지 않았다. 복수 큐브의 물리 반복은 승인하지 않아 반복 영상이 없다.

|사례|Kaggle 절대 경로|
|---|---|
|정상 복귀 · 상태 포함 시연|`/kaggle/working/normal.npz`|
|정상 복귀 · 기존 스키마|`/kaggle/working/normal_base.npz`|
|정상 복귀 · 사후 채점|`/kaggle/working/normal_labels.csv`|
|정상 복귀 · 명령 없는 전이 포함|`/kaggle/working/normal_events.csv`|
|하중 신호 재확인 · 상태 포함 시연|`/kaggle/working/retry.npz`|
|하중 신호 재확인 · 기존 스키마|`/kaggle/working/retry_base.npz`|
|하중 신호 재확인 · 사후 채점|`/kaggle/working/retry_labels.csv`|
|하중 신호 재확인 · 명령 없는 전이 포함|`/kaggle/working/retry_events.csv`|
|인양 보류 · 상태 포함 시연|`/kaggle/working/withheld.npz`|
|인양 보류 · 기존 스키마|`/kaggle/working/withheld_base.npz`|
|인양 보류 · 사후 채점|`/kaggle/working/withheld_labels.csv`|
|인양 보류 · 명령 없는 전이 포함|`/kaggle/working/withheld_events.csv`|
|공중 정지 · 상태 포함 시연|`/kaggle/working/halt.npz`|
|공중 정지 · 기존 스키마|`/kaggle/working/halt_base.npz`|
|공중 정지 · 사후 채점|`/kaggle/working/halt_labels.csv`|
|공중 정지 · 명령 없는 전이 포함|`/kaggle/working/halt_events.csv`|
|정상 전 과정|`/kaggle/working/normal.mp4`|
|재관측과 복구|`/kaggle/working/retry.mp4`|
|정상과 접촉 소실 정지 비교|`/kaggle/working/comparison.mp4`|
