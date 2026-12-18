# Phase 9l 후속 연구 산출물 색인

[상세 연구](phase09_place_stability.md) · [실행본 해시](../results/phase09-place-stability-v1/versions.json) · GitHub 링크는 main 기준이다. 비공개 Kaggle의 출력은 각 버전 Output에서 확인한다. 실행 폴더는 /kaggle/temp/so101_full, 파일은 /kaggle/working/ 바로 아래에 있다.

|Kaggle CPU|실행 인자|출력 파일 또는 중단 사유|
|---|---|---|
|[본 실험 v1](https://www.kaggle.com/code/geekdele/so101-phase09-cube-withdraw/versions/1)|regression|baseline_trace.csv, regression.csv, scene.csv|
|[본 실험 v2](https://www.kaggle.com/code/geekdele/so101-phase09-cube-withdraw/versions/2)|exits|exit_trace.csv, methods.csv, prefix.csv|
|[본 실험 v3](https://www.kaggle.com/code/geekdele/so101-phase09-cube-withdraw/versions/3)|sensors diagnose|poses.csv, sensors.csv, shear.csv, slip.csv, views.csv|
|[본 실험 v4](https://www.kaggle.com/code/geekdele/so101-phase09-cube-withdraw/versions/4)|validate|거리 채점 배열 오류|
|[본 실험 v5](https://www.kaggle.com/code/geekdele/so101-phase09-cube-withdraw/versions/5)|validate|옛 세션 함수 인자 오류|
|[본 실험 v6](https://www.kaggle.com/code/geekdele/so101-phase09-cube-withdraw/versions/6)|validate|guard_trace.csv, validation.csv|
|[본 실험 v7](https://www.kaggle.com/code/geekdele/so101-phase09-cube-withdraw/versions/7)|test|paired_trace.csv, test.csv|
|[감사 v1](https://www.kaggle.com/code/geekdele/so101-phase09-withdraw-audit/versions/1)|audit|challenge.csv, demo_labels.csv, media.json, replay.csv, replay_trace.csv, retention.csv, comparison.mp4, continuous.mp4, demonstration.npz|

comparison.mp4는 왼쪽 기존 A와 오른쪽 개선 D의 동일 시드 비교다. continuous.mp4는 최초 관측부터 최종 판정까지다. 두 영상과 demonstration.npz, demo_labels.csv, 전체 시계열은 Kaggle에 보존한다.

## 문서와 보존 규칙

|용도|로컬 절대 경로|GitHub|
|---|---|---|
|대형 로그 제외|/home/rokey/SO101-Robot-Learning/.gitignore|[.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|
|9l 후속 범위와 9n 후 Viewer 검증|/home/rokey/SO101-Robot-Learning/AGENTS.md|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|물체별 판정|/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|채택 근거|/home/rokey/SO101-Robot-Learning/DECISIONS.md|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|설계|/home/rokey/SO101-Robot-Learning/DESIGN.md|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|실행 이력|/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|23단계별 잔여 과제|/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|단계와 정지 조건|/home/rokey/SO101-Robot-Learning/PIPELINE.md|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|연구 요약|/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|
|상세 보고서|/home/rokey/SO101-Robot-Learning/reports/phase09_place_stability.md|[phase09_place_stability.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_place_stability.md)|
|파일별 경로|/home/rokey/SO101-Robot-Learning/reports/phase09_place_stability_files.md|[phase09_place_stability_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_place_stability_files.md)|

## 그래프

|용도|로컬 절대 경로|GitHub|
|---|---|---|
|시점 변경과 목표 IK·촉각 경보|/home/rokey/SO101-Robot-Learning/figures/phase09/place_stability/diagnostics.png|[diagnostics.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place_stability/diagnostics.png)|
|개방 전후 지지와 하중 안정성|/home/rokey/SO101-Robot-Learning/figures/phase09/place_stability/load.png|[load.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place_stability/load.png)|
|독립 시험 단계별 성과와 최초 실패|/home/rokey/SO101-Robot-Learning/figures/phase09/place_stability/outcome.png|[outcome.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place_stability/outcome.png)|
|센서별 혼동 행렬 및 조건별 성공 판정|/home/rokey/SO101-Robot-Learning/figures/phase09/place_stability/sensing.png|[sensing.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place_stability/sensing.png)|
|3D TCP와 두 턱·피치·힘·간격|/home/rokey/SO101-Robot-Learning/figures/phase09/place_stability/withdraw.png|[withdraw.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place_stability/withdraw.png)|

## 측정값과 버전

|용도|로컬 절대 경로|GitHub|
|---|---|---|
|독립 128개 안착 대조|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/challenge.csv|[challenge.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/challenge.csv)|
|단계 진입 조건부 비율|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/conditional.csv|[conditional.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/conditional.csv)|
|개발 대조 혼동 행렬|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/confusion.csv|[confusion.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/confusion.csv)|
|재접촉 시점 수평 변위 분해|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/contacts.csv|[contacts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/contacts.csv)|
|한 배치의 두 후퇴 방식 30Hz 및 경보 발췌|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/example.csv|[example.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/example.csv)|
|실측 위험 대 허가 예측|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/gates.csv|[gates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/gates.csv)|
|독립 대조 혼동 행렬|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/heldout_confusion.csv|[heldout_confusion.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/heldout_confusion.csv)|
|기존 30건 전후 매칭|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/history.csv|[history.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/history.csv)|
|하강~안착의 하중·개구 발췌|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/loads.csv|[loads.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/loads.csv)|
|영상 복호 및 시연 해시|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/media.json|[media.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/media.json)|
|동일 상태의 여섯 후퇴 방법|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/methods.csv|[methods.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/methods.csv)|
|동일 배치 30쌍의 차이|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/paired.csv|[paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/paired.csv)|
|IK 초기값과 목표 비교|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/poses.csv|[poses.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/poses.csv)|
|독립 후퇴 전 단계 기록|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/prefix.csv|[prefix.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/prefix.csv)|
|전체 비율·95% 구간|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/rates.csv|[rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/rates.csv)|
|기존 30건 회귀|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/regression.csv|[regression.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/regression.csv)|
|영상 재실행 대조|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/replay.csv|[replay.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/replay.csv)|
|기존 성공 19건 재확인|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/retention.csv|[retention.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/retention.csv)|
|초기 4건 검사|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/scene.csv|[scene.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/scene.csv)|
|센서 개발 대조|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/sensors.csv|[sensors.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/sensors.csv)|
|힘 비율 진단 표본|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/shear.csv|[shear.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/shear.csv)|
|인양별 경보 시점|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/slip.csv|[slip.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/slip.csv)|
|연속 측정량 요약|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/statistics.csv|[statistics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/statistics.csv)|
|신규 30개 배치 각 두 조건|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/test.csv|[test.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/test.csv)|
|검증 8건과 과거 실패 11건|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/validation.csv|[validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/validation.csv)|
|작업 및 관측 도달 기준 혼동 행렬|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/verdicts.csv|[verdicts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/verdicts.csv)|
|버전별 검증·출력 SHA-256|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/versions.json|[versions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/versions.json)|
|재관측과 오허가|/home/rokey/SO101-Robot-Learning/results/phase09-place-stability-v1/views.csv|[views.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-stability-v1/views.csv)|

## 실행과 검산

|용도|로컬 절대 경로|GitHub|
|---|---|---|
|보류 때만 호출하는 추가 관측|/home/rokey/SO101-Robot-Learning/research/phase09_carry_bin.py|[phase09_carry_bin.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry_bin.py)|
|기존 계획기의 선택 인자|/home/rokey/SO101-Robot-Learning/research/phase09_place.py|[phase09_place.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place.py)|
|저장 결과로 그래프·통계 재현|/home/rokey/SO101-Robot-Learning/research/phase09_place_stability_report.py|[phase09_place_stability_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_stability_report.py)|
|원래 실행기와 후퇴 분기|/home/rokey/SO101-Robot-Learning/research/phase09_place_task.py|[phase09_place_task.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_task.py)|
|실험 실행·시드·분할|/home/rokey/SO101-Robot-Learning/research/phase09_withdraw.py|[phase09_withdraw.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw.py)|
|실제 접촉과 회전 채점|/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_audit.py|[phase09_withdraw_audit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_audit.py)|
|IK·재관측·촉각 대조|/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_diagnose.py|[phase09_withdraw_diagnose.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_diagnose.py)|
|안착 센서 대조와 판정|/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_fusion.py|[phase09_withdraw_fusion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_fusion.py)|
|비교 영상·시연 정합성|/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_media.py|[phase09_withdraw_media.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_media.py)|
|개방 직후 후퇴 후보 분기|/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_motion.py|[phase09_withdraw_motion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_motion.py)|
|추가 관측·다중 초기값·후퇴 허가|/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_policy.py|[phase09_withdraw_policy.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_policy.py)|
|적분 시점 간격·경로 검사|/home/rokey/SO101-Robot-Learning/research/phase09_withdraw_sweep.py|[phase09_withdraw_sweep.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_withdraw_sweep.py)|
|경계·회귀·시드·시연 검산|/home/rokey/SO101-Robot-Learning/tests/test_phase09_withdraw.py|[test_phase09_withdraw.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_withdraw.py)|
