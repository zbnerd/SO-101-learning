# Phase 9k · 실행 버전과 파일 색인

[연구 보고서](phase09_path.md) · [기준 커밋](https://github.com/zbnerd/SO-101-learning/commit/9c5d6e4aaf1fedb17231803a182076b9b14a8264) · [소스 셀·출력 SHA-256](../results/phase09-path-v1/versions.json)

## Kaggle 비공개 CPU

[9j 실행본 v2](https://www.kaggle.com/code/geekdele/so101-phase09-cube-lift/versions/2)의 모듈 셀을 재사용했다. 비공개 인터넷 차단 CPU, GPU·TPU 없음. 원본이나 모델을 수정하지 않았다. 입력은 geekdele 계정의 so101-phase09-scene-check, so101-phase09-region-test, so101-phase09-stable-reach다. 같은 입력 버전과 이미지에서 실행해야 한다. 제출·회수한 각 버전의 셀을 대조했다. 이전 버전의 정확한 조건은 그 버전의 코드를 사용한다.

각 링크의 Output 탭에 있는 파일은 /kaggle/working/ 아래에 있다. v5의 로컬 파일은 이름 앞에 val_을 붙였다.

|실행본|명령 인자|출력 파일|
|---|---|---|
|[v1](https://www.kaggle.com/code/geekdele/so101-phase09-cube-path/versions/1)|ramp|regression.csv, ramp_validation.csv, 각각의 _steps.csv, ramp.json|
|[v2](https://www.kaggle.com/code/geekdele/so101-phase09-cube-path/versions/2)|bins|bin_validation.csv, bin_controls.csv, bin_goals.csv|
|[v3](https://www.kaggle.com/code/geekdele/so101-phase09-cube-path/versions/3)|static|static_test.csv, static_test_steps.csv, response.csv|
|[v4](https://www.kaggle.com/code/geekdele/so101-phase09-cube-path/versions/4)|pilot|pilot.csv, 개별 계획·접촉 진단은 로그에 보관|
|[v5 비교 영상](https://www.kaggle.com/code/geekdele/so101-phase09-cube-path/versions/5)|validation 3 2541000 1|/kaggle/working/path_preflight.mp4, movie.json, workspace.csv와 공통 출력|
|[v6](https://www.kaggle.com/code/geekdele/so101-phase09-cube-path/versions/6)|test|공통 출력|
|[v7](https://www.kaggle.com/code/geekdele/so101-phase09-cube-path/versions/7)|visibility|visibility.csv|
|[v8](https://www.kaggle.com/code/geekdele/so101-phase09-cube-path/versions/8)|boundary|boundary.csv|

공통 출력은 sessions.csv, views.csv, grid.csv, geometry.csv, controls.csv, paths.csv, path_trace.csv, run.json이다. 전체 _steps.csv와 path_trace.csv 및 MP4는 원격에만 보존한다. 로컬 표본은 그래프 재현용이다. 실제 실험 재현은 해당 Notebook의 사본에서 /kaggle/temp/so101_full/ 모듈 작성 셀 실행 후 같은 폴더에서 python phase09_carry.py 뒤에 표의 인자를 붙인다. 개별 버전은 덮어쓰지 않는다. 격리된 장면과 빈 작업대 카메라가 필요하다.

분석은 저장소 루트에서 python research/phase09_path_report.py 로 수행한다. 원본 지표에서 다시 추출할 때만 --source로 out1~out8을 담은 디렉터리와 --prior로 9j v2의 stress_trace.csv가 있는 디렉터리를 지정한다. 로컬 분석에는 NumPy, pandas, Matplotlib, 한글 글꼴이 필요하다. ROS 2 Jazzy 환경과 기존 테스트 의존성을 준비한 뒤 python -m unittest discover -s tests 로 회귀를 확인한다.

## 파일별 경로

링크는 main 기준이다. 각 실행 당시의 소스는 위 Kaggle 저장 버전을 기준으로 확인한다.

|용도|로컬 절대 경로|GitHub|
|---|---|---|
|대형 로그 제외|`/home/rokey/SO101-Robot-Learning/.gitignore`|[.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|
|9k 중단선|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|프로젝트 안내|`/home/rokey/SO101-Robot-Learning/README.md`|[README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md)|
|물체별 진입 판정|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|23단계 현황|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|동작 전이|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|설계|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|채택 근거|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|실행 이력|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|연구 요약|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|
|상세 보고서|`/home/rokey/SO101-Robot-Learning/reports/phase09_path.md`|[phase09_path.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_path.md)|
|파일별 경로|`/home/rokey/SO101-Robot-Learning/reports/phase09_path_files.md`|[phase09_path_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_path_files.md)|
|Kaggle 실행 진입점|`/home/rokey/SO101-Robot-Learning/research/phase09_carry.py`|[phase09_carry.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry.py)|
|목적지 깊이·공간 추정|`/home/rokey/SO101-Robot-Learning/research/phase09_carry_bin.py`|[phase09_carry_bin.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry_bin.py)|
|접촉 및 물리 대조|`/home/rokey/SO101-Robot-Learning/research/phase09_carry_check.py`|[phase09_carry_check.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry_check.py)|
|경계·IK·경로·시간 배정|`/home/rokey/SO101-Robot-Learning/research/phase09_carry_plan.py`|[phase09_carry_plan.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry_plan.py)|
|상승 프로파일과 민감도|`/home/rokey/SO101-Robot-Learning/research/phase09_carry_stability.py`|[phase09_carry_stability.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry_stability.py)|
|영상·디코딩 검산|`/home/rokey/SO101-Robot-Learning/research/phase09_carry_view.py`|[phase09_carry_view.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry_view.py)|
|가림 광선과 실루엣 대조|`/home/rokey/SO101-Robot-Learning/research/phase09_carry_visibility.py`|[phase09_carry_visibility.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry_visibility.py)|
|복제 환경과 장애물|`/home/rokey/SO101-Robot-Learning/research/phase09_carry_world.py`|[phase09_carry_world.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_carry_world.py)|
|지표 분석과 그래프 재현|`/home/rokey/SO101-Robot-Learning/research/phase09_path_report.py`|[phase09_path_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_path_report.py)|
|단위·회귀·출력 계약|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_carry.py`|[test_phase09_carry.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_carry.py)|
|파지 큐브와 장애물|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/clearance.png`|[clearance.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/clearance.png)|
|중단 사유|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/failures.png`|[failures.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/failures.png)|
|높이별 안전 여유|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/height.png`|[height.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/height.png)|
|관절 명령과 3차 미분|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/joints.png`|[joints.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/joints.png)|
|통 내부 높이 지도|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/occupancy.png`|[occupancy.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/occupancy.png)|
|방법별 사전 통과와 지연|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/performance.png`|[performance.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/performance.png)|
|초기 가속도|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/ramp.png`|[ramp.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/ramp.png)|
|3D 경로·충돌|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/routes.png`|[routes.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/routes.png)|
|마찰·경보 지연|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/slip.png`|[slip.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/slip.png)|
|가림 경계|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/visibility.png`|[visibility.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/visibility.png)|
|3D 작업 공간·관측 오차|`/home/rokey/SO101-Robot-Learning/figures/phase09/path/workspace.png`|[workspace.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/path/workspace.png)|
|초기 가림 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/bin_controls.csv`|[bin_controls.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/bin_controls.csv)|
|초기 고정 피치 IK|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/bin_goals.csv`|[bin_goals.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/bin_goals.csv)|
|최초 통 배치|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/bin_validation.csv`|[bin_validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/bin_validation.csv)|
|각도별 폐색 판정|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/boundary.csv`|[boundary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/boundary.csv)|
|8조건 관측 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/controls.csv`|[controls.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/controls.csv)|
|대표 궤적 발췌|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/curves.csv`|[curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/curves.csv)|
|검출 지표|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/detection.csv`|[detection.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/detection.csv)|
|경계 좌표|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/geometry.csv`|[geometry.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/geometry.csv)|
|내부 높이 지표|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/grid.csv`|[grid.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/grid.csv)|
|첫 400 ms 표본|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/onset.csv`|[onset.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/onset.csv)|
|계획·복제 물리 비교|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/paths.csv`|[paths.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/paths.csv)|
|통 위치 변경 진단|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/pilot.csv`|[pilot.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/pilot.csv)|
|상승 조건|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/ramp.json`|[ramp.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/ramp.json)|
|5종 상승 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/ramp_validation.csv`|[ramp_validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/ramp_validation.csv)|
|분모·성공률·Wilson 구간|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/rates.csv`|[rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/rates.csv)|
|9j 회귀|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/regression.csv`|[regression.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/regression.csv)|
|적분·감쇠·탄성 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/response.csv`|[response.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/response.csv)|
|조건·버전|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/run.json)|
|주 장면 전수|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/sessions.csv`|[sessions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/sessions.csv)|
|9j 기본·저마찰 발췌|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/slip_warning.csv`|[slip_warning.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/slip_warning.csv)|
|신규 단독 큐브|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/static_test.csv`|[static_test.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/static_test.csv)|
|연속량 요약|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/statistics.csv`|[statistics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/statistics.csv)|
|v5 검증 · 8조건 관측 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_controls.csv`|[val_controls.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_controls.csv)|
|v5 검증 · 대표 궤적 발췌|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_curves.csv`|[val_curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_curves.csv)|
|v5 검증 · 경계 좌표|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_geometry.csv`|[val_geometry.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_geometry.csv)|
|v5 검증 · 내부 높이 지표|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_grid.csv`|[val_grid.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_grid.csv)|
|v5 검증 · 영상 디코딩·해시|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_movie.json`|[val_movie.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_movie.json)|
|v5 검증 · 계획·복제 물리 비교|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_paths.csv`|[val_paths.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_paths.csv)|
|v5 검증 · 조건·버전|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_run.json`|[val_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_run.json)|
|v5 검증 · 주 장면 전수|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_sessions.csv`|[val_sessions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_sessions.csv)|
|v5 검증 · 통 재관측|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_views.csv`|[val_views.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_views.csv)|
|v5 검증 · FK 표본|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/val_workspace.csv`|[val_workspace.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/val_workspace.csv)|
|제출·결과 검증|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/versions.json`|[versions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/versions.json)|
|통 재관측|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/views.csv`|[views.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/views.csv)|
|가림 광선 시험|`/home/rokey/SO101-Robot-Learning/results/phase09-path-v1/visibility.csv`|[visibility.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-path-v1/visibility.csv)|
