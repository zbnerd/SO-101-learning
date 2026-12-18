# Phase 9l · 원본과 분석 파일 색인

[연구 보고서](phase09_place.md) · [비공개 실행 버전 검증](../results/phase09-place-v1/versions.json). 로컬 루트는 /home/rokey/SO101-Robot-Learning이다. Kaggle 내부 경로는 실행본마다 /kaggle/working/ 아래에 있다. 표의 링크를 열어 Output에서 해당 파일을 선택한다. 영상·모델·시연 원본은 GitHub로 내보내지 않는다.

|비공개 Kaggle 버전|실행 인수|출력 파일과 용도|
|---|---|---|
|[v1](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/1)|pilot|pilot.csv 상공 도착과 깊이 가림|
|[v2](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/2)|probe|probe.csv 첫 실패, 2601000.csv·2601003.csv 시계열|
|[v3](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/3)|probe|probe.csv 정지 개선, 2601000.csv·2601003.csv 시계열|
|[v4](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/4)|validate|validate.csv·validate.json 방법별 20건, validate_trace.csv 대표 궤적|
|[v5](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/5)|test|test.csv·test.json 독립 30건, test_trace.csv 첫 두 회차|
|[v6](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/6)|controls|regression.csv, angles.csv, fixtures.csv, patch.csv, switches.csv|
|[v7](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/7)|media|media.json, replay.csv, replay_trace.csv, stop_contacts.csv 및 아래 영상·시연|
|[v8](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/8)|surface|surface.csv 공중 오인 보완, 주 시험은 v5에 보존|

### 비공개 v7의 영상과 시연

- [원형·사각 통의 첫 관측부터 정지까지](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/7) `/kaggle/working/continuous.mp4`
- [개방 A·B·C 같은 배치 비교](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/7) `/kaggle/working/release.mp4`
- [지지 미확인 중단](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/7) `/kaggle/working/no_support.mp4`
- [후퇴 재접촉 중단](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/7) `/kaggle/working/recontact.mp4`
- [729프레임 동기 시연](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/7) `/kaggle/working/demonstration.npz`
- [별도 자세와 통과 정답](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place/versions/7) `/kaggle/working/demo_labels.csv`

## 파일별 경로

링크는 main 기준이다. 각 실행 당시의 소스는 위 Kaggle 저장 버전을 기준으로 확인한다.

|용도|로컬 절대 경로|GitHub|
|---|---|---|
|대형 로그 제외|`/home/rokey/SO101-Robot-Learning/.gitignore`|[.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|
|9l 범위|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|프로젝트 안내|`/home/rokey/SO101-Robot-Learning/README.md`|[README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md)|
|물체별 판정|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|23단계 현황|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|단계와 정지 조건|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|설계|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|채택 근거|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|실행 이력|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|연구 요약|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|
|상세 보고서|`/home/rokey/SO101-Robot-Learning/reports/phase09_place.md`|[phase09_place.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_place.md)|
|파일별 경로|`/home/rokey/SO101-Robot-Learning/reports/phase09_place_files.md`|[phase09_place_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_place_files.md)|
|실행 진입과 운반 허가|`/home/rokey/SO101-Robot-Learning/research/phase09_place.py`|[phase09_place.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place.py)|
|채점·기록·센서|`/home/rokey/SO101-Robot-Learning/research/phase09_place_audit.py`|[phase09_place_audit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_audit.py)|
|대조군·회귀|`/home/rokey/SO101-Robot-Learning/research/phase09_place_controls.py`|[phase09_place_controls.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_controls.py)|
|하강·개방·후퇴·간섭 검사|`/home/rokey/SO101-Robot-Learning/research/phase09_place_motion.py`|[phase09_place_motion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_motion.py)|
|오프라인 통계·그래프|`/home/rokey/SO101-Robot-Learning/research/phase09_place_report.py`|[phase09_place_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_report.py)|
|통과 큐브의 깊이 판정|`/home/rokey/SO101-Robot-Learning/research/phase09_place_scan.py`|[phase09_place_scan.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_scan.py)|
|독립 상면 보완|`/home/rokey/SO101-Robot-Learning/research/phase09_place_surface.py`|[phase09_place_surface.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_surface.py)|
|연속 실행기|`/home/rokey/SO101-Robot-Learning/research/phase09_place_task.py`|[phase09_place_task.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_task.py)|
|영상·시연 저장 및 검산|`/home/rokey/SO101-Robot-Learning/research/phase09_place_view.py`|[phase09_place_view.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_view.py)|
|단위·회귀·출력 검증|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_place.py`|[test_phase09_place.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_place.py)|
|알고리즘 및 배치 오차|`/home/rokey/SO101-Robot-Learning/figures/phase09/place/comparison.png`|[comparison.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place/comparison.png)|
|패드·바닥 힘과 개구각|`/home/rokey/SO101-Robot-Learning/figures/phase09/place/contact.png`|[contact.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place/contact.png)|
|바닥·점유·배치 영역|`/home/rokey/SO101-Robot-Learning/figures/phase09/place/floor.png`|[floor.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place/floor.png)|
|패드 이동·밀림·회전|`/home/rokey/SO101-Robot-Learning/figures/phase09/place/jaws.png`|[jaws.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place/jaws.png)|
|TCP·큐브 궤적·하강|`/home/rokey/SO101-Robot-Learning/figures/phase09/place/journey.png`|[journey.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place/journey.png)|
|단계별 성공과 원인|`/home/rokey/SO101-Robot-Learning/figures/phase09/place/outcomes.png`|[outcomes.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place/outcomes.png)|
|후퇴 접촉과 공중 오판|`/home/rokey/SO101-Robot-Learning/figures/phase09/place/risks.png`|[risks.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/place/risks.png)|
|v6 초기 회전 관측|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/angles.csv`|[angles.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/angles.csv)|
|카메라 오판·F1|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/decisions.csv`|[decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/decisions.csv)|
|v4 원형 대표 시계열 발췌|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/example.csv`|[example.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/example.csv)|
|v6 독립 정지 영상|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/fixtures.csv`|[fixtures.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/fixtures.csv)|
|v7 영상·시연 검산|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/media.json`|[media.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/media.json)|
|v4 패드 이동량|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/pads.csv`|[pads.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/pads.csv)|
|v6 바닥 최고점 지도|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/patch.csv`|[patch.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/patch.csv)|
|v1 관측 가림|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/pilot.csv`|[pilot.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/pilot.csv)|
|v2 초기 실패|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/probe_v2.csv`|[probe_v2.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/probe_v2.csv)|
|v3 하중 확인|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/probe_v3.csv`|[probe_v3.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/probe_v3.csv)|
|단계별 분모와 95% 구간|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/rates.csv`|[rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/rates.csv)|
|v6 9k 재현|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/regression.csv`|[regression.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/regression.csv)|
|v7 재현 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/replay.csv`|[replay.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/replay.csv)|
|연속 지표와 지연 분포|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/statistics.csv`|[statistics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/statistics.csv)|
|v7 재접촉 상대 및 힘|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/stop_contacts.csv`|[stop_contacts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/stop_contacts.csv)|
|v8 상면 검사|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/surface.csv`|[surface.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/surface.csv)|
|v6 안전 신호 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/switches.csv`|[switches.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/switches.csv)|
|v5 전체 시도|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/test.csv`|[test.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/test.csv)|
|v5 고정 설정·시드|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/test.json`|[test.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/test.json)|
|v4 방법별 성적|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/validate.csv`|[validate.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/validate.csv)|
|v4 설정·시드|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/validate.json`|[validate.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/validate.json)|
|노트북 제출본·출력 해시|`/home/rokey/SO101-Robot-Learning/results/phase09-place-v1/versions.json`|[versions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-place-v1/versions.json)|
