# Phase 9h · 실행 버전과 파일별 경로

[상세 보고서](phase09_servo.md) · [채택 근거](../DECISIONS.md) · [이전 연구](phase09_stability.md)

## 비공개 Kaggle CPU

세 버전은 `geekdele/so101-phase09-reobserve`에 저장했다. `geekdele/so101-phase09-scene-check`, `geekdele/so101-phase09-region-test`, `geekdele/so101-phase09-stable-reach`를 입력으로 연결했다. 각 저장본은 해당 버전의 코드와 출력에서 확인한다. 파일 단위 경로는 아래 표에 있다.

| 저장 버전 | Kaggle 진입 파일 | Kaggle 출력 |
|---|---|---|
| [v1](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/1) | `/kaggle/temp/so101_full/phase09_reobserve.py` | `/kaggle/working/reobserve.csv`<br>`/kaggle/working/reobserve_static.csv`<br>`/kaggle/working/pen_front.csv`<br>`/kaggle/working/reobserve.json` |
| [v2](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/2) | `/kaggle/temp/so101_full/phase09_track.py` | `/kaggle/working/track.csv`<br>`/kaggle/working/track.json`<br>`/kaggle/working/servo_banks.joblib` |
| [v3](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/3) | `/kaggle/temp/so101_full/phase09_servo.py` | `/kaggle/working/servo_val.csv`<br>`/kaggle/working/servo_val_events.csv`<br>`/kaggle/working/servo_val_steps.csv`<br>`/kaggle/working/servo_lock.json`<br>`/kaggle/working/servo.csv`<br>`/kaggle/working/servo_events.csv`<br>`/kaggle/working/servo_steps.csv`<br>`/kaggle/working/servo_example.csv`<br>`/kaggle/working/servo.json`<br>`/kaggle/working/servo_compare.mp4` |

v3의 진입 파일은 저장소의 `research/phase09_pbvs.py`와 같은 소스다. 저장소의 `research/phase09_servo.py`는 기존 BC 제어 연구용으로 유지한다. 서버에만 보관하는 파일은 v2의 `servo_banks.joblib`, v3의 `servo_example.csv`, `servo_val_steps.csv`, `servo_steps.csv`, `servo_compare.mp4`다. `servo_path.csv`는 예시 로그에서 필요한 위치와 시간만 추렸다. `servo_summary.csv`와 `servo_pairs.csv`는 저장된 지표에서 생성한다.

## 지침과 연구 문서

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 공개 지표 허용 범위 | `/home/rokey/SO101-Robot-Learning/.gitignore` | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) |
| 열린 집게의 재관측 범위 | `/home/rokey/SO101-Robot-Learning/AGENTS.md` | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| 대안과 판정 근거 | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| 인식과 제어 주기의 분리 | `/home/rokey/SO101-Robot-Learning/DESIGN.md` | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| 시드·결과·실패 기록 | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| 12단계 통과 범위 | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| 시각 보정과 실패 복구 | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) |
| 연구 안내 | `/home/rokey/SO101-Robot-Learning/README.md` | [README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) |
| 핵심 결과 | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |

## 상세 보고서

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 상세 연구 보고서 | `/home/rokey/SO101-Robot-Learning/reports/phase09_servo.md` | [phase09_servo.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_servo.md) |
| 산출물 색인 | `/home/rokey/SO101-Robot-Learning/reports/phase09_servo_files.md` | [phase09_servo_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_servo_files.md) |

## 그래프

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 기존 정지·정밀 기준 비교 | `/home/rokey/SO101-Robot-Learning/figures/phase09/pbvs_outcomes.png` | [pbvs_outcomes.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pbvs_outcomes.png) |
| 외란 시 실제 궤적과 오차 수렴 | `/home/rokey/SO101-Robot-Learning/figures/phase09/pbvs_shift.png` | [pbvs_shift.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pbvs_shift.png) |
| 상단 배경·정면 보완 검증 | `/home/rokey/SO101-Robot-Learning/figures/phase09/pbvs_visibility.png` | [pbvs_visibility.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pbvs_visibility.png) |

## 정량적 결과

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 이전 펜 보류와 정면 가시성 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/pen_front.csv` | [pen_front.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/pen_front.csv) |
| 자세별 검출과 팔 가림 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/reobserve.csv` | [reobserve.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/reobserve.csv) |
| 정적 회귀 입력 및 파일 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/reobserve.json` | [reobserve.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/reobserve.json) |
| 기존 9g 판정과 오차 대조 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/reobserve_static.csv` | [reobserve_static.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/reobserve_static.csv) |
| 독립 Test 시도별 결과 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/servo.csv` | [servo.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/servo.csv) |
| 소스와 결과 해시·실험 규모 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/servo.json` | [servo.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/servo.json) |
| 촬영과 보정별 지연·추적 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/servo_events.csv` | [servo_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/servo_events.csv) |
| 검증 후 고정한 설정 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/servo_lock.json` | [servo_lock.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/servo_lock.json) |
| 공통 배치의 3차원 오차 변화 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/servo_pairs.csv` | [servo_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/servo_pairs.csv) |
| 첫 외란 배치 TCP·추정값·목표·시간 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/servo_path.csv` | [servo_path.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/servo_path.csv) |
| 제어 방식·환경·주기별 집계 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/servo_summary.csv` | [servo_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/servo_summary.csv) |
| 주파수 검증별 제어 지표 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/servo_val.csv` | [servo_val.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/servo_val.csv) |
| 검증 관측의 지연과 처리 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/servo_val_events.csv` | [servo_val_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/servo_val_events.csv) |
| 정지·외란·중복 검증 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/track.csv` | [track.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/track.csv) |
| 보정 구간과 분류 입력 확인 | `/home/rokey/SO101-Robot-Learning/results/phase09-servo-v1/track.json` | [track.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-servo-v1/track.json) |

## 실험과 분석 코드

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 관절 상태·트랙·경로 안전 검사 | `/home/rokey/SO101-Robot-Learning/research/phase09_feedback.py` | [phase09_feedback.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_feedback.py) |
| 제어 비교와 비동기 인식 | `/home/rokey/SO101-Robot-Learning/research/phase09_pbvs.py` | [phase09_pbvs.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pbvs.py) |
| 저장 지표 분석과 그래프 재생성 | `/home/rokey/SO101-Robot-Learning/research/phase09_pbvs_report.py` | [phase09_pbvs_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pbvs_report.py) |
| 촬영 자세로 빈 깊이 영상 생성 | `/home/rokey/SO101-Robot-Learning/research/phase09_reobserve.py` | [phase09_reobserve.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reobserve.py) |
| 상단과 정면 추적·검증 구간 결정 | `/home/rokey/SO101-Robot-Learning/research/phase09_track.py` | [phase09_track.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_track.py) |

## 검사 코드

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 관측 순서·중복·보정·위험·지표 검증 | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_feedback.py` | [test_phase09_feedback.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_feedback.py) |
