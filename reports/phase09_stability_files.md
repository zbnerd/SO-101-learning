# Phase 9g · phase09-stability-v1 실행과 산출물

[상세 보고서](phase09_stability.md) · [판단](../DECISIONS.md)

## 비공개 Kaggle CPU v1

연결 출력은 `geekdele/so101-` 뒤 이름이다. 각 진입 파일은 `/kaggle/temp/so101_full/`에서 실행된다. 프레임별 `stable_motion.csv`와 `pitch_motion.csv`는 비공개 Kaggle에만 저장했다. `stable_summary.csv`와 그림은 저장 지표로 만든 집계다.

|저장본|진입 파일|연결 출력|출력 경로|
|---|---|---|---|
| [stability v1](https://www.kaggle.com/code/geekdele/so101-phase09-stability/versions/1) | `phase09_stability.py` | phase09-scene-check, phase09-multi-audit | `/kaggle/working/stability.csv`<br>`/kaggle/working/stability.json`<br>`/kaggle/working/onset.csv` |
| [support v1](https://www.kaggle.com/code/geekdele/so101-phase09-support/versions/1) | `phase09_support.py` | phase09-scene-check, phase09-stability | `/kaggle/working/support.csv`<br>`/kaggle/working/support.json`<br>`/kaggle/working/support_onset.csv` |
| [clearance v1](https://www.kaggle.com/code/geekdele/so101-phase09-clearance/versions/1) | `phase09_clearance.py` | phase09-scene-check, phase09-region-test, phase09-multi-reach | `/kaggle/working/clearance.csv`<br>`/kaggle/working/clearance.json` |
| [stable-reach v1](https://www.kaggle.com/code/geekdele/so101-phase09-stable-reach/versions/1) | `phase09_stable_reach.py` | phase09-scene-check, phase09-region-test, phase09-clearance, phase09-support | `/kaggle/working/path_validation.csv`<br>`/kaggle/working/stable_reach.csv`<br>`/kaggle/working/stable_reach.json`<br>`/kaggle/working/stable_motion.csv` |
| [observe-cost v1](https://www.kaggle.com/code/geekdele/so101-phase09-observe-cost/versions/1) | `phase09_observe_cost.py` | phase09-scene-check, phase09-region-test | `/kaggle/working/observe_cost.csv`<br>`/kaggle/working/observe_cost.json` |
| [pitch v1](https://www.kaggle.com/code/geekdele/so101-phase09-pitch/versions/1) | `phase09_pitch.py` | phase09-scene-check, phase09-region-test, phase09-stable-reach | `/kaggle/working/pitch.csv`<br>`/kaggle/working/pitch.json`<br>`/kaggle/working/pen_visibility.csv`<br>`/kaggle/working/pitch_motion.csv` |

## 지침과 연구 문서

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 공개 지표 허용 경로 | `/home/rokey/SO101-Robot-Learning/.gitignore` | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) |
| 물체·센서별 독립 검증 기준 | `/home/rokey/SO101-Robot-Learning/AGENTS.md` | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| 조건부 채택과 보류 근거 | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| 인식·조작 병행과 시간 설계 | `/home/rokey/SO101-Robot-Learning/DESIGN.md` | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| 후속 여섯 실험 기록 | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| 기능별 판정과 미검증 범위 | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| 관측·경로·채점 인터페이스 | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) |
| 연구 안내 | `/home/rokey/SO101-Robot-Learning/README.md` | [README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) |
| 후속 결과 요약 | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |

## 상세 보고서

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 상세 연구 보고서 | `/home/rokey/SO101-Robot-Learning/reports/phase09_stability.md` | [phase09_stability.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_stability.md) |
| 파일·버전 색인 | `/home/rokey/SO101-Robot-Learning/reports/phase09_stability_files.md` | [phase09_stability_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_stability_files.md) |

## 시각화

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 병의 수직 오차와 관측 지연 | `/home/rokey/SO101-Robot-Learning/figures/phase09/stability_pitch.png` | [stability_pitch.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/stability_pitch.png) |
| 이전 거부와 첫 통합 시험 | `/home/rokey/SO101-Robot-Learning/figures/phase09/stability_reach.png` | [stability_reach.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/stability_reach.png) |
| 접촉 조건별 최대 이동 | `/home/rokey/SO101-Robot-Learning/figures/phase09/stability_support.png` | [stability_support.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/stability_support.png) |

## 정량적 결과

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 최초 간섭 시점과 부위 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/clearance.csv` | [clearance.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/clearance.csv) |
| 이전 기록 해시와 교정 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/clearance.json` | [clearance.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/clearance.json) |
| 관측 시간과 결과 일치 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/observe_cost.csv` | [observe_cost.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/observe_cost.csv) |
| 처리 구간별 백분위 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/observe_cost.json` | [observe_cost.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/observe_cost.json) |
| 최초 접지 시계열 예 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/onset.csv` | [onset.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/onset.csv) |
| 병·컵 경로 검증 비교 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/path_validation.csv` | [path_validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/path_validation.csv) |
| 팔 표시 유무별 가시 픽셀 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/pen_visibility.csv` | [pen_visibility.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/pen_visibility.csv) |
| 기울기별 검증·독립 Test | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/pitch.csv` | [pitch.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/pitch.csv) |
| 기울기 선택과 결과 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/pitch.json` | [pitch.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/pitch.json) |
| 초기 간격·마찰 대조 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/stability.csv` | [stability.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/stability.csv) |
| 재현 오차와 실행 환경 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/stability.json` | [stability.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/stability.json) |
| 개별 동작과 이중 목표 채점 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/stable_reach.csv` | [stable_reach.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/stable_reach.csv) |
| 경로 선택과 통합 기록 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/stable_reach.json` | [stable_reach.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/stable_reach.json) |
| 출발 및 정지 집계 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/stable_summary.csv` | [stable_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/stable_summary.csv) |
| 접지 후보·기본값 비교 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/support.csv` | [support.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/support.csv) |
| 고정 조건과 확인된 종류 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/support.json` | [support.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/support.json) |
| 새 접지의 시계열 표본 | `/home/rokey/SO101-Robot-Learning/results/phase09-stability-v1/support_onset.csv` | [support_onset.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-stability-v1/support_onset.csv) |

## 실험 코드

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 수치 IK와 경로 거부 분석 | `/home/rokey/SO101-Robot-Learning/research/phase09_clearance.py` | [phase09_clearance.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_clearance.py) |
| 색 렌더 생략 짝비교 | `/home/rokey/SO101-Robot-Learning/research/phase09_observe_cost.py` | [phase09_observe_cost.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_observe_cost.py) |
| 기울기 대조와 가림 감사 | `/home/rokey/SO101-Robot-Learning/research/phase09_pitch.py` | [phase09_pitch.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch.py) |
| 초기 물체 안정성 검사 | `/home/rokey/SO101-Robot-Learning/research/phase09_stability.py` | [phase09_stability.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_stability.py) |
| 저장 지표 집계와 시각화 | `/home/rokey/SO101-Robot-Learning/research/phase09_stability_report.py` | [phase09_stability_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_stability_report.py) |
| 새 단독 통합 시험 | `/home/rokey/SO101-Robot-Learning/research/phase09_stable_reach.py` | [phase09_stable_reach.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_stable_reach.py) |
| 다중 접촉·시간상수·구름 저항 | `/home/rokey/SO101-Robot-Learning/research/phase09_support.py` | [phase09_support.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_support.py) |

## 검증 코드

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 단위 검사와 결과 대조 | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_stability.py` | [test_phase09_stability.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_stability.py) |
