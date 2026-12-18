# Phase 9n · 합성 정책 평가와 9o 도입 파일

[상세 보고서](phase09_scale.md) · [판단 근거](../DECISIONS.md) · [실험 버전](../results/phase09-scale-v1/runs.json)

GitHub 링크는 main을 가리킨다. 연구 당시 상태는 이 색인을 처음 추가한 커밋에서 확인한다. 센서 원본과 가중치는 비공개 Kaggle에만 둔다.

## 저장소

| 용도 | 파일과 GitHub | 로컬 절대 경로 |
|---|---|---|
| 촬영 원본 제외 및 지표 허용 | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) | `/home/rokey/SO101-Robot-Learning/.gitignore` |
| 9n 뒤 9o 실행 순서 및 중단 조건 | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) | `/home/rokey/SO101-Robot-Learning/AGENTS.md` |
| 정적 큐브의 제어기별 수행 범위 | [CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) | `/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md` |
| 채택 및 보류 판단 | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` |
| 동일 배치 비교와 시연 수 효과 설계 | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) | `/home/rokey/SO101-Robot-Learning/DESIGN.md` |
| 실험별 조건과 성적 | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` |
| 검증 수준과 미해결 항목 | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` |
| 입력과 제어 권한 | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` |
| 진입점 | [README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) | `/home/rokey/SO101-Robot-Learning/README.md` |
| 연구 요약 | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` |
| 9n 좁은 범위와 9c 다섯 좌표 배치 | [layouts.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/randomized/layouts.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/randomized/layouts.png` |
| 첫 배치의 목표 거리와 집게 각도 | [example.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/scale/example.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/scale/example.png` |
| 명령 오차와 학습 비용 | [offline.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/scale/offline.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/scale/offline.png` |
| 첫 배치 표시 좌표와 단계, 종료점 | [replay.json.gz](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/scale/replay.json.gz) | `/home/rokey/SO101-Robot-Learning/figures/phase09/scale/replay.json.gz` |
| Kaggle GPU 학습 곡선 | [scale_curves.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/scale/scale_curves.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/scale/scale_curves.png` |
| 후퇴 명령과 저크 상한 | [shadow.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/scale/shadow.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/scale/shadow.png` |
| 폐루프 도달 거리와 수행 단계 | [task.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/scale/task.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/scale/task.png` |
| 9o 일곱 검증 단계와 시드 관리 | [phase09_randomized.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_randomized.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_randomized.md` |
| 합성 시연 학습과 실제 폐루프 결과 | [phase09_scale.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_scale.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_scale.md` |
| 이번 작업 전체 파일과 버전 색인 | [phase09_scale_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_scale_files.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_scale_files.md` |
| 9c 장면 좌표 복원과 도면 작성 | [phase09_randomized.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_randomized.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_randomized.py` |
| 접촉 경보 적분 직전·직후 및 반올림 대조 | [phase09_scale_alarm.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_alarm.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_scale_alarm.py` |
| Kaggle 첫 배치 표시 좌표 수집 | [phase09_scale_display.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_display.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_scale_display.py` |
| 저장 결과의 집계·그래프와 표시 파일 생성 | [phase09_scale_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_report.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_scale_report.py` |
| 저장본 검증과 명령 유지·보간, 감시 구간 | [phase09_scale_roll.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_roll.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_scale_roll.py` |
| 개발 후퇴 구간 명령 변화율 | [phase09_scale_shadow.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_shadow.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_scale_shadow.py` |
| 독립 배치와 실행 조건, FSM 대조 | [phase09_scale_test.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_test.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_scale_test.py` |
| Ubuntu 로컬 대화형 MuJoCo 재생기 | [phase09_scale_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_viewer.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_scale_viewer.py` |
| 기존 다섯 배치의 기준점 대비 수평 변위 | [historical.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-randomized-plan/historical.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-randomized-plan/historical.csv` |
| ACT 100개, 구간별 진단 표본 | [act_100_frames.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/act_100_frames.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/act_100_frames.csv` |
| ACT 100개, 배치·명령 방식·감시별 채점 | [act_100_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/act_100_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/act_100_trials.csv` |
| ACT 50개, 구간별 진단 표본 | [act_50_frames.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/act_50_frames.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/act_50_frames.csv` |
| ACT 50개, 배치·명령 방식·감시별 채점 | [act_50_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/act_50_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/act_50_trials.csv` |
| 작업대·자기 접촉 발생 시점 대조 | [alarm.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/alarm.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/alarm.json` |
| BC 100개, 구간별 진단 표본 | [bc_100_frames.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/bc_100_frames.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/bc_100_frames.csv` |
| BC 100개, 배치·명령 방식·감시별 채점 | [bc_100_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/bc_100_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/bc_100_trials.csv` |
| BC 50개, 구간별 진단 표본 | [bc_50_frames.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/bc_50_frames.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/bc_50_frames.csv` |
| BC 50개, 배치·명령 방식·감시별 채점 | [bc_50_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/bc_50_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/bc_50_trials.csv` |
| 검증 시연 입력 및 동시 감시 대조 | [check_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/check_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/check_trials.csv` |
| DIFFUSION 100개, 구간별 진단 표본 | [diffusion_100_frames.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/diffusion_100_frames.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/diffusion_100_frames.csv` |
| DIFFUSION 100개, 배치·명령 방식·감시별 채점 | [diffusion_100_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/diffusion_100_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/diffusion_100_trials.csv` |
| DIFFUSION 50개, 구간별 진단 표본 | [diffusion_50_frames.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/diffusion_50_frames.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/diffusion_50_frames.csv` |
| DIFFUSION 50개, 배치·명령 방식·감시별 채점 | [diffusion_50_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/diffusion_50_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/diffusion_50_trials.csv` |
| 표시용 정책 재실행 정합성 검사 | [display_check.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/display_check.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/display_check.csv` |
| 축별 오차와 시간·메모리 | [offline.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/offline.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/offline.csv` |
| 시연 수·명령 방식·감시의 배치별 차이 집계 | [paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/paired.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/paired.csv` |
| 비공개 소스·출력 해시와 버전 | [runs.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/runs.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/runs.json` |
| FSM 30개 배치 결과 | [scale_classic.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/scale_classic.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/scale_classic.csv` |
| 개발 4개 배치의 후퇴 예측 | [scale_shadow.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/scale_shadow.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/scale_shadow.csv` |
| 후퇴 진단 중앙값과 한도 통과 수 | [shadow_medians.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/shadow_medians.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/shadow_medians.csv` |
| 중단 사유와 접촉 종류 | [stops.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/stops.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/stops.csv` |
| 통별·전체 성공과 Wilson 구간, 지연 | [summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/summary.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/summary.csv` |
| GPU 학습 조건, 곡선과 지문 | [training.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/training.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/training.json` |
| Ubuntu Viewer 표시 전환 자동 확인 | [viewer.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-scale-v1/viewer.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-scale-v1/viewer.json` |
| 동일 배치·채점·재생·분할·장면 회귀 검사 | [test_phase09_scale.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_scale.py) | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_scale.py` |

## 비공개 Kaggle 버전

T4 ×2 학습 v2는 사용자 저장본이다. 나머지는 CPU 실행이다. 인터넷을 끈 비공개 실행본에서 코드 셀을 양끝 공백 정리 후 대조했다. 같은 파일을 두 번 쓴 경우 마지막 쓰기를 유효 소스로 보았다. CPU 기본 위치는 `/kaggle/working/`이고 노트북에 포함한 Python은 `/kaggle/temp/so101_full/`에 쓴다. 출력이 있는 버전은 파일별 절대 경로를 아래에 적는다.

| 저장 버전 | 상태 | 출력 위치 |
|---|---|---|
| [scale-gpu v2](https://www.kaggle.com/code/geekdele/so101-phase09-scale-gpu/versions/2) | COMPLETE · GPU | `/kaggle/working/act_100.pt`<br>`/kaggle/working/act_50.pt`<br>`/kaggle/working/bc_100.pt`<br>`/kaggle/working/bc_50.pt`<br>`/kaggle/working/diffusion_100.pt`<br>`/kaggle/working/diffusion_50.pt`<br>`/kaggle/working/scale_curves.png`<br>`/kaggle/working/scale_gpu.json` |
| [scale-classic v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-classic/versions/1) | COMPLETE · CPU | `/kaggle/working/scale_classic.csv` |
| [scale-roll-check v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-roll-check/versions/1) | COMPLETE · CPU | `/kaggle/working/check_trials.csv` |
| [scale-roll-bc-100 v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-roll-bc-100/versions/1) | COMPLETE · CPU | `/kaggle/working/bc_100_frames.csv`<br>`/kaggle/working/bc_100_trials.csv` |
| [scale-roll-bc-50 v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-roll-bc-50/versions/1) | COMPLETE · CPU | `/kaggle/working/bc_50_frames.csv`<br>`/kaggle/working/bc_50_trials.csv` |
| [scale-roll-act-100 v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-roll-act-100/versions/1) | COMPLETE · CPU | `/kaggle/working/act_100_frames.csv`<br>`/kaggle/working/act_100_trials.csv` |
| [scale-roll-act-50 v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-roll-act-50/versions/1) | COMPLETE · CPU | `/kaggle/working/act_50_frames.csv`<br>`/kaggle/working/act_50_trials.csv` |
| [scale-roll-diffusion-100 v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-roll-diffusion-100/versions/1) | COMPLETE · CPU | `/kaggle/working/diffusion_100_frames.csv`<br>`/kaggle/working/diffusion_100_trials.csv` |
| [scale-roll-diffusion-50 v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-roll-diffusion-50/versions/1) | COMPLETE · CPU | `/kaggle/working/diffusion_50_frames.csv`<br>`/kaggle/working/diffusion_50_trials.csv` |
| [scale-display v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-display/versions/1) | COMPLETE · CPU | `/kaggle/working/display_check.csv`<br>`/kaggle/working/path_act_100.json`<br>`/kaggle/working/path_bc_100.json`<br>`/kaggle/working/path_classic.json`<br>`/kaggle/working/path_diffusion_100.json` |
| [scale-shadow v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-shadow/versions/1) | COMPLETE · CPU | `/kaggle/working/scale_shadow.csv` |
| [scale-alarm v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-alarm/versions/1) | COMPLETE · CPU | `/kaggle/working/alarm.json` |

## 재사용한 선행 자료

[시연 수집·고정 분할·노트북 준비 이력](phase09_compare_files.md)에 이전 Kaggle 실행 버전과 원본의 위치가 있다. GPU의 가중치와 Train·Validation 시연은 Kaggle에 두었다. Viewer에서 여는 후보별 로컬 내보내기는 `/home/rokey/SO101-Robot-Learning/results/phase09_playback/9n_2951000_{policy}_{timestamp}.csv`로 생성되며 Git에서 제외한다.

- [research/phase09_scale.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale.py) · `/home/rokey/SO101-Robot-Learning/research/phase09_scale.py`
- [research/phase09_scale_gpu.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_gpu.py) · `/home/rokey/SO101-Robot-Learning/research/phase09_scale_gpu.py`
- [research/phase09_compare.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_compare.py) · `/home/rokey/SO101-Robot-Learning/research/phase09_compare.py`
- [results/phase09-compare-v1/splits.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/splits.json) · `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/splits.json`
- [results/phase09-pick-v3/pick.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pick-v3/pick.json) · `/home/rokey/SO101-Robot-Learning/results/phase09-pick-v3/pick.json`
- [reports/phase09_simulation.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_simulation.md) · `/home/rokey/SO101-Robot-Learning/reports/phase09_simulation.md`
