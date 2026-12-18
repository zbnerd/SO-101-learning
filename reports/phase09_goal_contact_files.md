# 9p 후속 · 파지 상대 높이, 관절 이력 및 큐브 크기 대조 산출물

[연구 보고서](phase09_goal_contact.md) · [기존 독립 시험](phase09_goal.md) · [결정 기록](../DECISIONS.md)

## 비공개 Kaggle CPU 실행본

각 저장 버전의 실행 코드와 출력에 연결한다. 소스 경로는 `/kaggle/temp/so101_full/`이다. 원본 영상·모델은 복사하거나 새로 배포하지 않았다.

- [geekdele/so101-phase09-goal-height v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-height/versions/1) · COMPLETE
  - [`/kaggle/working/height_trials.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-height/versions/1?select=height_trials.csv)
  - [`/kaggle/working/height_events.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-height/versions/1?select=height_events.csv)
- [geekdele/so101-phase09-goal-size v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-size/versions/1) · COMPLETE
  - [`/kaggle/working/size_trials.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-size/versions/1?select=size_trials.csv)
  - [`/kaggle/working/size_rgb.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-size/versions/1?select=size_rgb.csv)
- [geekdele/so101-phase09-goal-split v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-split/versions/1) · COMPLETE
  - [`/kaggle/working/swap_trials.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-split/versions/1?select=swap_trials.csv)
  - [`/kaggle/working/swap_events.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-split/versions/1?select=swap_events.csv)
- [geekdele/so101-phase09-goal-inputs v2](https://www.kaggle.com/code/geekdele/so101-phase09-goal-inputs/versions/2) · COMPLETE
  - [`/kaggle/working/inputs.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-inputs/versions/2?select=inputs.csv)
- [geekdele/so101-phase09-goal-history v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-history/versions/1) · COMPLETE
  - [`/kaggle/working/history_control.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-history/versions/1?select=history_control.csv)
- [geekdele/so101-phase09-goal-inputs v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-inputs/versions/1) · ERROR
  - 명령 일치 검사 중단. 이 버전의 수치는 집계에서 제외했다.

## 로컬 절대 경로 및 기존 저장소의 파일

기준 커밋은 [137f3ce](https://github.com/zbnerd/SO-101-learning/commit/137f3ce69b23aa52a6d08bddf7546b4f046017a1)다. 표의 각 파일명은 main에 연결한다.

| 용도 | 로컬 경로와 GitHub 링크 |
|---|---|
| 지표만 보존 | [`/home/rokey/SO101-Robot-Learning/.gitignore`](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) |
| 비교 규칙 | [`/home/rokey/SO101-Robot-Learning/AGENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| 적용 범위 | [`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) |
| 채택 판단 | [`/home/rokey/SO101-Robot-Learning/DECISIONS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| 대조 설계 | [`/home/rokey/SO101-Robot-Learning/DESIGN.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| 실행 이력 | [`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| 미해결 기능 | [`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| 보고서 안내 | [`/home/rokey/SO101-Robot-Learning/README.md`](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) |
| 연구 요약 | [`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |
| 상대 높이와 바닥 간격 | [`/home/rokey/SO101-Robot-Learning/figures/phase09/goal/height.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/goal/height.png) |
| 폐쇄 입력과 높이 차이 | [`/home/rokey/SO101-Robot-Learning/figures/phase09/goal/history.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/goal/history.png) |
| 크기별 진입과 접촉 | [`/home/rokey/SO101-Robot-Learning/figures/phase09/goal/size.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/goal/size.png) |
| 상세 보고서 | [`/home/rokey/SO101-Robot-Learning/reports/phase09_goal_contact.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_goal_contact.md) |
| 이 색인 | [`/home/rokey/SO101-Robot-Learning/reports/phase09_goal_contact_files.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_goal_contact_files.md) |
| CSV 집계 및 그래프 재생성 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_contact_report.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_contact_report.py) |
| 상대 자세와 바닥 간격 채점 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_height.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_height.py) |
| 관절 이력 고정 시험 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_history.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_history.py) |
| 폐쇄 입력별 명령 분해 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_inputs.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_inputs.py) |
| 폐쇄축 크기 대조 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_size.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_size.py) |
| 하강·폐쇄 제어권 교환 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_split.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_split.py) |
| 두 제어기의 상대 자세 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/height_events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/height_events.csv) |
| 두 제어기의 지지 하중 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/height_trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/height_trials.csv) |
| 폐쇄 이력 직접 개입 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/history_control.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/history_control.csv) |
| 명령 기여량 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/inputs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/inputs.csv) |
| 시드별 차이 및 상호작용 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/paired.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/paired.csv) |
| 실행 설정 및 SHA-256 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/runs.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/runs.json) |
| 영상만 변경한 추론 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/size_rgb.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/size_rgb.csv) |
| 크기별 물리 시험 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/size_trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/size_trials.csv) |
| 표본 수와 조건별 성적 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/summary.json) |
| 구간 교환 자세 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/swap_events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/swap_events.csv) |
| 구간 교환 결과 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-contact-v1/swap_trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-contact-v1/swap_trials.csv) |
| 기하·명령·원본 대조 테스트 | [`/home/rokey/SO101-Robot-Learning/tests/test_phase09_goal_contact.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_goal_contact.py) |
