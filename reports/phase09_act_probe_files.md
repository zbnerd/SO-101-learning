# 9n 입력 진단과 Phase 9p 산출물 색인

[입력과 인계 분석](phase09_act_probe.md) · [목표 조건부 정책 결과](phase09_goal.md) · [결정 기록](../DECISIONS.md)

## 비공개 Kaggle CPU 실행본

실행 소스는 `/kaggle/temp/so101_full/`, 출력은 각 링크의 Output에 있다. runs.json 두 개에 셀과 회수 지표의 SHA-256 및 입력 목록을 남겼다. 원본 시연과 가중치는 비공개로 보존한다.

### [geekdele/so101-phase09-act-probe v1](https://www.kaggle.com/code/geekdele/so101-phase09-act-probe/versions/1)

- [`/kaggle/working/probe_frames.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-act-probe/versions/1?select=probe_frames.csv)
- [`/kaggle/working/probe_pairs.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-act-probe/versions/1?select=probe_pairs.csv)
- [`/kaggle/working/probe_runtime.json`](https://www.kaggle.com/code/geekdele/so101-phase09-act-probe/versions/1?select=probe_runtime.json)
- [`/kaggle/working/probe_trials.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-act-probe/versions/1?select=probe_trials.csv)

### [geekdele/so101-phase09-grasp-handoff v1](https://www.kaggle.com/code/geekdele/so101-phase09-grasp-handoff/versions/1)

- [`/kaggle/working/handoff.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-grasp-handoff/versions/1?select=handoff.csv)
- [`/kaggle/working/handoff_shadow.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-grasp-handoff/versions/1?select=handoff_shadow.csv)
- [`/kaggle/working/handoff_steps.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-grasp-handoff/versions/1?select=handoff_steps.csv)

### [geekdele/so101-phase09-jaw-handoff v1](https://www.kaggle.com/code/geekdele/so101-phase09-jaw-handoff/versions/1)

- [`/kaggle/working/jaw.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-jaw-handoff/versions/1?select=jaw.csv)
- [`/kaggle/working/jaw_steps.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-jaw-handoff/versions/1?select=jaw_steps.csv)

### [geekdele/so101-phase09-goal-chunks v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-chunks/versions/1)

- [`/kaggle/working/chunk_trace.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-chunks/versions/1?select=chunk_trace.csv)
- [`/kaggle/working/chunk_trials.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-chunks/versions/1?select=chunk_trials.csv)

### [geekdele/so101-phase09-goal-transfer v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-transfer/versions/1)

- [`/kaggle/working/transfer.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-transfer/versions/1?select=transfer.csv)
- [`/kaggle/working/transfer_steps.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-transfer/versions/1?select=transfer_steps.csv)
- [`/kaggle/working/video.json`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-transfer/versions/1?select=video.json)
- [`/kaggle/working/transfer_compare.mp4`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-transfer/versions/1?select=transfer_compare.mp4)

### [geekdele/so101-phase09-goal-bc v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-bc/versions/1)

각 `/kaggle/working/{seed}_{lower|close}.npz`의 시드와 사용 여부는 segments.csv에서 확인한다. 모델은 `np.load`로 열어 mx·scale·my·w를 읽는다.

- [`/kaggle/working/goal_bc.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-bc/versions/1?select=goal_bc.csv)
- [`/kaggle/working/penalty.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-bc/versions/1?select=penalty.csv)
- [`/kaggle/working/prediction.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-bc/versions/1?select=prediction.csv)
- [`/kaggle/working/segments.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-bc/versions/1?select=segments.csv)
- [`/kaggle/working/history.npz`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-bc/versions/1?select=history.npz)
- [`/kaggle/working/goal.npz`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-bc/versions/1?select=goal.npz)
- [`/kaggle/working/goal_phase.npz`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-bc/versions/1?select=goal_phase.npz)

### [geekdele/so101-phase09-goal-jaw v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-jaw/versions/1)

- [`/kaggle/working/jaw_test.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-jaw/versions/1?select=jaw_test.csv)
- [`/kaggle/working/jaw_video.json`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-jaw/versions/1?select=jaw_video.json)
- [`/kaggle/working/jaw_compare.mp4`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-jaw/versions/1?select=jaw_compare.mp4)

### [geekdele/so101-phase09-goal-residual v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-residual/versions/1)

- [`/kaggle/working/goal_test.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-residual/versions/1?select=goal_test.csv)
- [`/kaggle/working/residual.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-residual/versions/1?select=residual.csv)
- [`/kaggle/working/residual_fit.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-residual/versions/1?select=residual_fit.csv)
- [`/kaggle/working/correction.npz`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-residual/versions/1?select=correction.npz)

### [geekdele/so101-phase09-goal-shape v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-shape/versions/1)

- [`/kaggle/working/shape.csv`](https://www.kaggle.com/code/geekdele/so101-phase09-goal-shape/versions/1?select=shape.csv)

## 로컬 파일과 GitHub

기준 커밋은 `6a5d294`다. 각 절대 경로를 누르면 기존 저장소 main의 해당 파일이 열린다.

| 용도 | 절대 경로와 링크 |
|---|---|
| 공개 범위 | [`/home/rokey/SO101-Robot-Learning/.gitignore`](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) |
| 운영 원칙 | [`/home/rokey/SO101-Robot-Learning/AGENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| 기능 상태 | [`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) |
| 결정 | [`/home/rokey/SO101-Robot-Learning/DECISIONS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| 설계 | [`/home/rokey/SO101-Robot-Learning/DESIGN.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| 실험 | [`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| 미검증 기능 | [`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| 전이와 권한 | [`/home/rokey/SO101-Robot-Learning/PIPELINE.md`](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) |
| 연구 진입점 | [`/home/rokey/SO101-Robot-Learning/README.md`](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) |
| 요약 | [`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |
| 목표 BC 비교 | [`/home/rokey/SO101-Robot-Learning/figures/phase09/goal/goal_bc.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/goal/goal_bc.png) |
| 단계·축별 인계 | [`/home/rokey/SO101-Robot-Learning/figures/phase09/goal/handoff.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/goal/handoff.png) |
| ACT 위치 반응 | [`/home/rokey/SO101-Robot-Learning/figures/phase09/scale/act_probe.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/scale/act_probe.png) |
| 관측 개입과 인계 | [`/home/rokey/SO101-Robot-Learning/reports/phase09_act_probe.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_act_probe.md) |
| 전체 색인 | [`/home/rokey/SO101-Robot-Learning/reports/phase09_act_probe_files.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_act_probe_files.md) |
| 목표 정책 상세 | [`/home/rokey/SO101-Robot-Learning/reports/phase09_goal.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_goal.md) |
| 관측 개입과 인계 | [`/home/rokey/SO101-Robot-Learning/research/phase09_act_probe.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_act_probe.py) |
| ACT 대조표와 그림 | [`/home/rokey/SO101-Robot-Learning/research/phase09_act_probe_report.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_act_probe_report.py) |
| 기존 FSM 인계점 | [`/home/rokey/SO101-Robot-Learning/research/phase09_fsm_task.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fsm_task.py) |
| 회귀와 시연 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_bc.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_bc.py) |
| 이탈과 행동열 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_chunks.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_chunks.py) |
| 폐쇄축 독립 시험 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_jaw.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_jaw.py) |
| 비교 그림과 요약 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_report.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_report.py) |
| 잔차와 목표 BC 시험 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_residual.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_residual.py) |
| 목적지 교차 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_shape.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_shape.py) |
| 동결 정책 운반 | [`/home/rokey/SO101-Robot-Learning/research/phase09_goal_transfer.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_goal_transfer.py) |
| 구간별 인계 | [`/home/rokey/SO101-Robot-Learning/research/phase09_grasp_handoff.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_grasp_handoff.py) |
| 동결 모델 입력 대조 | [`/home/rokey/SO101-Robot-Learning/research/phase09_scale_roll.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_roll.py) |
| 순차 명령 검사 | [`/home/rokey/SO101-Robot-Learning/research/phase09_stream_pinch.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_stream_pinch.py) |
| 물체·통 위치 대조 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/contrasts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/contrasts.csv) |
| 단계·축별 인계 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/handoff.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/handoff.csv) |
| 전문가 상태 예측 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/handoff_shadow.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/handoff_shadow.csv) |
| 6축 명령 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/handoff_steps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/handoff_steps.csv) |
| 폐쇄축 개발 결과 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/jaw.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/jaw.csv) |
| 폐쇄축 명령과 센서 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/jaw_steps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/jaw_steps.csv) |
| 큐브 제거 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/removed.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/removed.csv) |
| 실행본과 지문 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/runs.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/runs.json) |
| 환경 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/runtime.json) |
| 시계열 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/series.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/series.csv) |
| ACT 개입별 결과 | [`/home/rokey/SO101-Robot-Learning/results/phase09-act-probe-v1/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-act-probe-v1/trials.csv) |
| 행동열과 최초 이탈 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/chunk_trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/chunk_trials.csv) |
| 목표 BC 비교 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/goal_bc.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/goal_bc.csv) |
| 목표 BC 독립 결과 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/goal_test.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/goal_test.csv) |
| 폐쇄축 독립 결과 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/jaw_test.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/jaw_test.csv) |
| 폐쇄축 영상 검증 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/jaw_video.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/jaw_video.json) |
| 규제 계수 선택 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/penalty.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/penalty.csv) |
| 구간별 명령 오차 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/prediction.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/prediction.csv) |
| 명목 제어와 보정 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/residual.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/residual.csv) |
| 잔차 학습·검증 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/residual_fit.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/residual_fit.csv) |
| 실행본과 지문 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/runs.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/runs.json) |
| 시연 후보와 보류 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/segments.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/segments.csv) |
| 통 교차와 실패 재현 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/shape.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/shape.csv) |
| 분모와 지표 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/summary.json) |
| 운반 판정 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/transfer.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/transfer.csv) |
| 운반 명령과 거리 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/transfer_steps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/transfer_steps.csv) |
| 운반 영상 검증 | [`/home/rokey/SO101-Robot-Learning/results/phase09-goal-v1/video.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-goal-v1/video.json) |
| 관측과 안전 회귀 | [`/home/rokey/SO101-Robot-Learning/tests/test_phase09_act_probe.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_act_probe.py) |
| 분할·독립 시험 검증 | [`/home/rokey/SO101-Robot-Learning/tests/test_phase09_goal.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_goal.py) |
