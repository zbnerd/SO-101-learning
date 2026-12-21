# 9v·9w·9x·9y 산출물과 재현

[실행 및 평가](phase09_pitch.md) · [인식과 공간 진단](phase09_pitch_perception.md) · [9x 통합](phase09_pitch_fusion.md) · [9y 인식](phase09_pitch_redesign.md) · [결정](../DECISIONS.md)

## 비공개 Kaggle CPU 저장본

버전별 루트는 `/kaggle/working/`이다. 파일명은 각 run.json의 remote에 있다. 원본은 Kaggle에서만 열고 독립 평가 자료를 학습에 쓰지 않는다.

|버전|용도|원격 파일 수|목록|
|---|---|---:|---|
|[y-dev v1](https://www.kaggle.com/code/geekdele/so101-pitch-y-dev/versions/1)|메서드 이름 충돌로 실행 오류, 평가 제외|미집계|[보존 명세](../results/phase09-redesign-v1/development.json)|
|[x-audit v1](https://www.kaggle.com/code/geekdele/so101-pitch-x-audit/versions/1)|9x 센서·물리 원장 대조|3|[목록](../results/phase09-fusion-v1/x-audit/run.json)|
|[x-dev v1](https://www.kaggle.com/code/geekdele/so101-pitch-x-dev/versions/1)|9x 개발 및 회귀|327|[목록](../results/phase09-fusion-v1/x-dev/run.json)|
|[x-final-a v1](https://www.kaggle.com/code/geekdele/so101-pitch-x-final-a/versions/1)|9x 독립 40개 × 동결 후보|734|[목록](../results/phase09-fusion-v1/x-final-a/run.json)|
|[x-final-b v1](https://www.kaggle.com/code/geekdele/so101-pitch-x-final-b/versions/1)|9x 독립 40개 × 동결 후보|735|[목록](../results/phase09-fusion-v1/x-final-b/run.json)|
|[x-final-c v1](https://www.kaggle.com/code/geekdele/so101-pitch-x-final-c/versions/1)|9x 독립 40개 × 동결 후보|735|[목록](../results/phase09-fusion-v1/x-final-c/run.json)|
|[x-multi v1](https://www.kaggle.com/code/geekdele/so101-pitch-x-multi/versions/1)|다중 물체 계획 비교|1214|[목록](../results/phase09-fusion-v1/x-multi/run.json)|
|[x-shapes v1](https://www.kaggle.com/code/geekdele/so101-pitch-x-shapes/versions/1)|실행 없는 형상·출발 진단|1595|[목록](../results/phase09-fusion-v1/x-shapes/run.json)|
|[development v1](https://www.kaggle.com/code/geekdele/so101-pitch-development/versions/1)|개발 및 회귀|210|[목록](../results/phase09-pitch-v1/development/run.json)|
|[review v1](https://www.kaggle.com/code/geekdele/so101-pitch-review/versions/1)|동결 결과 사후 점검|5|[목록](../results/phase09-pitch-v1/review/run.json)|
|[sensing v1](https://www.kaggle.com/code/geekdele/so101-pitch-sensing/versions/1)|저장 관측 진단|228|[목록](../results/phase09-pitch-v1/sensing/run.json)|
|[test-a v1](https://www.kaggle.com/code/geekdele/so101-pitch-test-a/versions/1)|독립 40개 × 8조건|653|[목록](../results/phase09-pitch-v1/test-a/run.json)|
|[test-b v1](https://www.kaggle.com/code/geekdele/so101-pitch-test-b/versions/1)|독립 40개 × 8조건|654|[목록](../results/phase09-pitch-v1/test-b/run.json)|
|[test-c v1](https://www.kaggle.com/code/geekdele/so101-pitch-test-c/versions/1)|독립 40개 × 8조건|654|[목록](../results/phase09-pitch-v1/test-c/run.json)|
|[y-audit v1](https://www.kaggle.com/code/geekdele/so101-pitch-y-audit/versions/1)|9y 센서·물리 원장 대조|3|[목록](../results/phase09-redesign-v1/y-audit/run.json)|
|[y-check v1](https://www.kaggle.com/code/geekdele/so101-pitch-y-check/versions/1)|9y 센서 복원·추적 대조|3|[목록](../results/phase09-redesign-v1/y-check/run.json)|
|[y-dev v2](https://www.kaggle.com/code/geekdele/so101-pitch-y-dev/versions/2)|9y 개발·회귀|198|[목록](../results/phase09-redesign-v1/y-dev/run.json)|
|[y-final-a v1](https://www.kaggle.com/code/geekdele/so101-pitch-y-final-a/versions/1)|9y 독립 40개 × 동결 후보|575|[목록](../results/phase09-redesign-v1/y-final-a/run.json)|
|[y-final-b v1](https://www.kaggle.com/code/geekdele/so101-pitch-y-final-b/versions/1)|9y 독립 40개 × 동결 후보|576|[목록](../results/phase09-redesign-v1/y-final-b/run.json)|
|[y-final-c v1](https://www.kaggle.com/code/geekdele/so101-pitch-y-final-c/versions/1)|9y 독립 40개 × 동결 후보|576|[목록](../results/phase09-redesign-v1/y-final-c/run.json)|
|[y-probe v1](https://www.kaggle.com/code/geekdele/so101-pitch-y-probe/versions/1)|9y 정지 진단·안전 대조|898|[목록](../results/phase09-redesign-v1/y-probe/run.json)|

## 재현 방법

저장 버전의 코드와 입력 목록을 우선한다. 같은 실험을 다시 제출하지 않는다. 아래 명령은 시뮬레이션을 수행하지 않는다. `$BASE`는 기존 비공개 goal-viewer 노트북 템플릿, `$TMP`는 별도 작업 폴더다. 동결 원본과 가중치는 덮어쓰지 않는다.

```bash
cd /home/rokey/SO101-Robot-Learning
kaggle kernels pull geekdele/so101-phase09-goal-viewer -m -p "$BASE"
.venv/bin/python research/phase09_pitch_cpu.py "$BASE" "$TMP/test-a" test-a
.venv/bin/python research/phase09_pitch_aux.py "$BASE" "$TMP/sensing" sensing
.venv/bin/python research/phase09_pitch_stats.py
.venv/bin/python research/phase09_pitch_plots.py
.venv/bin/python research/phase09_pitch_viewer.py --check
.venv/bin/python research/phase09_pitch_xcpu.py "$BASE" "$TMP/x-shapes" x-shapes
.venv/bin/python research/phase09_pitch_xstats.py
.venv/bin/python research/phase09_pitch_viewer.py --fusion --check
.venv/bin/python research/phase09_pitch_evidence.py
.venv/bin/python research/phase09_pitch_ycpu.py "$BASE" "$TMP/y-probe" y-probe
.venv/bin/python research/phase09_pitch_ycpu.py "$BASE" "$TMP/y-check" y-check
.venv/bin/python research/phase09_pitch_yplots.py
.venv/bin/python research/phase09_pitch_ycpu.py "$BASE" "$TMP/y-dev" y-dev
.venv/bin/python research/phase09_pitch_yclearcpu.py "$TMP/y-dev"
.venv/bin/python research/phase09_pitch_ybounds.py
for job in y-final-a y-final-b y-final-c y-audit; do
    .venv/bin/python research/phase09_pitch_ycpu.py "$BASE" "$TMP/$job" "$job"
done
.venv/bin/python research/phase09_pitch_ystats.py
.venv/bin/python research/phase09_pitch_ytrace.py
.venv/bin/python research/phase09_pitch_yviewer.py --check
```

원격 검증에는 [회수 코드](../research/phase09_pitch_collect.py)가 원본 생성 폴더, 저장 버전에서 회수한 같은 이름+src 폴더, 파일 목록 files.txt와 지표를 넣은 같은 이름+out 폴더를 요구한다. zip은 30 Hz 궤적과 상태만 담는다. 비공개 원장의 센서와 마스크는 별도로 마운트한 `--blocks` 아래에서만 읽는다.

## 연구 관리

|용도|파일 경로 및 GitHub 링크|
|---|---|
|연구 관리|[`/home/rokey/SO101-Robot-Learning/.gitignore`](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|
|연구 관리|[`/home/rokey/SO101-Robot-Learning/AGENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|연구 관리|[`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|연구 관리|[`/home/rokey/SO101-Robot-Learning/DECISIONS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|연구 관리|[`/home/rokey/SO101-Robot-Learning/DESIGN.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|연구 관리|[`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|연구 관리|[`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|연구 관리|[`/home/rokey/SO101-Robot-Learning/PIPELINE.md`](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|연구 관리|[`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|

## 그래프와 재생 기록

|용도|파일 경로 및 GitHub 링크|
|---|---|
|제어기 쌍별 비교|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/comparison.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/comparison.png)|
|완료율과 조건부 결과|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/completion.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/completion.png)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/failures.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/failures.png)|
|소요 시간과 전환|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/tradeoffs.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/tradeoffs.png)|
|작업공간|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/workspace.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/workspace.png)|
|완료율과 조건부 결과|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/x-dev/completion.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/x-dev/completion.png)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/x-dev/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/x-dev/replay.zip)|
|소요 시간과 전환|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/x-dev/tradeoffs.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/x-dev/tradeoffs.png)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/x-final-a/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/x-final-a/replay.zip)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/x-final-b/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/x-final-b/replay.zip)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/x-final-c/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/x-final-c/replay.zip)|
|형상 오차|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/x-multi/geometry.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/x-multi/geometry.png)|
|형상 오차|[`/home/rokey/SO101-Robot-Learning/figures/phase09/fusion/x-shapes/geometry.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fusion/x-shapes/geometry.png)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/angles.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/angles.png)|
|완료율과 조건부 결과|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/completion.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/completion.png)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/development/angles.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/development/angles.png)|
|완료율과 조건부 결과|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/development/completion.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/development/completion.png)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/development/failures.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/development/failures.png)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/development/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/development/replay.zip)|
|소요 시간과 전환|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/development/tradeoffs.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/development/tradeoffs.png)|
|동일 배치 관절 시계열|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/development/trajectory.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/development/trajectory.png)|
|작업공간|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/development/workspace.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/development/workspace.png)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/failures.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/failures.png)|
|출발과 작업 지표|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/perception.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/perception.png)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/test-a/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/test-a/replay.zip)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/test-b/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/test-b/replay.zip)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/test-c/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/test-c/replay.zip)|
|소요 시간과 전환|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/tradeoffs.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/tradeoffs.png)|
|동일 배치 관절 시계열|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/trajectory.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/trajectory.png)|
|작업공간|[`/home/rokey/SO101-Robot-Learning/figures/phase09/pitch/workspace.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pitch/workspace.png)|
|완료율과 조건부 결과|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/completion.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/completion.png)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/failures.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/failures.png)|
|그래프와 재생 기록|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/history/target_scene.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/history/target_scene.png)|
|출발과 작업 지표|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/perception.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/perception.png)|
|경로 재관측의 효과|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/replanning.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/replanning.png)|
|소요 시간과 전환|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/tradeoffs.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/tradeoffs.png)|
|작업공간|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/workspace.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/workspace.png)|
|완료율과 조건부 결과|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-dev/completion.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-dev/completion.png)|
|회전 전 여유|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-dev/initial_margin.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-dev/initial_margin.png)|
|출발과 작업 지표|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-dev/perception.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-dev/perception.png)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-dev/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-dev/replay.zip)|
|소요 시간과 전환|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-dev/tradeoffs.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-dev/tradeoffs.png)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-final-a/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-final-a/replay.zip)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-final-b/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-final-b/replay.zip)|
|30 Hz 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-final-c/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-final-c/replay.zip)|
|방향별 간격|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-probe/clearance.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-probe/clearance.png)|
|그래프와 재생 기록|[`/home/rokey/SO101-Robot-Learning/figures/phase09/redesign/y-probe/sensors.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/redesign/y-probe/sensors.png)|

## 보고서

|용도|파일 경로 및 GitHub 링크|
|---|---|
|보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_pitch.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_pitch.md)|
|보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_pitch_fusion.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_pitch_fusion.md)|
|보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_pitch_index.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_pitch_index.md)|
|보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_pitch_perception.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_pitch_perception.md)|
|9y 독립 결과 및 진단|[`/home/rokey/SO101-Robot-Learning/reports/phase09_pitch_redesign.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_pitch_redesign.md)|
|보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_yblind.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_yblind.md)|
|보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_ydetect.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_ydetect.md)|
|보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_ygates.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_ygates.md)|
|인식 및 재관측 뷰어 조작법|[`/home/rokey/SO101-Robot-Learning/reports/phase09_yviewer.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_yviewer.md)|

## 연구 코드

|용도|파일 경로 및 GitHub 링크|
|---|---|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_ledger.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_ledger.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_aux.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_aux.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_collect.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_collect.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_cpu.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_cpu.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_evidence.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_evidence.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_freeze.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_freeze.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_index.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_index.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_math.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_math.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_negative.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_negative.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_plots.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_plots.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_review.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_review.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_roll.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_roll.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_search.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_search.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_sensing.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_sensing.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_space.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_space.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_stats.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_stats.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_viewer.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_viewer.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_xbounds.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_xbounds.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_xcontrol.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_xcontrol.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_xcpu.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_xcpu.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_xroll.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_xroll.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_xshape.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_xshape.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_xstats.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_xstats.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_xstudy.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_xstudy.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_yap.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_yap.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_yblind.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_yblind.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_ybounds.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_ybounds.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_ycapture.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_ycapture.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_ycheck.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_ycheck.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_yclear.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_yclear.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_yclearcpu.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_yclearcpu.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_ycontrol.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_ycontrol.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_ycpu.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_ycpu.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_ydetect.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_ydetect.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_ygates.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_ygates.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_yplots.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_yplots.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_yroll.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_yroll.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_ystats.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_ystats.py)|
|탐색 재시도와 장면 거부 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_ytrace.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_ytrace.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_yviewer.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_yviewer.py)|
|연구 코드|[`/home/rokey/SO101-Robot-Learning/research/phase09_pitch_yworld.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pitch_yworld.py)|

## 지표

|용도|파일 경로 및 GitHub 링크|
|---|---|
|개발 사전 등록|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/development.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/development.json)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/failures.csv)|
|배치와 제어기 동결|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/freeze.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/freeze.json)|
|인식 및 피치 교호작용|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/interaction.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/interaction.csv)|
|동일 배치의 완료와 실패|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/matrix.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/matrix.csv)|
|동일 배치 변화와 신뢰구간|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/paired_effects.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/paired_effects.csv)|
|대응 전환과 검정|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/pairs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/pairs.csv)|
|후보 선택 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/precheck.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/precheck.csv)|
|계획 전용 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/shadow.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/shadow.json)|
|전체 분모와 통계|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/statistics.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/statistics.json)|
|단계별 통과|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/summary.csv)|
|보정 외곽 여유|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/support_check.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/support_check.csv)|
|계획 시간 및 확인 단계|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/timing.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/timing.csv)|
|원장 대조 집계|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/verification.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/verification.json)|
|물리 저장본 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-audit/audit.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-audit/audit.csv)|
|물체 관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-audit/detections.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-audit/detections.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-audit/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-audit/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-audit/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-audit/runtime.json)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/angles.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/events.csv)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/failures.csv)|
|인식 및 피치 교호작용|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/interaction.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/interaction.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/looks.csv)|
|동일 배치의 완료와 실패|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/matrix.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/matrix.csv)|
|대응 전환과 검정|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/pairs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/pairs.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/receipts.csv)|
|과거 회귀|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/regression.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/regression.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/runtime.json)|
|형상과 정밀 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/stages.csv)|
|전체 분모와 통계|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/statistics.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/statistics.json)|
|단계별 통과|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/summary.csv)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-dev/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-dev/views.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/events.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/looks.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/receipts.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/runtime.json)|
|형상과 정밀 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/stages.csv)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-a/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-a/views.csv)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/angles.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/events.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/looks.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/receipts.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/runtime.json)|
|형상과 정밀 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/stages.csv)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-b/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-b/views.csv)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/angles.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/events.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/looks.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/receipts.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/runtime.json)|
|형상과 정밀 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/stages.csv)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-final-c/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-final-c/views.csv)|
|관측 조건별 집계|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-multi/associations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-multi/associations.csv)|
|형상 포함과 오판|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-multi/boundary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-multi/boundary.csv)|
|방향별 간격|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-multi/clearance.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-multi/clearance.csv)|
|형상 오차|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-multi/geometry.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-multi/geometry.csv)|
|형상 비교 요약|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-multi/geometry_summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-multi/geometry_summary.json)|
|다중 물체 탐색|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-multi/planning.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-multi/planning.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-multi/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-multi/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-multi/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-multi/runtime.json)|
|계획 발견|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-multi/witness.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-multi/witness.csv)|
|관측 조건별 집계|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/associations.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/associations.csv)|
|형상 포함과 오판|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/boundary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/boundary.csv)|
|방향별 간격|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/clearance.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/clearance.csv)|
|형상 오차|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/geometry.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/geometry.csv)|
|형상 비교 요약|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/geometry_summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/geometry_summary.json)|
|다중 물체 탐색|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/planning.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/planning.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/runtime.json)|
|계획 전용 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/shadow.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/shadow.csv)|
|계획 발견|[`/home/rokey/SO101-Robot-Learning/results/phase09-fusion-v1/x-shapes/witness.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fusion-v1/x-shapes/witness.csv)|
|개발 사전 등록|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development.json)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/angles.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/events.csv)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/failures.csv)|
|인식 및 피치 교호작용|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/interaction.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/interaction.csv)|
|동일 배치의 완료와 실패|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/matrix.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/matrix.csv)|
|대응 전환과 검정|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/pairs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/pairs.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/receipts.csv)|
|과거 회귀|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/regression.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/regression.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/runtime.json)|
|각도 제안별 IK|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/solver.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/solver.csv)|
|전체 분모와 통계|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/statistics.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/statistics.json)|
|단계별 통과|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/summary.csv)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/trials.csv)|
|출발 대조군|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/veto.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/veto.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/development/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/development/views.csv)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/failures.csv)|
|배치와 제어기 동결|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/freeze.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/freeze.json)|
|인식 및 피치 교호작용|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/interaction.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/interaction.csv)|
|동일 배치의 완료와 실패|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/matrix.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/matrix.csv)|
|거부 조건 중복|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/overlap.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/overlap.csv)|
|동일 배치 변화와 신뢰구간|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/paired_effects.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/paired_effects.csv)|
|대응 전환과 검정|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/pairs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/pairs.csv)|
|물리 저장본 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/review/audit.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/review/audit.csv)|
|물체 관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/review/detections.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/review/detections.csv)|
|정답 IK|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/review/endpoints.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/review/endpoints.csv)|
|우회 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/review/reroute.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/review/reroute.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/review/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/review/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/review/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/review/runtime.json)|
|계획 전환|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/contrasts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/contrasts.csv)|
|검출 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/detection.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/detection.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/envelopes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/envelopes.csv)|
|추정 차이|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/errors.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/errors.csv)|
|후보 간섭|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/gaps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/gaps.csv)|
|저장본 SHA-256|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/integrity.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/integrity.csv)|
|모듈 대조군|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/negative.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/negative.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/overview.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/overview.json)|
|센서와 정답 계획|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/plans.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/plans.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/radii.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/radii.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/runtime.json)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/temporal.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/temporal.csv)|
|단기 연관|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/tracks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/tracks.csv)|
|인식 처리 방식|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/sensing/variants.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/sensing/variants.csv)|
|각도 제안별 IK|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/solver.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/solver.csv)|
|전체 분모와 통계|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/statistics.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/statistics.json)|
|단계별 통과|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/summary.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-a/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-a/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-a/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-a/events.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-a/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-a/looks.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-a/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-a/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-a/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-a/receipts.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-a/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-a/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-a/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-a/runtime.json)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-a/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-a/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-a/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-a/views.csv)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/angles.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/events.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/looks.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/receipts.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/runtime.json)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-b/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-b/views.csv)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/angles.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/events.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/looks.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/receipts.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/runtime.json)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/test-c/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/test-c/views.csv)|
|계획 시간 및 확인 단계|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/timing.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/timing.csv)|
|원장 대조 집계|[`/home/rokey/SO101-Robot-Learning/results/phase09-pitch-v1/verification.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pitch-v1/verification.json)|
|객체 단위 대조 사전 명세|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/challenge.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/challenge.json)|
|동일 시드의 확인 및 완료 변화|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/changes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/changes.csv)|
|거부 자세 고정 목록|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/clearance_cases.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/clearance_cases.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/development-v2.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/development-v2.json)|
|개발 사전 등록|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/development.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/development.json)|
|대응 비교|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/effects.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/effects.csv)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/failures.csv)|
|배치와 제어기 동결|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/freeze.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/freeze.json)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/cases.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/cases.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/frames.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/frames.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/interactions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/interactions.csv)|
|거부 조건 중복|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/overlap.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/overlap.csv)|
|과거 회귀|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/regression.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/regression.csv)|
|계획 전용 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/shadow.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/shadow.csv)|
|원자료 목록|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/sources.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/sources.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/stops.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/stops.csv)|
|단계별 통과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/summary.json)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/history/timings.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/history/timings.csv)|
|비적용 · 9y에는 기존 2×2 조합이 없어 빈 표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/interaction.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/interaction.csv)|
|동일 배치의 완료와 실패|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/matrix.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/matrix.csv)|
|동일 배치 변화와 신뢰구간|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/paired_effects.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/paired_effects.csv)|
|대응 전환과 검정|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/pairs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/pairs.csv)|
|출발과 작업 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/perception.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/perception.csv)|
|출발과 작업 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/perception.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/perception.json)|
|9y 진단 배치와 안전 조건|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/probe.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/probe.json)|
|재관측과 계획 회복|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/review.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/review.csv)|
|재계획 전후 후보별 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/route_candidates.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/route_candidates.csv)|
|경로 재확인과 재계획 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/route_response.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/route_response.csv)|
|경로 재확인과 재계획 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/route_response.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/route_response.json)|
|장면 거부 시행별 가림과 미분류 픽셀 관측 수|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/scene_evidence.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/scene_evidence.csv)|
|전체 분모와 통계|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/statistics.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/statistics.json)|
|단계별 통과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/summary.csv)|
|원장 대조 집계|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/verification.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/verification.json)|
|물리 저장본 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-audit/audit.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-audit/audit.csv)|
|물체 관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-audit/detections.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-audit/detections.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-audit/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-audit/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-audit/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-audit/runtime.json)|
|객체 단위 교란 반응|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-check/challenges.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-check/challenges.csv)|
|원본 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-check/restored.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-check/restored.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-check/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-check/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-check/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-check/runtime.json)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/choices.csv)|
|접촉과 간격 구간 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/clearance_posthoc.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/clearance_posthoc.csv)|
|재관측 거부 검증 요약|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/clearance_summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/clearance_summary.json)|
|대응 비교|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/effects.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/effects.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/events.csv)|
|실패 단계|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/failures.csv)|
|비적용 · 9y에는 기존 2×2 조합이 없어 빈 표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/interaction.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/interaction.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/looks.csv)|
|동일 배치의 완료와 실패|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/matrix.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/matrix.csv)|
|대응 전환과 검정|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/pairs.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/pairs.csv)|
|출발과 작업 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/perception.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/perception.csv)|
|출발과 작업 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/perception.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/perception.json)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/receipts.csv)|
|과거 회귀|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/regression.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/regression.csv)|
|추가 관측 요청|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/requests.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/requests.csv)|
|재관측과 계획 회복|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/review.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/review.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/runtime.json)|
|형상과 정밀 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/stages.csv)|
|전체 분모와 통계|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/statistics.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/statistics.json)|
|단계별 통과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/summary.csv)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-dev/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-dev/views.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/events.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/looks.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/receipts.csv)|
|추가 관측 요청|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/requests.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/requests.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/runtime.json)|
|형상과 정밀 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/stages.csv)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-a/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-a/views.csv)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/angles.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/events.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/looks.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/receipts.csv)|
|추가 관측 요청|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/requests.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/requests.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/runtime.json)|
|형상과 정밀 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/stages.csv)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-b/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-b/views.csv)|
|후보 피치|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/angles.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/angles.csv)|
|T5 후보|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/choices.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/choices.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/events.csv)|
|베이스 회전|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/looks.csv)|
|예측 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/poses.csv)|
|원장 영수증|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/receipts.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/receipts.csv)|
|추가 관측 요청|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/requests.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/requests.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/runtime.json)|
|형상과 정밀 검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/stages.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/stages.csv)|
|폐루프 실행 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/trials.csv)|
|목적지 재관측|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-final-c/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-final-c/views.csv)|
|관측 자세와 간격|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/blind.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/blind.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/blind_summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/blind_summary.json)|
|센서 검출|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/detect.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/detect.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/detect_historical.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/detect_historical.csv)|
|물체 검출과 추적 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/detector_summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/detector_summary.json)|
|첫 회전 판정|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/first.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/first.csv)|
|정답 개입 비교|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/oracle.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/oracle.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/oracle_historical.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/oracle_historical.csv)|
|원격 목록 및 해시|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/run.json)|
|실행 환경|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/runtime.json)|
|안전 음성 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/safety.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/safety.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/tracking.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/tracking.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/tracking_historical.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/tracking_historical.csv)|
|지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-redesign-v1/y-probe/view_summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-redesign-v1/y-probe/view_summary.csv)|

## 자동 검사

|용도|파일 경로 및 GitHub 링크|
|---|---|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_pitch.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_pitch.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_pitch_x.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_pitch_x.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_yblind.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_yblind.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_yclear.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_yclear.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_ydetect.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_ydetect.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_ygates.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_ygates.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_ystats.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_ystats.py)|
|기록 귀속 및 동점 대조|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_ytrace.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_ytrace.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_yviewer.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_yviewer.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_yworld.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_yworld.py)|
