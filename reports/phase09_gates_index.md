# Phase 9s·9t·9u 결과 찾기

[독립 물리 비교](phase09_gates.md) · [작업 계획](phase09_tamp.md) · [저장 비교](phase09_expert.md) · [스키마와 품질](phase09_expert_spec.md) · [참고 문헌](phase09_expert_literature.md)

## 비공개 Kaggle CPU 버전

실행 당시 코드와 버전은 각 링크에 있다. 출력 기준 경로는 `/kaggle/working/`이다. 파일 목록 열의 run.json에서 remote는 상대 경로, source는 노트북 셀 해시다. 원본·학습용 블록은 해당 비공개 버전에서만 읽는다.

|실험|용도|출력 파일 수|목록|
|---|---|---:|---|
|[axes v1](https://www.kaggle.com/code/geekdele/so101-gates-axes/versions/1)|IK 잔차·독립 축|8|[run.json](../results/phase09-gates-v1/axes/run.json)|
|[branch v1](https://www.kaggle.com/code/geekdele/so101-gates-branch/versions/1)|복수 해 초기화|164|[run.json](../results/phase09-gates-v1/branch/run.json)|
|[calibrated v1](https://www.kaggle.com/code/geekdele/so101-gates-calibrated/versions/1)|분리 IK와 압축 재검사|165|[run.json](../results/phase09-gates-v1/calibrated/run.json)|
|[chain v2](https://www.kaggle.com/code/geekdele/so101-gates-chain/versions/2)|T5 단일 큐브|537|[run.json](../results/phase09-gates-v1/chain/run.json)|
|[compress v1](https://www.kaggle.com/code/geekdele/so101-gates-compress/versions/1)|압축 및 학습용 참조|62|[run.json](../results/phase09-gates-v1/compress/run.json)|
|[controls v1](https://www.kaggle.com/code/geekdele/so101-gates-controls/versions/1)|위험 대조|3|[run.json](../results/phase09-gates-v1/controls/run.json)|
|[development v1](https://www.kaggle.com/code/geekdele/so101-gates-development/versions/1)|제어기 개발|11|[run.json](../results/phase09-gates-v1/development/run.json)|
|[entry v1](https://www.kaggle.com/code/geekdele/so101-gates-entry/versions/1)|초기 거부 경로|7|[run.json](../results/phase09-gates-v1/entry/run.json)|
|[final-a v1](https://www.kaggle.com/code/geekdele/so101-gates-final-a/versions/1)|동결 물리 비교|11|[run.json](../results/phase09-gates-v1/final-a/run.json)|
|[final-b v1](https://www.kaggle.com/code/geekdele/so101-gates-final-b/versions/1)|동결 물리 비교|11|[run.json](../results/phase09-gates-v1/final-b/run.json)|
|[final-c v1](https://www.kaggle.com/code/geekdele/so101-gates-final-c/versions/1)|동결 물리 비교|11|[run.json](../results/phase09-gates-v1/final-c/run.json)|
|[graph v1](https://www.kaggle.com/code/geekdele/so101-gates-graph/versions/1)|다중 물체 최초 계획|164|[run.json](../results/phase09-gates-v1/graph/run.json)|
|[holdout v1](https://www.kaggle.com/code/geekdele/so101-gates-holdout/versions/1)|동결 계획 검증|1104|[run.json](../results/phase09-gates-v1/holdout/run.json)|
|[ledger v1](https://www.kaggle.com/code/geekdele/so101-gates-ledger/versions/1)|기록기 무영향|342|[run.json](../results/phase09-gates-v1/ledger/run.json)|
|[oracle v1](https://www.kaggle.com/code/geekdele/so101-gates-oracle/versions/1)|출발 관문 분리|3|[run.json](../results/phase09-gates-v1/oracle/run.json)|
|[paths v1](https://www.kaggle.com/code/geekdele/so101-gates-paths/versions/1)|경로와 형상|8|[run.json](../results/phase09-gates-v1/paths/run.json)|
|[pixels v1](https://www.kaggle.com/code/geekdele/so101-gates-pixels/versions/1)|HOME 세 프레임과 재심사|145|[run.json](../results/phase09-gates-v1/pixels/run.json)|
|[reference v1](https://www.kaggle.com/code/geekdele/so101-gates-reference/versions/1)|교정 검사 대조|6|[run.json](../results/phase09-gates-v1/reference/run.json)|
|[shadow v1](https://www.kaggle.com/code/geekdele/so101-gates-shadow/versions/1)|승인 단일 조건 반사실|3|[run.json](../results/phase09-gates-v1/shadow/run.json)|
|[sweep v1](https://www.kaggle.com/code/geekdele/so101-gates-sweep/versions/1)|경로 대안|8|[run.json](../results/phase09-gates-v1/sweep/run.json)|
|[tilts v1](https://www.kaggle.com/code/geekdele/so101-gates-tilts/versions/1)|피치 조정 단독|505|[run.json](../results/phase09-gates-v1/tilts/run.json)|
|[vision v1](https://www.kaggle.com/code/geekdele/so101-gates-vision/versions/1)|동결 인식기와 상자·마스크|134|[run.json](../results/phase09-gates-v1/vision/run.json)|

[chain v1](https://www.kaggle.com/code/geekdele/so101-gates-chain/versions/1)은 Path 참조 오류로 중단했다. 물리 결과는 v2만 사용했다.

## 재현 순서

저장된 버전의 코드와 연결 입력을 먼저 확인한다. 일괄 재제출하지 않는다. 다음은 압축 검증 버전의 소스와 지표만 확인하는 예다. 재구성 시 [생성기](../research/phase09_gates_cpu.py)에 기존 비공개 goal-viewer 템플릿 폴더, 비어 있는 출력 폴더, 실험명을 전달한다. 초기 탐색 구현은 해당 저장 버전의 셀을 기준으로 한다.

```bash
cd /home/rokey/SO101-Robot-Learning
tmp=$(mktemp -d)
kaggle kernels pull geekdele/so101-gates-compress/1 -m -p "$tmp"
kaggle kernels files geekdele/so101-gates-compress/1
kaggle kernels output geekdele/so101-gates-compress/1 --file-pattern "^compression[.]csv$" -p "$tmp"
cmp "$tmp/compression.csv" results/phase09-gates-v1/compress/compression.csv
.venv/bin/python research/phase09_gates_results.py
.venv/bin/python research/phase09_tamp_results.py graph branch calibrated holdout
.venv/bin/python research/phase09_expert_results.py
.venv/bin/python research/phase09_expert_quality.py
.venv/bin/python research/phase09_expert_budget.py
.venv/bin/python research/phase09_expert_viewer.py --save
.venv/bin/python research/phase09_gates_viewer.py --check
.venv/bin/python research/phase09_gates_viewer.py --seed 3802005 --policy T5
```

## 파일별 경로와 GitHub 링크 263개

### 운영·설계·결정

|용도|절대 경로|
|---|---|
|운영·설계·결정|[`/home/rokey/SO101-Robot-Learning/.gitignore`](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|
|운영·설계·결정|[`/home/rokey/SO101-Robot-Learning/AGENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|운영·설계·결정|[`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|운영·설계·결정|[`/home/rokey/SO101-Robot-Learning/DECISIONS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|운영·설계·결정|[`/home/rokey/SO101-Robot-Learning/DESIGN.md`](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|운영·설계·결정|[`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|운영·설계·결정|[`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|운영·설계·결정|[`/home/rokey/SO101-Robot-Learning/PIPELINE.md`](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|운영·설계·결정|[`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|

### 데이터 사전

|용도|절대 경로|
|---|---|
|원장 스키마|[`/home/rokey/SO101-Robot-Learning/docs/phase09_expert_schema.json`](https://github.com/zbnerd/SO-101-learning/blob/main/docs/phase09_expert_schema.json)|

### 그림과 재생 자료

|용도|절대 경로|
|---|---|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/axes/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/axes/replay.zip)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/branch.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/branch.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/calibrated.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/calibrated.png)|
|후보 탐색과 접촉|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/candidates.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/candidates.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/chain.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/chain.png)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/chain/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/chain/replay.zip)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/development/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/development/replay.zip)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/entry.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/entry.png)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/entry/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/entry/replay.zip)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/final-a/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/final-a/replay.zip)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/final-b/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/final-b/replay.zip)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/final-c/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/final-c/replay.zip)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/graph.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/graph.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/holdout.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/holdout.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/intervals.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/intervals.png)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/ledger/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/ledger/replay.zip)|
|검출 마스크|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/masks.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/masks.zip)|
|대응 비교|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/paired.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/paired.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/paths.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/paths.png)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/paths/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/paths/replay.zip)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/pitch.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/pitch.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/pixels.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/pixels.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/poses.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/poses.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/recorded_bytes.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/recorded_bytes.png)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/reference/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/reference/replay.zip)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/scenario_plans.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/scenario_plans.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/shadow.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/shadow.png)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/storage.html`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/storage.html)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/storage.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/storage.png)|
|저장 실측|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/storage_verified.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/storage_verified.png)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/sweep/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/sweep/replay.zip)|
|축약 수치 재생|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/tilts/replay.zip`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/tilts/replay.zip)|
|그림과 재생 자료|[`/home/rokey/SO101-Robot-Learning/figures/phase09/gates/vision.png`](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/gates/vision.png)|

### 상세 보고서

|용도|절대 경로|
|---|---|
|상세 보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_expert.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_expert.md)|
|상세 보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_expert_literature.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_expert_literature.md)|
|상세 보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_expert_spec.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_expert_spec.md)|
|상세 보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_gates.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_gates.md)|
|상세 보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_gates_index.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_gates_index.md)|
|상세 보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_gates_motion.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_gates_motion.md)|
|상세 보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_gates_perception.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_gates_perception.md)|
|상세 보고서|[`/home/rokey/SO101-Robot-Learning/reports/phase09_tamp.md`](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_tamp.md)|

### 구현과 분석

|용도|절대 경로|
|---|---|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_block.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_block.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_budget.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_budget.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_check.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_check.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_convert.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_convert.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_pack.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_pack.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_quality.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_quality.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_reader.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_reader.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_results.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_results.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_split.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_split.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_storage.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_storage.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_expert_viewer.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_expert_viewer.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_analysis.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_analysis.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_axes.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_axes.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_chain.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_chain.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_collect.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_collect.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_compress.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_compress.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_control.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_control.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_controls.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_controls.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_cpu.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_cpu.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_entry.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_entry.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_graph.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_graph.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_index.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_index.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_ledger.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_ledger.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_oracle.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_oracle.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_paths.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_paths.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_probe.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_probe.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_protocol.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_protocol.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_reference.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_reference.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_results.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_results.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_roll.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_roll.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_screen.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_screen.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_shadow.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_shadow.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_sweep.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_sweep.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_tilts.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_tilts.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_viewer.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_viewer.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_gates_vision.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_gates_vision.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_tamp.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_tamp.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_tamp_execution.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_tamp_execution.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_tamp_graph.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_tamp_graph.py)|
|구현과 분석|[`/home/rokey/SO101-Robot-Learning/research/phase09_tamp_results.py`](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_tamp_results.py)|

### 실험 지표

|용도|절대 경로|
|---|---|
|거부 요인|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/attribution.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/attribution.csv)|
|거부 요인|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/attribution.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/attribution.json)|
|제어 기록|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/axes/commands.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/axes/commands.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/axes/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/axes/events.csv)|
|IK 잔차·독립 축|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/axes/fit.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/axes/fit.csv)|
|IK 잔차·독립 축|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/axes/grid.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/axes/grid.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/axes/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/axes/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/axes/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/axes/runtime.json)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/axes/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/axes/trials.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/baseline.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/baseline.json)|
|후보와 기각 사유|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/branch/edges.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/branch/edges.csv)|
|완료 원장과 파일 검증|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/branch/inventory.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/branch/inventory.json)|
|계획 질의|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/branch/queries.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/branch/queries.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/branch/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/branch/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/branch/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/branch/runtime.json)|
|에피소드 용량|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/branch/sizes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/branch/sizes.csv)|
|계획 수와 비용|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/branch/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/branch/summary.csv)|
|분리 IK와 압축 재검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/availability.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/availability.csv)|
|마운트 재확인|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/checksums.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/checksums.csv)|
|후보와 기각 사유|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/edges.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/edges.csv)|
|완료 원장과 파일 검증|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/inventory.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/inventory.json)|
|분리 IK와 압축 재검사|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/matched_plans.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/matched_plans.csv)|
|계획 질의|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/queries.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/queries.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/runtime.json)|
|에피소드 용량|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/sizes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/sizes.csv)|
|계획 수와 비용|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/calibrated/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/calibrated/summary.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain/events.csv)|
|완료 원장과 파일 검증|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain/inventory.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain/inventory.json)|
|T5 단일 큐브|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain/options.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain/options.csv)|
|T5 단일 큐브|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain/poses.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain/runtime.json)|
|에피소드 용량|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain/sizes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain/sizes.csv)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain/trials.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain_paired.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain_paired.json)|
|피치와 사전 계획 비교|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/chain_summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/chain_summary.csv)|
|성공 전환|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/changes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/changes.csv)|
|압축 및 학습용 참조|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/compress/compression.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/compress/compression.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/compress/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/compress/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/compress/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/compress/runtime.json)|
|위험 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/controls/options.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/controls/options.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/controls/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/controls/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/controls/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/controls/runtime.json)|
|위험 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/controls/veto.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/controls/veto.csv)|
|저장본 출처|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/dataset_manifest.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/dataset_manifest.json)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/development.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/development.json)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/development/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/development/events.csv)|
|제어기 개발|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/development/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/development/looks.csv)|
|제어기 개발|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/development/plans.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/development/plans.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/development/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/development/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/development/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/development/runtime.json)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/development/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/development/trials.csv)|
|제어기 개발|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/development/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/development/views.csv)|
|초기 거부 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/entry/entry.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/entry/entry.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/entry/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/entry/events.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/entry/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/entry/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/entry/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/entry/runtime.json)|
|초기 거부 경로|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/entry/steps.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/entry/steps.csv)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/entry/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/entry/trials.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/failures.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/failures.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-a/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-a/events.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-a/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-a/looks.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-a/plans.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-a/plans.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-a/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-a/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-a/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-a/runtime.json)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-a/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-a/trials.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-a/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-a/views.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-b/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-b/events.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-b/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-b/looks.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-b/plans.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-b/plans.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-b/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-b/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-b/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-b/runtime.json)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-b/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-b/trials.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-b/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-b/views.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-c/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-c/events.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-c/looks.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-c/looks.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-c/plans.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-c/plans.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-c/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-c/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-c/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-c/runtime.json)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-c/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-c/trials.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/final-c/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/final-c/views.csv)|
|동결 제어기|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/freeze.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/freeze.json)|
|후보와 기각 사유|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/graph/edges.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/graph/edges.csv)|
|완료 원장과 파일 검증|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/graph/inventory.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/graph/inventory.json)|
|계획 질의|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/graph/queries.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/graph/queries.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/graph/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/graph/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/graph/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/graph/runtime.json)|
|에피소드 용량|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/graph/sizes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/graph/sizes.csv)|
|계획 수와 비용|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/graph/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/graph/summary.csv)|
|동결 계획 검증|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/holdout/availability.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/holdout/availability.csv)|
|후보와 기각 사유|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/holdout/edges.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/holdout/edges.csv)|
|완료 원장과 파일 검증|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/holdout/inventory.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/holdout/inventory.json)|
|동결 계획 검증|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/holdout/matched_plans.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/holdout/matched_plans.csv)|
|계획 질의|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/holdout/queries.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/holdout/queries.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/holdout/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/holdout/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/holdout/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/holdout/runtime.json)|
|에피소드 용량|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/holdout/sizes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/holdout/sizes.csv)|
|계획 수와 비용|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/holdout/summary.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/holdout/summary.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/ledger/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/ledger/events.csv)|
|완료 원장과 파일 검증|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/ledger/inventory.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/ledger/inventory.json)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/ledger/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/ledger/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/ledger/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/ledger/runtime.json)|
|에피소드 용량|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/ledger/sizes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/ledger/sizes.csv)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/ledger/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/ledger/trials.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/methods.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/methods.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/motion.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/motion.json)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/occlusion.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/occlusion.csv)|
|출발 관문 분리|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/oracle/conditions.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/oracle/conditions.csv)|
|출발 관문 분리|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/oracle/oracle.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/oracle/oracle.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/oracle/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/oracle/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/oracle/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/oracle/runtime.json)|
|대응 비교|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/paired.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/paired.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/paths/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/paths/events.csv)|
|경로와 형상|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/paths/geometry.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/paths/geometry.csv)|
|경로와 형상|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/paths/ik.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/paths/ik.csv)|
|경로와 형상|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/paths/plans.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/paths/plans.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/paths/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/paths/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/paths/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/paths/runtime.json)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/paths/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/paths/trials.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/paths_summary.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/paths_summary.json)|
|HOME 세 프레임과 재심사|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/pixels/audit.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/pixels/audit.csv)|
|HOME 세 프레임과 재심사|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/pixels/frames.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/pixels/frames.csv)|
|HOME 세 프레임과 재심사|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/pixels/objects.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/pixels/objects.csv)|
|HOME 세 프레임과 재심사|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/pixels/orphans.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/pixels/orphans.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/pixels/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/pixels/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/pixels/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/pixels/runtime.json)|
|HOME 세 프레임과 재심사|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/pixels/visibility.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/pixels/visibility.csv)|
|동결 계획 규약|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/planning.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/planning.json)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/poses.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/poses.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/projection.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/projection.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/quality.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/quality.json)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/recorded_bytes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/recorded_bytes.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/records.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/records.json)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/reference/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/reference/events.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/reference/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/reference/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/reference/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/reference/runtime.json)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/reference/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/reference/trials.csv)|
|교정 검사 대조|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/reference/veto.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/reference/veto.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/seeds.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/seeds.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/shadow/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/shadow/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/shadow/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/shadow/runtime.json)|
|승인 단일 조건 반사실|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/shadow/shadow.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/shadow/shadow.csv)|
|승인 단일 조건 반사실|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/shadow/views.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/shadow/views.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/shadow_rates.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/shadow_rates.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/split_quality.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/split_quality.csv)|
|실험 지표|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/storage.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/storage.json)|
|규모별 외삽|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/storage_scale.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/storage_scale.csv)|
|형식별 실측|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/storage_totals.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/storage_totals.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/sweep/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/sweep/events.csv)|
|경로 대안|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/sweep/lower.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/sweep/lower.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/sweep/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/sweep/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/sweep/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/sweep/runtime.json)|
|경로 대안|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/sweep/sweep.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/sweep/sweep.csv)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/sweep/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/sweep/trials.csv)|
|경로 대안|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/sweep/witness.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/sweep/witness.csv)|
|상태 전이|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/tilts/events.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/tilts/events.csv)|
|완료 원장과 파일 검증|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/tilts/inventory.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/tilts/inventory.json)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/tilts/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/tilts/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/tilts/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/tilts/runtime.json)|
|에피소드 용량|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/tilts/sizes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/tilts/sizes.csv)|
|물리 결과|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/tilts/trials.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/tilts/trials.csv)|
|동결 인식기와 상자·마스크|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/vision/boxes.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/vision/boxes.csv)|
|동결 인식기와 상자·마스크|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/vision/matches.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/vision/matches.csv)|
|원격 파일 목록과 버전|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/vision/run.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/vision/run.json)|
|환경·설정|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/vision/runtime.json`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/vision/runtime.json)|
|동결 인식기와 상자·마스크|[`/home/rokey/SO101-Robot-Learning/results/phase09-gates-v1/vision/scores.csv`](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-gates-v1/vision/scores.csv)|

### 자동 검사

|용도|절대 경로|
|---|---|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_expert.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_expert.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_gates.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_gates.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_pack.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_pack.py)|
|자동 검사|[`/home/rokey/SO101-Robot-Learning/tests/test_phase09_tamp.py`](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_tamp.py)|
