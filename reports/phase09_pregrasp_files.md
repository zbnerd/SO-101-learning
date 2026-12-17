# Phase 9h 후속 연구 산출물

2026-12-18 · [기능별 판정](../CAPABILITY_MATRIX.md) · [채택과 보류의 근거](../DECISIONS.md) · [이전 9h](phase09_servo.md)

[안경](phase09_prepose.md)은 가림 판정과 IK를 따로 읽는다. [큐브 통합](phase09_integration.md)은 v16의 재현 배치와 신규 배치를 구분한다. [Transformer](phase09_transformer.md)는 같은 영역의 분류와 관측 이력에 대한 오프라인 예측이다. 정지까지의 실험에서 이 예측으로 팔을 움직이지 않았다.

## Kaggle CPU 재현

각 링크는 소유자 권한이 필요한 비공개 저장본이다. 버전에 포함한 Python 소스와 선행 입력을 사용한다. 현재 저장소는 수정 이력이 반영된 최종 소스여서 초기 실패를 재현할 때는 해당 버전의 셀을 사용한다. 특히 v12와 v13의 정면 기준이 다르다. [버전 명세](../results/phase09-pregrasp-v1/versions.json)는 실행 파일, 마운트한 선행 Notebook·모델, 컨테이너, 회수한 출력의 SHA-256을 포함한다. code_sha256은 각 코드 셀 source를 이어 붙인 뒤 셀 사이에 LF 하나를 넣어 계산한 UTF-8 해시다. 오류 v7의 소스 해시는 없다.

출력 파일은 모두 해당 버전의 `/kaggle/working/` 기준이다. v13과 v16의 front_same_view.csv는 동일하다. GPU 작업을 제출하지 않았으며 주간 GPU 잔여량은 이 실행에서 확인하지 못했다.

|저장본|실행 파일|검증 범위|회수한 결과|
|---|---|---|---|
|[v4](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/4)|`phase09_presence.py`|존재·가림·패드 간격|jaw_fk.csv, presence.csv, presence.png, rig.json|
|[v5](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/5)|`phase09_generalize.py`|기존 검출기·새 형상|fresh_matrix.csv, fresh_per_class.csv, fresh_strata.csv, fresh_summary.csv, grid_lock.json, grid_sweep.csv, support_counts.csv, train_counts.csv|
|[v6](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/6)|`phase09_posecheck.py`|고정 위치 회전과 자세|candidates.json, contacts.png, rotation.csv|
|[v7](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/7)|`phase09_routecheck.py`|복합 클래스명 해석 오류로 중단|실패 로그만 보존|
|[v8](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/8)|`phase09_routecheck.py`|경로 검사·안경 진단|glasses.csv, glasses.png, path_checks.csv, route_trace.csv, routes.csv|
|[v9](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/9)|`phase09_watchcheck.py`|ID와 주기·지연|identity.csv, schedule.csv, watchdog.json|
|[v10](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/10)|`phase09_recheck.py`|시점 변경·우회 재검사|detours.csv, recheck.csv|
|[v11](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/11)|`phase09_integration.py`|초기 통합 실패 포함|integrated.csv, integrated_trace.csv, integration.json, updates.csv|
|[v12](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/12)|`phase09_recovery.py`|정면 검증 실패로 Test 생략|front_validation.csv|
|[v13](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/13)|`phase09_recovery.py`|같은 시점 재확인|front_same_view.csv, fusion.csv, fusion.json, fusion_events.csv, fusion_trace.csv|
|[v14](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/14)|`phase09_foreground.py`|예기치 않은 전경 분석|foreground.csv|
|[v15](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/15)|`phase09_patchstudy.py`|영역 분류기 비교|patch.json, patch_accuracy.csv, patch_classes.csv, patch_history.csv|
|[v16](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/16)|`phase09_workcell.py`|비활성 물체 격리 대조|front_same_view.csv, parked.csv, parked.json, parked_events.csv, parked_trace.csv|
|[v17](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/17)|`phase09_temporal.py`|시계열 예측|temporal.csv, temporal.json, temporal_history.csv|

기존 [실물 영상 검토본](https://www.kaggle.com/code/geekdele/so101-phase09-inventory/versions/1)의 `/kaggle/working/private_2.jpg`를 보고 기록한 부분 라벨은 real_review.csv에만 있다. 이 시연은 독립 평가에서 제외했다. 원본 영상과 비공개 검토본은 GitHub에 싣지 않는다.

아래 회수 예시는 지정 버전의 지표와 그림만 받는다. 로컬에서는 회수본을 분석해 그래프를 그리고 자동 테스트를 한다. 이미지와 관절 실험, 모델 학습은 Kaggle에서 실행했다.

```bash
kaggle kernels output geekdele/so101-phase09-reobserve/16 --file-pattern '.*[.](csv|json|png)$' -p /tmp/so101-reobserve-v16
MPLBACKEND=Agg .venv/bin/python research/phase09_capability_plots.py
MPLBACKEND=Agg .venv/bin/python research/phase09_attention_plots.py
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests -v
```

OpenCV와 rosbags 등 테스트 의존성이 필요하다. 85개 테스트가 통과했다. 테스트가 검증한 소스 계약과 저장 결과를 실시간 제어 또는 실물 성능으로 해석하지 않는다.

## Kaggle에만 저장한 영상과 가중치

|버전|용도|전체 경로|
|---|---|---|
|[v11](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/11)|상단 첫 비교 310프레임|`/kaggle/working/open_comparison.mp4`|
|[v13](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/13)|정면 융합 실패 351프레임|`/kaggle/working/fusion.mp4`|
|[v15](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/15)|영역 분류|`/kaggle/working/cnn_patch.pt`|
|[v15](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/15)|영역 분류|`/kaggle/working/resnet_patch.pt`|
|[v15](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/15)|영역 분류|`/kaggle/working/vit_patch.pt`|
|[v16](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/16)|장면 수정 후 429프레임|`/kaggle/working/parked.mp4`|
|[v17](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/17)|시간 이력별 예측|`/kaggle/working/temporal_vision.pt`|
|[v17](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/17)|시간 이력별 예측|`/kaggle/working/temporal_joints.pt`|
|[v17](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/17)|시간 이력별 예측|`/kaggle/working/temporal_tcp.pt`|
|[v17](https://www.kaggle.com/code/geekdele/so101-phase09-reobserve/versions/17)|시간 이력별 예측|`/kaggle/working/temporal_both.pt`|

v15는 patch.json, v17은 temporal.json의 models 항목에서 종류별 sha를 확인한다. 해당 저장본의 소스를 불러온 Kaggle 환경에서 다음과 같이 복원한다. 영역 입력은 마스크를 포함한 24×24 영상이고 시간 입력은 해당 버전이 만든 이력 텐서다.

```python
from pathlib import Path
import torch
from phase09_patchstudy import Vision
from phase09_temporal import Predictor

def load_region(folder, kind):
    ck = torch.load(Path(folder) / f"{kind}_patch.pt", map_location="cpu", weights_only=True)
    model = Vision(kind)
    model.load_state_dict(ck["state"])
    return model.eval(), ck["labels"]

def predict_delta(folder, kind, history):
    ck = torch.load(Path(folder) / f"temporal_{kind}.pt", map_location="cpu", weights_only=True)
    model = Predictor()
    model.load_state_dict(ck["weights"])
    with torch.inference_mode():
        return model.eval()(history / ck["std"] * ck["mask"]) * ck["scale"]
```


## 연구 문서

|용도|GitHub 파일|로컬 절대 경로|
|---|---|---|
|지표와 그림만 허용|[.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|`/home/rokey/SO101-Robot-Learning/.gitignore`|
|연구·안전 규칙|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|
|17종의 단계별 증거|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|
|판정 근거|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|
|비교와 VLA 설계|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|
|실험 이력|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|
|미해결 사항|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|
|작업 순서·복구|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|
|프로젝트 진입점|[README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md)|`/home/rokey/SO101-Robot-Learning/README.md`|
|결과 요약|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|

## 상세 보고서

|용도|GitHub 파일|로컬 절대 경로|
|---|---|---|
|B 형상과 분포 변화|[phase09_generalize.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_generalize.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_generalize.md`|
|F 첫 통합|[phase09_integration.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_integration.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_integration.md`|
|G 모듈 계약과 대안|[phase09_interfaces.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_interfaces.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_interfaces.md`|
|현재 색인|[phase09_pregrasp_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_pregrasp_files.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_pregrasp_files.md`|
|C 파지 후보·안경|[phase09_prepose.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_prepose.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_prepose.md`|
|A 존재·부재·가림|[phase09_presence.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_presence.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_presence.md`|
|D 경로와 제약|[phase09_routes.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_routes.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_routes.md`|
|ViT·시계열 비교|[phase09_transformer.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_transformer.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_transformer.md`|
|E 추적·시한|[phase09_watch.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_watch.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_watch.md`|

## 그림

|용도|GitHub 파일|로컬 절대 경로|
|---|---|---|
|학습 곡선·시각 및 시간 예측|[attention.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pregrasp/attention.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/pregrasp/attention.png`|
|인식·회전·손목 비교|[benchmarks.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pregrasp/benchmarks.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/pregrasp/benchmarks.png`|
|윤곽·방향·접촉 후보|[contacts.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pregrasp/contacts.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/pregrasp/contacts.png`|
|위치·방향 보정 과정|[correction.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pregrasp/correction.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/pregrasp/correction.png`|
|각도별 안경 가림|[glasses.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pregrasp/glasses.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/pregrasp/glasses.png`|
|시계와 경로 진단|[motion.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pregrasp/motion.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/pregrasp/motion.png`|
|성공과 중단 원인|[outcome.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pregrasp/outcome.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/pregrasp/outcome.png`|
|A 존재·부재·가림|[presence.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/pregrasp/presence.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/pregrasp/presence.png`|

## 실험 지표

|용도|GitHub 파일|로컬 절대 경로|
|---|---|---|
|후보별 접촉·축·유효성|[candidates.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/candidates.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/candidates.json`|
|우회 경로 시계열|[detours.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/detours.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/detours.csv`|
|배경 오류 원인|[foreground.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/foreground.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/foreground.csv`|
|검출 혼동 행렬|[fresh_matrix.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/fresh_matrix.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/fresh_matrix.csv`|
|물체별 검출·위치|[fresh_per_class.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/fresh_per_class.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/fresh_per_class.csv`|
|조건별 검출|[fresh_strata.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/fresh_strata.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/fresh_strata.csv`|
|검출기 비교 요약|[fresh_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/fresh_summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/fresh_summary.csv`|
|같은 시점의 정면 확인|[front_same_view.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/front_same_view.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/front_same_view.csv`|
|초기 정면 판정 실패|[front_validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/front_validation.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/front_validation.csv`|
|정면 융합 결과|[fusion.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/fusion.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/fusion.csv`|
|정면 융합 결과 설정·해시|[fusion.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/fusion.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/fusion.json`|
|정면 융합 관측·갱신 이력|[fusion_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/fusion_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/fusion_events.csv`|
|정면 융합 궤적|[fusion_trace.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/fusion_trace.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/fusion_trace.csv`|
|각도별 안경 가림|[glasses.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/glasses.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/glasses.csv`|
|검출 설정 고정|[grid_lock.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/grid_lock.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/grid_lock.json`|
|신뢰도·NMS 조합|[grid_sweep.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/grid_sweep.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/grid_sweep.csv`|
|ID 연결·추적|[identity.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/identity.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/identity.csv`|
|최초 통합 기록|[integrated.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/integrated.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/integrated.csv`|
|최초 통합 궤적|[integrated_trace.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/integrated_trace.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/integrated_trace.csv`|
|F 첫 통합 설정·해시|[integration.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/integration.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/integration.json`|
|개구각과 패드 간격|[jaw_fk.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/jaw_fk.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/jaw_fk.csv`|
|격리 대조 결과|[parked.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/parked.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/parked.csv`|
|격리 대조 결과 설정·해시|[parked.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/parked.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/parked.json`|
|격리 대조 관측·갱신 이력|[parked_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/parked_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/parked_events.csv`|
|격리 대조 궤적|[parked_trace.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/parked_trace.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/parked_trace.csv`|
|영역별 학습 설정과 비용|[patch.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/patch.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/patch.json`|
|조건별 영역 정확도|[patch_accuracy.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/patch_accuracy.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/patch_accuracy.csv`|
|클래스별 영역 정답|[patch_classes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/patch_classes.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/patch_classes.csv`|
|영역 분류 학습 곡선|[patch_history.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/patch_history.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/patch_history.csv`|
|경로 거부와 우회|[path_checks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/path_checks.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/path_checks.csv`|
|A 존재·부재·가림|[presence.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/presence.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/presence.csv`|
|실물 검토 부분 라벨|[real_review.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/real_review.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/real_review.csv`|
|다른 시점 재관측|[recheck.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/recheck.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/recheck.csv`|
|관절 한계와 패드|[rig.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/rig.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/rig.json`|
|위치 고정·각도별 IK|[rotation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/rotation.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/rotation.csv`|
|접근 시계열|[route_trace.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/route_trace.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/route_trace.csv`|
|D 경로와 제약|[routes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/routes.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/routes.csv`|
|루프 시각·지연|[schedule.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/schedule.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/schedule.csv`|
|라벨 수와 크기|[support_counts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/support_counts.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/support_counts.csv`|
|시간 지연별 이력 예측|[temporal.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/temporal.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/temporal.csv`|
|시간 지연별 이력 예측 설정·해시|[temporal.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/temporal.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/temporal.json`|
|시계열 학습 곡선|[temporal_history.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/temporal_history.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/temporal_history.csv`|
|훈련 지지 표본|[train_counts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/train_counts.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/train_counts.csv`|
|첫 통합 재계획|[updates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/updates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/updates.csv`|
|버전·해시·입력|[versions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/versions.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/versions.json`|
|순서·중복·만료|[watchdog.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-pregrasp-v1/watchdog.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-pregrasp-v1/watchdog.json`|

## 분석 및 실험 코드

|용도|GitHub 파일|로컬 절대 경로|
|---|---|---|
|신경망 학습과 성능 그림|[phase09_attention_plots.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_attention_plots.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_attention_plots.py`|
|접근·실패 재집계 그림|[phase09_capability_plots.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_capability_plots.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_capability_plots.py`|
|배경 오류 원인|[phase09_foreground.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_foreground.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_foreground.py`|
|B 형상과 분포 변화|[phase09_generalize.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_generalize.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_generalize.py`|
|안경의 가린 면적|[phase09_glasscheck.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_glasscheck.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_glasscheck.py`|
|F 첫 통합|[phase09_integration.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_integration.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_integration.py`|
|시각 분류기 학습|[phase09_patchstudy.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_patchstudy.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_patchstudy.py`|
|회전별 자세 검사|[phase09_posecheck.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_posecheck.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_posecheck.py`|
|경로 갱신 전 검사|[phase09_preflight.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_preflight.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_preflight.py`|
|C 파지 후보·안경|[phase09_prepose.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_prepose.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_prepose.py`|
|A 존재·부재·가림|[phase09_presence.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_presence.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_presence.py`|
|다른 시점 재관측|[phase09_recheck.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_recheck.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_recheck.py`|
|정면 증거와 복구|[phase09_recovery.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_recovery.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_recovery.py`|
|접근과 우회 시험|[phase09_routecheck.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_routecheck.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_routecheck.py`|
|D 경로와 제약|[phase09_routes.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_routes.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_routes.py`|
|시간 지연별 이력 예측|[phase09_temporal.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_temporal.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_temporal.py`|
|E 추적·시한|[phase09_watch.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_watch.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_watch.py`|
|시간·ID 시험|[phase09_watchcheck.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_watchcheck.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_watchcheck.py`|
|비활성 물체 격리 시험|[phase09_workcell.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_workcell.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_workcell.py`|

## 테스트

|용도|GitHub 파일|로컬 절대 경로|
|---|---|---|
|계약·회귀 검증|[test_phase09_pregrasp.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_pregrasp.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_pregrasp.py`|
