# Phase 9d~9g · phase09-multi-v1 산출물 색인

[상세 보고서](phase09_multi.md) · [판단 기록](../DECISIONS.md) · [검증 현황](../GAP_ANALYSIS.md)

## Kaggle 저장본과 원격 출력

전부 비공개 CPU v1이다. 입력은 소유자 `geekdele`의 `so101-` 뒤 이름이다. inventory에는 Dataset `geekdele/so101-bench-real-sample`도 연결했다. multi-grid, color-selection, multi-audit는 기존 `ultralytics/yolo11-seg/PyTorch/default/1`을 재사용한다. 마지막 열은 각 노트북 안의 절대 경로다.

| 저장본 | 진입 코드 | 연결 출력 | 출력 파일 |
|---|---|---|---|
| [inventory v1](https://www.kaggle.com/code/geekdele/so101-phase09-inventory/versions/1) | `phase09_inventory.py` | phase01-pca, phase05-video-alignment | `/kaggle/working/inventory.json`<br>`/kaggle/working/streams.csv`<br>`/kaggle/working/private_0.jpg`<br>`/kaggle/working/private_1.jpg`<br>`/kaggle/working/private_2.jpg`<br>`/kaggle/working/private_3.jpg`<br>`/kaggle/working/private_4.jpg` |
| [four-props v1](https://www.kaggle.com/code/geekdele/so101-phase09-four-props/versions/1) | `phase09_four.py` | phase09-scene-check | `/kaggle/working/pilot.csv`<br>`/kaggle/working/pilot.json` |
| [catalog v1](https://www.kaggle.com/code/geekdele/so101-phase09-catalog/versions/1) | `phase09_catalog_check.py` | phase09-scene-check | `/kaggle/working/catalog.csv`<br>`/kaggle/working/catalog.json`<br>`/kaggle/working/catalog.png` |
| [domain v1](https://www.kaggle.com/code/geekdele/so101-phase09-domain/versions/1) | `phase09_domain.py` | phase09-scene-check, phase09-catalog | `/kaggle/working/domain.json`<br>`/kaggle/working/train_multi.joblib`<br>`/kaggle/working/validation_multi.joblib`<br>`/kaggle/working/test_multi.joblib`<br>`/kaggle/working/variant_multi.joblib`<br>`/kaggle/working/unknown_multi.joblib`<br>`/kaggle/working/partial_multi.joblib`<br>`/kaggle/working/hidden_multi.joblib` |
| [region-test v1](https://www.kaggle.com/code/geekdele/so101-phase09-region-test/versions/1) | `phase09_region_test.py` | phase09-domain | `/kaggle/working/regions.json`<br>`/kaggle/working/regions_summary.csv`<br>`/kaggle/working/regions_per_class.csv`<br>`/kaggle/working/regions_strata.csv`<br>`/kaggle/working/regions_matrix.csv`<br>`/kaggle/working/proposal_counts.csv`<br>`/kaggle/working/locations.csv`<br>`/kaggle/working/rgb.joblib`<br>`/kaggle/working/hsv.joblib`<br>`/kaggle/working/depth.joblib` |
| [multi-grid v1](https://www.kaggle.com/code/geekdele/so101-phase09-multi-grid/versions/1) | `phase09_multiyolo.py` | phase05-yolo-check, phase09-detection-scenes, phase09-domain | `/kaggle/working/grid.json`<br>`/kaggle/working/grid_learning.csv`<br>`/kaggle/working/grid_summary.csv`<br>`/kaggle/working/grid_per_class.csv`<br>`/kaggle/working/grid_strata.csv`<br>`/kaggle/working/grid_matrix.csv`<br>`/kaggle/working/grid.pt`<br>`/kaggle/working/transfer.pt` |
| [target-selection v1](https://www.kaggle.com/code/geekdele/so101-phase09-target-selection/versions/1) | `phase09_select.py` | phase09-scene-check, phase09-region-test | `/kaggle/working/selection.csv`<br>`/kaggle/working/selection.json`<br>`/kaggle/working/selection_groups.csv` |
| [color-selection v1](https://www.kaggle.com/code/geekdele/so101-phase09-color-selection/versions/1) | `phase09_color_selection.py` | phase05-yolo-check, phase09-scene-check, phase09-region-test, phase09-multi-grid | `/kaggle/working/color_selection.csv`<br>`/kaggle/working/color_selection.json` |
| [multi-reach v1](https://www.kaggle.com/code/geekdele/so101-phase09-multi-reach/versions/1) | `phase09_multi_reach.py` | phase09-scene-check, phase09-region-test, phase09-target-selection | `/kaggle/working/reaches.csv`<br>`/kaggle/working/reach.json`<br>`/kaggle/working/multi_motion.csv` |
| [multi-audit v1](https://www.kaggle.com/code/geekdele/so101-phase09-multi-audit/versions/1) | `phase09_multi_audit.py` | phase05-yolo-check, phase09-scene-check, phase09-domain, phase09-region-test, phase09-multi-grid, phase09-multi-reach | `/kaggle/working/idle.csv`<br>`/kaggle/working/focus.csv`<br>`/kaggle/working/audit.json` |
| [id-reach v1](https://www.kaggle.com/code/geekdele/so101-phase09-id-reach/versions/1) | `phase09_id_reach.py` | phase09-scene-check, phase09-region-test, phase09-target-selection, phase09-multi-reach | `/kaggle/working/by_id.csv`<br>`/kaggle/working/by_id.json`<br>`/kaggle/working/id_motion.csv` |

실물 판독 시트, 모델·중간 파일, 프레임별 multi_motion.csv와 id_motion.csv는 Kaggle에만 남긴다. catalog.png는 아래 multi_catalog.png에 대응한다. observations.csv는 표본 판독 기록이다. choices_by_class.csv와 reach_by_class.csv는 저장된 평가 지표를 집계한 표다.

## 지침과 연구 문서

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 선별된 지표만 추적 | `/home/rokey/SO101-Robot-Learning/.gitignore` | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) |
| 다중 객체 연구 지침 | `/home/rokey/SO101-Robot-Learning/AGENTS.md` | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| 채택 상태와 재검토 이유 | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| 비교 가설과 설계 | `/home/rokey/SO101-Robot-Learning/DESIGN.md` | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| 11개 실행 기록 | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| 능력별 판정과 미검증 지점 | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| 관측과 명령의 연결 규칙 | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) |
| 프로젝트 진입점 | `/home/rokey/SO101-Robot-Learning/README.md` | [README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) |
| 핵심 결과 | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |

## 상세 보고서

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 실험 계약과 상세 해석 | `/home/rokey/SO101-Robot-Learning/reports/phase09_multi.md` | [phase09_multi.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_multi.md) |
| 산출물 색인 | `/home/rokey/SO101-Robot-Learning/reports/phase09_multi_files.md` | [phase09_multi_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_multi_files.md) |

## 시각화

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 합성 모델 24종 | `/home/rokey/SO101-Robot-Learning/figures/phase09/multi_catalog.png` | [multi_catalog.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/multi_catalog.png) |
| 손실·검증 곡선과 일반화 | `/home/rokey/SO101-Robot-Learning/figures/phase09/multi_detection.png` | [multi_detection.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/multi_detection.png) |
| 출발·정지와 대조군 | `/home/rokey/SO101-Robot-Learning/figures/phase09/multi_reach.png` | [multi_reach.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/multi_reach.png) |

## 정량적 결과

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 대조 실행과 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/audit.json` | [audit.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/audit.json) |
| 지정한 쪽과 정답 개체 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/by_id.csv` | [by_id.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/by_id.csv) |
| ID 접근 통과와 기록 수 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/by_id.json` | [by_id.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/by_id.json) |
| 모델별 가시·깊이 픽셀 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/catalog.csv` | [catalog.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/catalog.csv) |
| 등록 순서와 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/catalog.json` | [catalog.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/catalog.json) |
| 조건·클래스별 선택 정확도 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/choices_by_class.csv` | [choices_by_class.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/choices_by_class.csv) |
| RGB 계열 요청별 판정 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/color_selection.csv` | [color_selection.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/color_selection.csv) |
| 선택 기록 수와 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/color_selection.json` | [color_selection.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/color_selection.json) |
| 분할별 장면·물체·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/domain.json` | [domain.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/domain.json) |
| 가림·미지·새 형상만 재채점 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/focus.csv` | [focus.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/focus.csv) |
| 학습 비용·가중치 해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/grid.json` | [grid.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/grid.json) |
| epoch별 손실·검증·문턱 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/grid_learning.csv` | [grid_learning.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/grid_learning.csv) |
| 격자·전이 희소 혼동행렬 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/grid_matrix.csv` | [grid_matrix.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/grid_matrix.csv) |
| 격자·전이 종류별 지표와 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/grid_per_class.csv` | [grid_per_class.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/grid_per_class.csv) |
| 격자·전이 환경별 재현율 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/grid_strata.csv` | [grid_strata.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/grid_strata.csv) |
| 격자·전이 분할별 요약 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/grid_summary.csv` | [grid_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/grid_summary.csv) |
| 같은 시드의 정지 대비 물체 이동 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/idle.csv` | [idle.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/idle.csv) |
| 영상 범위와 디코딩 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/inventory.json` | [inventory.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/inventory.json) |
| 물체별 투영·깊이 거리 오차 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/locations.csv` | [locations.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/locations.csv) |
| 실물 후보별 관측 시연과 특성 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/observations.csv` | [observations.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/observations.csv) |
| 초기 6클래스 지표 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/pilot.csv` | [pilot.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/pilot.csv) |
| 초기 검증과 패키지 버전 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/pilot.json` | [pilot.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/pilot.json) |
| 깊이 후보와 허용 수 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/proposal_counts.csv` | [proposal_counts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/proposal_counts.csv) |
| 접근 진입과 통과 기록 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/reach.json` | [reach.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/reach.json) |
| 도달률·오접근·접촉·오차·시간 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/reach_by_class.csv` | [reach_by_class.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/reach_by_class.csv) |
| 단독·복수 접근 시도별 기록 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/reaches.csv` | [reaches.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/reaches.csv) |
| 문턱·클래스 무관 검출·비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/regions.json` | [regions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/regions.json) |
| 영역·트리 희소 혼동행렬 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/regions_matrix.csv` | [regions_matrix.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/regions_matrix.csv) |
| 영역·트리 종류별 지표와 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/regions_per_class.csv` | [regions_per_class.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/regions_per_class.csv) |
| 영역·트리 환경별 재현율 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/regions_strata.csv` | [regions_strata.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/regions_strata.csv) |
| 영역·트리 분할별 요약 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/regions_summary.csv` | [regions_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/regions_summary.csv) |
| 깊이 대조 요청별 판정 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/selection.csv` | [selection.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/selection.csv) |
| 허가된 종류와 교차 관측 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/selection.json` | [selection.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/selection.json) |
| 허가 방법별 집계 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/selection_groups.csv` | [selection_groups.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/selection_groups.csv) |
| 실물 영상 구간별 프레임과 통계 | `/home/rokey/SO101-Robot-Learning/results/phase09-multi-v1/streams.csv` | [streams.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-multi-v1/streams.csv) |

## 실험 코드

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 형상과 역할 레지스트리 | `/home/rokey/SO101-Robot-Learning/research/phase09_catalog.py` | [phase09_catalog.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_catalog.py) |
| 독립 렌더 확인 | `/home/rokey/SO101-Robot-Learning/research/phase09_catalog_check.py` | [phase09_catalog_check.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_catalog_check.py) |
| RGB 계열 선택 대조 | `/home/rokey/SO101-Robot-Learning/research/phase09_color_selection.py` | [phase09_color_selection.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_color_selection.py) |
| 장면 무작위화와 분할 | `/home/rokey/SO101-Robot-Learning/research/phase09_domain.py` | [phase09_domain.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_domain.py) |
| 기존 4종 진입 검사 | `/home/rokey/SO101-Robot-Learning/research/phase09_four.py` | [phase09_four.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_four.py) |
| 동일 클래스 지정과 채점 | `/home/rokey/SO101-Robot-Learning/research/phase09_id_reach.py` | [phase09_id_reach.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_id_reach.py) |
| 후보 영역·형상·광선 | `/home/rokey/SO101-Robot-Learning/research/phase09_instances.py` | [phase09_instances.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_instances.py) |
| 실물 스트림과 판독 표본 | `/home/rokey/SO101-Robot-Learning/research/phase09_inventory.py` | [phase09_inventory.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_inventory.py) |
| 정지 대조와 집중 재채점 | `/home/rokey/SO101-Robot-Learning/research/phase09_multi_audit.py` | [phase09_multi_audit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_multi_audit.py) |
| 접근 전 검사와 실행 | `/home/rokey/SO101-Robot-Learning/research/phase09_multi_reach.py` | [phase09_multi_reach.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_multi_reach.py) |
| 저장 지표 집계와 그래프 | `/home/rokey/SO101-Robot-Learning/research/phase09_multi_report.py` | [phase09_multi_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_multi_report.py) |
| 일대일 대응과 위치 오차 | `/home/rokey/SO101-Robot-Learning/research/phase09_multiscore.py` | [phase09_multiscore.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_multiscore.py) |
| 가변 클래스 격자·전이 | `/home/rokey/SO101-Robot-Learning/research/phase09_multiyolo.py` | [phase09_multiyolo.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_multiyolo.py) |
| 영역 분류와 평가 | `/home/rokey/SO101-Robot-Learning/research/phase09_region_test.py` | [phase09_region_test.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_region_test.py) |
| 관측·추적·허가 인터페이스 | `/home/rokey/SO101-Robot-Learning/research/phase09_scene_view.py` | [phase09_scene_view.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scene_view.py) |
| 260장면 정지 선택 | `/home/rokey/SO101-Robot-Learning/research/phase09_select.py` | [phase09_select.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_select.py) |
| 보정·렌더와 채점용 라벨 | `/home/rokey/SO101-Robot-Learning/research/phase09_table.py` | [phase09_table.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_table.py) |

## 검증 코드

| 용도 | 로컬 절대 경로 | GitHub main |
|---|---|---|
| 지표·분할·신원·좌표 단위 검사 | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_multi.py` | [test_phase09_multi.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_multi.py) |
