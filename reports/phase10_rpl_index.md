# 9y 마감과 Phase 10 산출물

기준 [7fb659d](https://github.com/zbnerd/SO-101-learning/commit/7fb659dace9dbe69e7fddcde5eac68f0c1582510) · [9y 종료](phase09_close.md) · [설계와 결과](phase10_rpl.md) · [판정](../DECISIONS.md)

## Kaggle 비공개 버전

원본 영상, 센서, 교사 정답과 가중치는 비공개 입력과 Output에 유지한다. GPU 두 건은 수동 Run All 후 생성될 경로를 적었다.

|저장본|검증 범위|원격 경로|
|---|---|---|
|[reuse v2](https://www.kaggle.com/code/geekdele/so101-rpl-reuse/versions/2)|캐시·체크포인트 비교|`/kaggle/working/review/ · reuse.json`|
|[masks v3](https://www.kaggle.com/code/geekdele/so101-rpl-masks/versions/3)|720뷰, 센서 및 교사|`/kaggle/working/rpl_masks/ · masks.csv`|
|[check v3](https://www.kaggle.com/code/geekdele/so101-rpl-check/versions/3)|1,440개 파일과 손실 입력|`/kaggle/working/verified.json`|
|[depth v1](https://www.kaggle.com/code/geekdele/so101-rpl-depth/versions/1)|기존 검출·통 판정|`/kaggle/working/depth.csv · depth.json`|
|[fusion v1](https://www.kaggle.com/code/geekdele/so101-rpl-fusion/versions/1)|동일 장면의 측면 관측|`/kaggle/working/fusion.csv · fusion.json`|
|[episodes v1](https://www.kaggle.com/code/geekdele/so101-rpl-episodes/versions/1)|4개 위치군의 시연|`/kaggle/working/blocks/ · replay.zip · trials.csv`|
|[bridge v1](https://www.kaggle.com/code/geekdele/so101-rpl-bridge/versions/1)|근거리 이동 시연|`/kaggle/working/blocks/ · replay.zip · trials.csv`|
|[paths v2](https://www.kaggle.com/code/geekdele/so101-rpl-paths/versions/2)|Strict 입력과 6개 모델|`/kaggle/working/routes.npz · paths.csv · paths.json`|
|[seg v1](https://www.kaggle.com/code/geekdele/so101-rpl-seg/versions/1) · [편집](https://www.kaggle.com/code/geekdele/so101-rpl-seg/edit)|코드만 · 전용 분할|`/kaggle/working/rpl_seg/`|
|[routes v1](https://www.kaggle.com/code/geekdele/so101-rpl-routes/versions/1) · [편집](https://www.kaggle.com/code/geekdele/so101-rpl-routes/edit)|코드만 · 경로 학습|`/kaggle/working/rpl_{bc,act,diffusion}_{scratch,frozen}/`|

[BC·ACT 실물 v2](https://www.kaggle.com/code/geekdele/so101-bc-act-4367-offline/versions/2) · [Diffusion 실물 v2](https://www.kaggle.com/code/geekdele/so101-diffusion-4367-offline/versions/2) · [캐시 6구간](phase09_vault.md)

## 로컬 파일과 원격 링크

파일별 경로는 저장소 루트와 main 브랜치를 기준으로 한다. run.json은 저장한 소스와 입력 대조 정보다. CPU 결과 표의 원본은 각 비공개 버전에 남긴다.

|용도|로컬 절대 경로|GitHub|
|---|---|---|
|연구 관리|`/home/rokey/SO101-Robot-Learning/.gitattributes`|[.gitattributes](https://github.com/zbnerd/SO-101-learning/blob/main/.gitattributes)|
|연구 관리|`/home/rokey/SO101-Robot-Learning/.gitignore`|[.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|
|연구 관리|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|연구 관리|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|연구 관리|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|연구 관리|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|연구 관리|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|연구 관리|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|연구 관리|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|연구 관리|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|
|9y 재분석|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/baseline.png`|[baseline.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/baseline.png)|
|관절 기록|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/bridge/replay.zip`|[replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/bridge/replay.zip)|
|관절 기록|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/episodes/replay.zip`|[replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/episodes/replay.zip)|
|CPU 비교 그래프|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/pilot.png`|[pilot.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/pilot.png)|
|연구 보고서|`/home/rokey/SO101-Robot-Learning/reports/phase09_close.md`|[phase09_close.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_close.md)|
|연구 보고서|`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md`|[phase10_rpl.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md)|
|연구 보고서|`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl_index.md`|[phase10_rpl_index.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl_index.md)|
|Read-only analysis of 9y records. No measurements are returned to training code.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_audit.py`|[phase10_rpl_audit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_audit.py)|
|bridge 연구 코드|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_bridge.py`|[phase10_rpl_bridge.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_bridge.py)|
|CPU only. Verify private 9u ledgers and export a sensor-only training tensor.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_bundle.py`|[phase10_rpl_bundle.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_bundle.py)|
|Read-only CPU test of pinned RGB labels and model IO. No optimizer, no updates.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_check.py`|[phase10_rpl_check.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_check.py)|
|Match Kaggle versions against prepared sources and audit every reduced playback.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_collect.py`|[phase10_rpl_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_collect.py)|
|Offline top RGB-D comparator. Truth is opened after inference only.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_depth.py`|[phase10_rpl_depth.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_depth.py)|
|draft 연구 코드|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_draft.py`|[phase10_rpl_draft.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_draft.py)|
|Matched single-view and three-view sensor estimates, with post hoc scoring only.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_fusion.py`|[phase10_rpl_fusion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_fusion.py)|
|masks 연구 코드|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_masks.py`|[phase10_rpl_masks.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_masks.py)|
|Phase 10. Build new Kaggle notebooks only. Never submit from this module.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_notebook.py`|[phase10_rpl_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_notebook.py)|
|report 연구 코드|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_report.py`|[phase10_rpl_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_report.py)|
|reuse 연구 코드|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_reuse.py`|[phase10_rpl_reuse.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_reuse.py)|
|routes 연구 코드|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_routes.py`|[phase10_rpl_routes.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_routes.py)|
|Audit the metadata and small progress files of a user-saved GPU version only.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_saved.py`|[phase10_rpl_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_saved.py)|
|Shared two-rank trainer. Only the user's Kaggle Run All starts this file.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_train.py`|[phase10_rpl_train.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_train.py)|
|Ubuntu. Read-only 9u replay linked to the Phase 10 supervision manifest.|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_viewer.py`|[phase10_rpl_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_viewer.py)|
|vision 연구 코드|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_vision.py`|[phase10_rpl_vision.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_vision.py)|
|9y 재분석|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/baseline.json`|[baseline.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/baseline.json)|
|통 이동 분할|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge.json`|[bridge.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge.json)|
|선택 및 기각|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/choices.csv`|[choices.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/choices.csv)|
|FSM 전이|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/events.csv`|[events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/events.csv)|
|후보 좌표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/poses.csv`|[poses.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/poses.csv)|
|원장 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/receipts.csv`|[receipts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/receipts.csv)|
|재관측 요청|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/requests.csv`|[requests.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/requests.csv)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/run.json)|
|실행 환경|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/runtime.json`|[runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/runtime.json)|
|경로 검사|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/stages.csv`|[stages.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/stages.csv)|
|실행별 판정|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/trials.csv`|[trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/trials.csv)|
|목적지 확인|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/bridge/views.csv`|[views.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/bridge/views.csv)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/check/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/check/run.json)|
|파일·입력 검사|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/check/verified.json`|[verified.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/check/verified.json)|
|상단 판정|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/depth/depth.csv`|[depth.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/depth/depth.csv)|
|상단 판정|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/depth/depth.json`|[depth.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/depth/depth.json)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/depth/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/depth/run.json)|
|실험 집계|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/depth_summary.csv`|[depth_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/depth_summary.csv)|
|시연 분할|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes.json`|[episodes.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes.json)|
|피치 탐색|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/angles.csv`|[angles.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/angles.csv)|
|선택 및 기각|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/choices.csv`|[choices.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/choices.csv)|
|FSM 전이|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/events.csv`|[events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/events.csv)|
|시야 검사|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/looks.csv`|[looks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/looks.csv)|
|후보 좌표|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/poses.csv`|[poses.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/poses.csv)|
|원장 해시|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/receipts.csv`|[receipts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/receipts.csv)|
|재관측 요청|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/requests.csv`|[requests.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/requests.csv)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/run.json)|
|실행 환경|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/runtime.json`|[runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/runtime.json)|
|경로 검사|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/stages.csv`|[stages.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/stages.csv)|
|실행별 판정|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/trials.csv`|[trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/trials.csv)|
|목적지 확인|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/episodes/views.csv`|[views.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/episodes/views.csv)|
|좌표 융합|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/fusion/fusion.csv`|[fusion.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/fusion/fusion.csv)|
|좌표 융합|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/fusion/fusion.json`|[fusion.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/fusion/fusion.json)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/fusion/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/fusion/run.json)|
|실험 집계|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/fusion_summary.csv`|[fusion_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/fusion_summary.csv)|
|정적 장면과 뷰|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/masks.json`|[masks.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/masks.json)|
|정적 장면과 뷰|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/masks/masks.csv`|[masks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/masks/masks.csv)|
|분할 저장량|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/masks/masks_info.json`|[masks_info.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/masks/masks_info.json)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/masks/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/masks/run.json)|
|쌍별 시연 비교|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/paired.csv`|[paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/paired.csv)|
|경로 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/paths/paths.csv`|[paths.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/paths/paths.csv)|
|경로 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/paths/paths.json`|[paths.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/paths/paths.json)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/paths/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/paths/run.json)|
|검출기 오분류|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/prior_detectors.csv`|[prior_detectors.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/prior_detectors.csv)|
|재계획 대응|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/prior_pairs.csv`|[prior_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/prior_pairs.csv)|
|9y 단계 집계|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/prior_stages.csv`|[prior_stages.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/prior_stages.csv)|
|21개 거부|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/prior_stops.csv`|[prior_stops.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/prior_stops.csv)|
|전이 대조|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/reuse/reuse.json`|[reuse.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/reuse/reuse.json)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/reuse/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/reuse/run.json)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/routes/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/routes/run.json)|
|버전과 입력|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/seg/run.json`|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/seg/run.json)|
|신규 요약|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/summary.json`|[summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/summary.json)|
|회귀 테스트|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_rpl.py`|[test_phase10_rpl.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_rpl.py)|
