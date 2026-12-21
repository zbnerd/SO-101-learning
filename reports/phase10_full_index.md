# 실물 전수 연구 산출물 색인

[연구 결과·방법과 실행 순서](phase10_full.md) · 2026-12-21 · [저장소](https://github.com/zbnerd/SO-101-learning/tree/main)

## 비공개 Kaggle 저장 위치

각 파일명은 표의 물리 경로에 상대적이다. CPU는 확인한 Output이며 GPU는 사용자 실행 후 예상 경로다.

|실험|등록 버전|상태|경로와 파일명|
|---|---|---|---|
|실물 RGB 전수 검사|[census v1](https://www.kaggle.com/code/geekdele/so101-rpl-census/versions/1)|CPU 완료|`/kaggle/working/` census.json, blocks.csv, full_flags.npy|
|실물 검토 영상과 교사 비교|[consensus v1](https://www.kaggle.com/code/geekdele/so101-rpl-consensus/versions/1)|CPU 완료|`/kaggle/working/` quality.json, panels.csv|
|관절 및 행동 구간과 전이 검사|[command-bank v1](https://www.kaggle.com/code/geekdele/so101-rpl-command-bank/versions/1)|CPU 완료|`/kaggle/working/` commands.json, train_commands.npz, validation_commands.npz, train_normalization.npz|
|목적지 분할 로더|[full-check v1](https://www.kaggle.com/code/geekdele/so101-rpl-full-check/versions/1)|CPU 완료|`/kaggle/working/` verified.json, rpl_full_real/labels/|
|명령 정책 로더|[action-check v1](https://www.kaggle.com/code/geekdele/so101-rpl-action-check/versions/1)|CPU 완료|`/kaggle/working/` actions.json|
|수동 라벨 생성·YOLO|[full-real v1](https://www.kaggle.com/code/geekdele/so101-rpl-full-real/versions/1)|[GPU 실행 대기](https://www.kaggle.com/code/geekdele/so101-rpl-full-real/edit)|`/kaggle/working/` rpl_full_real/|
|수동 4종 정책|[actions-real v1](https://www.kaggle.com/code/geekdele/so101-rpl-actions-real/versions/1)|[GPU 실행 대기](https://www.kaggle.com/code/geekdele/so101-rpl-actions-real/edit)|`/kaggle/working/` rpl_actions_real/|

Full-Real에서 생성할 파일은 labels/pseudo-NNN.npz와 .json, inventory.json, progress.json, history.jsonl, label.log, train.log, resume-0.pt, resume-1.pt, best.pt, final.pt다. Actions-Real은 progress.json, history.jsonl, train.log, 두 개의 resume 파일과 bc-final.pt, goal_bc-final.pt, act-final.pt, diffusion-final.pt를 저장한다. 기존 원본 영상, 프레임별 인덱스, 검수 키와 가중치는 이 저장소에 두지 않는다.

## 로컬과 GitHub

|용도|파일|절대 경로|
|---|---|---|
|연구 문서|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|
|연구 문서|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|
|연구 문서|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|
|연구 문서|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|
|연구 문서|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|
|연구 문서|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|
|연구 문서|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|
|연구 문서|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|
|전수 입력 비교|[full_scan.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/full_scan.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/full_scan.png`|
|연구 문서|[phase10_full.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_full.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_full.md`|
|연구 문서|[phase10_full_index.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_full_index.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_full_index.md`|
|연구 문서|[phase10_rpl.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md`|
|연구 문서|[phase10_sim2real.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_sim2real.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_sim2real.md`|
|연구 문서|[phase10_sim2real_v2.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_sim2real_v2.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_sim2real_v2.md`|
|명령 입력 검사|[phase10_action_check.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_action_check.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_action_check.py`|
|시각 정합과 배치|[phase10_action_data.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_action_data.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_action_data.py`|
|네 정책의 손실과 추론|[phase10_action_models.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_action_models.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_action_models.py`|
|행동 진행 화면|[phase10_action_progress.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_action_progress.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_action_progress.py`|
|행동 DDP 학습|[phase10_action_train.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_action_train.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_action_train.py`|
|라벨 인덱스와 배치|[phase10_full_batches.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_batches.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_batches.py`|
|노트북 생성|[phase10_full_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_book.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_book.py`|
|캐시 읽기|[phase10_full_cache.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_cache.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_cache.py`|
|실물 분할 입력 검사|[phase10_full_check.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_check.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_check.py`|
|명령 창과 전이 호환성|[phase10_full_commands.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_commands.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_commands.py`|
|교사 추론과 저장|[phase10_full_label.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_label.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_label.py`|
|라벨·학습 진행 화면|[phase10_full_progress.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_progress.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_progress.py`|
|비율 맞춤과 대응 평가|[phase10_full_protocol.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_protocol.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_protocol.py`|
|교사 비교|[phase10_full_quality.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_quality.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_quality.py`|
|저장 슬롯과 가중치 대조|[phase10_full_receipt.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_receipt.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_receipt.py`|
|블라인드 검수 추출|[phase10_full_review.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_review.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_review.py`|
|원격 통계와 학습 곡선|[phase10_full_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_saved.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_saved.py`|
|RGB 전수 검사|[phase10_full_scan.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_scan.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_scan.py`|
|비용과 그래프|[phase10_full_summary.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_summary.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_summary.py`|
|교사와 시간 추적|[phase10_full_teacher.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_teacher.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_teacher.py`|
|목적지 DDP 학습|[phase10_full_train.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_train.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_train.py`|
|합성·시각 무작위화|[phase10_mix_bank.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_mix_bank.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_mix_bank.py`|
|등록본 대조|[phase10_rpl_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_collect.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_collect.py`|
|합성 실험 구성|[phase10_rpl_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_notebook.py`|
|기존 MuJoCo 재생|[phase10_rpl_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_viewer.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_viewer.py`|
|action-check · 집계 원장|[actions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/action-check/actions.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/action-check/actions.json`|
|action-check · 실행 서명|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/action-check/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/action-check/run.json`|
|actions-real · 실행 서명|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/actions-real/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/actions-real/run.json`|
|census · 집계 원장|[blocks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/census/blocks.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/census/blocks.csv`|
|census · 집계 원장|[census.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/census/census.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/census/census.json`|
|census · 실행 서명|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/census/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/census/run.json`|
|command-bank · 집계 원장|[commands.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/command-bank/commands.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/command-bank/commands.json`|
|command-bank · 실행 서명|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/command-bank/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/command-bank/run.json`|
|consensus · 집계 원장|[panels.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/consensus/panels.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/consensus/panels.csv`|
|consensus · 집계 원장|[quality.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/consensus/quality.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/consensus/quality.json`|
|consensus · 실행 서명|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/consensus/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/consensus/run.json`|
|full-check · 실행 서명|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-check/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-check/run.json`|
|full-check · 집계 원장|[verified.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-check/verified.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-check/verified.json`|
|full-real · 실행 서명|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-real/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-real/run.json`|
|full-scale · 집계 원장|[action_estimates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-scale/action_estimates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-scale/action_estimates.csv`|
|full-scale · 집계 원장|[cost.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-scale/cost.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-scale/cost.json`|
|full-scale · 집계 원장|[estimates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-scale/estimates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-scale/estimates.csv`|
|full-scale · 집계 원장|[readiness.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-scale/readiness.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-scale/readiness.json`|
|신규 합성 배치 배정|[mix-bank.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-bank.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-bank.json`|
|단위·회귀 검사|[test_phase10_full.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_full.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_full.py`|
