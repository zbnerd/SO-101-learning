# Phase 10.7·10.8 재현 자료

[연구 보고서](phase10_spatial.md) · [의사 결정](../DECISIONS.md) · [기능별 판정](../CAPABILITY_MATRIX.md)

## 비공개 Kaggle 버전

각 버전의 원격 출력은 `/kaggle/working/` 기준이다. 비공개 센서 원본과 모델은 해당 버전에 보관한다. run.json의 outputs에서 개별 원격 경로를 확인할 수 있다.

- [zo-bank v1](https://www.kaggle.com/code/geekdele/so101-rpl-zo-bank/versions/1) · [원격 파일 2880개](../results/phase10-spatial-v1/zo-bank/run.json)
- [zo-encoder v1](https://www.kaggle.com/code/geekdele/so101-rpl-zo-encoder/versions/1) · [원격 파일 4개](../results/phase10-spatial-v1/zo-encoder/run.json)
- [zo-fit v1](https://www.kaggle.com/code/geekdele/so101-rpl-zo-fit/versions/1) · [원격 파일 24개](../results/phase10-spatial-v1/zo-fit/run.json)
- [zo-probe v1](https://www.kaggle.com/code/geekdele/so101-rpl-zo-probe/versions/1) · [원격 파일 478개](../results/phase10-spatial-v1/zo-probe/run.json)
- [zo-proof v1](https://www.kaggle.com/code/geekdele/so101-rpl-zo-proof/versions/1) · [원격 파일 161개](../results/phase10-spatial-v1/zo-proof/run.json)
- [zo-verify v1](https://www.kaggle.com/code/geekdele/so101-rpl-zo-verify/versions/1) · [원격 파일 4개](../results/phase10-spatial-v1/zo-verify/run.json)
- [T4 준비 v1](https://www.kaggle.com/code/geekdele/so101-rpl-zo-dual/versions/1) · [사용자 실행 v2](https://www.kaggle.com/code/geekdele/so101-rpl-zo-dual/versions/2) · [GPU 파일](../results/phase10-spatial-v1/zo-dual-v2.json)

## 연구 기록과 테스트

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| AGENTS | `/home/rokey/SO101-Robot-Learning/AGENTS.md` | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| CAPABILITY_MATRIX | `/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md` | [CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) |
| DECISIONS | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| DESIGN | `/home/rokey/SO101-Robot-Learning/DESIGN.md` | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| EXPERIMENTS | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| GAP_ANALYSIS | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| PIPELINE | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) |
| RESEARCH_SUMMARY | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |
| phase10_rpl | `/home/rokey/SO101-Robot-Learning/reports/phase10_rpl.md` | [phase10_rpl.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_rpl.md) |
| phase10_spatial | `/home/rokey/SO101-Robot-Learning/reports/phase10_spatial.md` | [phase10_spatial.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_spatial.md) |
| 산출물 색인 | `/home/rokey/SO101-Robot-Learning/reports/phase10_spatial_index.md` | [phase10_spatial_index.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_spatial_index.md) |
| test_phase10_zone | `/home/rokey/SO101-Robot-Learning/tests/test_phase10_zone.py` | [test_phase10_zone.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_zone.py) |

## 실험 소스

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 신규 관측 수집 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_bank.py` | [phase10_zone_bank.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_bank.py) |
| 학습 노트북 빌드 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_book.py` | [phase10_zone_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_book.py) |
| 원격 검증 및 회수 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_collect.py` | [phase10_zone_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_collect.py) |
| 관측 이동의 이중 확인 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_control.py` | [phase10_zone_control.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_control.py) |
| 배정 및 실행본 작성 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_cpu.py` | [phase10_zone_cpu.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_cpu.py) |
| 수동 DDP 훈련 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_dual.py` | [phase10_zone_dual.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_dual.py) |
| DDP 지표 검산 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_dual_report.py` | [phase10_zone_dual_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_dual_report.py) |
| 동결 Diffusion 영상 대조 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_encoder.py` | [phase10_zone_encoder.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_encoder.py) |
| CPU 학습 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_fit.py` | [phase10_zone_fit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_fit.py) |
| 독립 평가 동결 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_freeze.py` | [phase10_zone_freeze.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_freeze.py) |
| 장면 그래프 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_graph.py` | [phase10_zone_graph.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_graph.py) |
| 산출물 색인 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_index.py` | [phase10_zone_index.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_index.py) |
| 폐루프 물리 실행 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_loop.py` | [phase10_zone_loop.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_loop.py) |
| 공간 추정 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_map.py` | [phase10_zone_map.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_map.py) |
| 예측 및 사전 검사 집계 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_models.py` | [phase10_zone_models.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_models.py) |
| 신경망 구조 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_net.py` | [phase10_zone_net.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_net.py) |
| 동일 배치 검정 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_outcomes.py` | [phase10_zone_outcomes.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_outcomes.py) |
| 관측과 운반 재계획 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_policy.py` | [phase10_zone_policy.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_policy.py) |
| DDP 경로 사전 검사 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_recheck.py` | [phase10_zone_recheck.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_recheck.py) |
| 물리 기록 재생 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_replay.py` | [phase10_zone_replay.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_replay.py) |
| 초기 진단 집계 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_report.py` | [phase10_zone_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_report.py) |
| 동일 초기 상태 분기 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_roll.py` | [phase10_zone_roll.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_roll.py) |
| 관측 경유점 학습 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_route.py` | [phase10_zone_route.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_route.py) |
| 우선순위와 대안 탐색 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_search.py` | [phase10_zone_search.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_search.py) |
| 동일 예산 비교 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_sweep.py` | [phase10_zone_sweep.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_sweep.py) |
| DDP 체크포인트 검산 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_verify.py` | [phase10_zone_verify.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_verify.py) |
| 검산 노트북 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_verify_book.py` | [phase10_zone_verify_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_verify_book.py) |
| 후보 비교 Viewer | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_viewer.py` | [phase10_zone_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_viewer.py) |
| 정지 카메라 대조 | `/home/rokey/SO101-Robot-Learning/research/phase10_zone_views.py` | [phase10_zone_views.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_zone_views.py) |

## 그래프

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 학습 및 검증 곡선 | `/home/rokey/SO101-Robot-Learning/figures/phase10/spatial/curves.png` | [curves.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/spatial/curves.png) |
| 수동 DDP 훈련 | `/home/rokey/SO101-Robot-Learning/figures/phase10/spatial/dual.png` | [dual.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/spatial/dual.png) |
| 승인 및 확인 예측 | `/home/rokey/SO101-Robot-Learning/figures/phase10/spatial/forecast.png` | [forecast.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/spatial/forecast.png) |
| 출발 검사 | `/home/rokey/SO101-Robot-Learning/figures/phase10/spatial/initial.png` | [initial.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/spatial/initial.png) |
| 폐루프 도달 건수 | `/home/rokey/SO101-Robot-Learning/figures/phase10/spatial/zo-proof_loop.png` | [zo-proof_loop.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/spatial/zo-proof_loop.png) |

## 실험 배정

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 설정 및 배정 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-bank.json` | [zo-bank.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-bank.json) |
| 설정 및 배정 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-dev.json` | [zo-dev.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-dev.json) |
| 수동 GPU 저장본 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-dual-v2.json` | [zo-dual-v2.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-dual-v2.json) |
| 수동 GPU 저장본 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-dual.json` | [zo-dual.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-dual.json) |
| 설정 및 배정 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-probe.json` | [zo-probe.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-probe.json) |
| 설정 및 배정 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof.json` | [zo-proof.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof.json) |
| 설정 및 배정 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-recheck.json` | [zo-recheck.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-recheck.json) |

## analysis

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 생성 후보 오차 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/ddp_candidates.csv` | [ddp_candidates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/ddp_candidates.csv) |
| 학습 기록 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/ddp_training.csv` | [ddp_training.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/ddp_training.csv) |
| 수동 DDP 훈련 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/dual.json` | [dual.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/dual.json) |
| 점유 셀 분류 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/grid.csv` | [grid.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/grid.csv) |
| 손실 검산 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/loss.csv` | [loss.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/loss.csv) |
| 예측 및 사전 검사 집계 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/models.json` | [models.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/models.json) |
| zo-bank | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-bank.json` | [zo-bank.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-bank.json) |
| 거부 지점 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-bank_cases.csv` | [zo-bank_cases.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-bank_cases.csv) |
| 출발과 경로 검사 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-bank_gate.csv` | [zo-bank_gate.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-bank_gate.csv) |
| 공간 지표 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-bank_occupancy.csv` | [zo-bank_occupancy.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-bank_occupancy.csv) |
| 장면 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-bank_scenes.csv` | [zo-bank_scenes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-bank_scenes.csv) |
| zo-probe | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-probe.json` | [zo-probe.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-probe.json) |
| 거부 지점 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-probe_cases.csv` | [zo-probe_cases.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-probe_cases.csv) |
| 출발과 경로 검사 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-probe_gate.csv` | [zo-probe_gate.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-probe_gate.csv) |
| 공간 지표 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-probe_occupancy.csv` | [zo-probe_occupancy.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-probe_occupancy.csv) |
| 장면 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-probe_scenes.csv` | [zo-probe_scenes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-probe_scenes.csv) |
| 시드별 전환 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-proof_changes.csv` | [zo-proof_changes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-proof_changes.csv) |
| 실패 분포 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-proof_failures.csv` | [zo-proof_failures.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-proof_failures.csv) |
| 단계별 집계 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-proof_metrics.csv` | [zo-proof_metrics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-proof_metrics.csv) |
| 동일 배치 검정 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-proof_outcomes.json` | [zo-proof_outcomes.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-proof_outcomes.json) |
| 대응 검정 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/analysis/zo-proof_paired.csv` | [zo-proof_paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/analysis/zo-proof_paired.csv) |

## zo-bank

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 선택 및 거부 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-bank/choices.csv` | [choices.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-bank/choices.csv) |
| 공간 추정 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-bank/maps.csv` | [maps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-bank/maps.csv) |
| 원격 파일 목록과 검증 해시 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-bank/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-bank/run.json) |
| 실행 환경 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-bank/runtime.json` | [runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-bank/runtime.json) |
| 장면 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-bank/scenes.csv` | [scenes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-bank/scenes.csv) |
| 정지 관측 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-bank/stations.csv` | [stations.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-bank/stations.csv) |

## zo-encoder

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 학습 및 검증 곡선 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-encoder/curves.csv` | [curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-encoder/curves.csv) |
| 분류 지표 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-encoder/quality.csv` | [quality.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-encoder/quality.csv) |
| 원격 파일 목록과 검증 해시 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-encoder/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-encoder/run.json) |
| 실행 환경 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-encoder/runtime.json` | [runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-encoder/runtime.json) |

## zo-fit

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 학습 및 검증 곡선 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-fit/curves.csv` | [curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-fit/curves.csv) |
| 표시용 요약 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-fit/display.csv` | [display.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-fit/display.csv) |
| 승인 및 확인 예측 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-fit/forecast.csv` | [forecast.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-fit/forecast.csv) |
| 점유 셀 분류 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-fit/grid.csv` | [grid.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-fit/grid.csv) |
| 분류 지표 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-fit/quality.csv` | [quality.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-fit/quality.csv) |
| 원격 파일 목록과 검증 해시 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-fit/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-fit/run.json) |
| 실행 환경 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-fit/runtime.json` | [runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-fit/runtime.json) |

## zo-probe

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 선택 및 거부 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-probe/choices.csv` | [choices.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-probe/choices.csv) |
| 공간 추정 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-probe/maps.csv` | [maps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-probe/maps.csv) |
| 원격 파일 목록과 검증 해시 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-probe/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-probe/run.json) |
| 실행 환경 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-probe/runtime.json` | [runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-probe/runtime.json) |
| 장면 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-probe/scenes.csv` | [scenes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-probe/scenes.csv) |

## zo-proof

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 자세 후보 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/angles.csv` | [angles.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/angles.csv) |
| 선택 및 거부 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/choices.csv` | [choices.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/choices.csv) |
| FSM 전이 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/events.csv` | [events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/events.csv) |
| 이동 시도 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/looks.csv` | [looks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/looks.csv) |
| T5 계획 위치 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/poses.csv` | [poses.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/poses.csv) |
| 물리 표본과 보관 해시 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/receipts.csv` | [receipts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/receipts.csv) |
| 인식과 계획 요청 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/requests.csv` | [requests.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/requests.csv) |
| 원격 파일 목록과 검증 해시 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/run.json) |
| 실행 환경 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/runtime.json` | [runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/runtime.json) |
| 위험 대조 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/safety.csv` | [safety.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/safety.csv) |
| 우선순위와 대안 탐색 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/search.csv` | [search.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/search.csv) |
| 전체 종료 기록 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/trials.csv) |
| 시점 이력 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-proof/views.csv` | [views.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-proof/views.csv) |

## zo-verify

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 학습 및 검증 곡선 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-verify/curves.csv` | [curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-verify/curves.csv) |
| 원격 파일 목록과 검증 해시 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-verify/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-verify/run.json) |
| 실행 환경 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-verify/runtime.json` | [runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-verify/runtime.json) |
| 대안 오차 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-verify/scores.csv` | [scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-verify/scores.csv) |
| 체크포인트 해시 | `/home/rokey/SO101-Robot-Learning/results/phase10-spatial-v1/zo-verify/snapshots.csv` | [snapshots.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-spatial-v1/zo-verify/snapshots.csv) |
