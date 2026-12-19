# 9o·9r·10 산출물과 실행본 색인

[통합 결론](phase10_reinforcement_learning.md) · [재현 명령](phase10_reproduce.md) · [재생 방법](phase10_viewer.md) · [시작 커밋](https://github.com/zbnerd/SO-101-learning/commit/3df8713f5a5c901e3af1e3c152881d2e7feb7955)

## 비공개 Kaggle

각 출력은 해당 버전의 `/kaggle/working/` 아래에 있다. 원본 600Hz 명령, 모델과 큰 중간 파일은 그곳에 보존한다. GPU v1은 코드만 저장했다. 통합 실행의 `dev_*`와 `*_progress*.csv`는 개발 및 진행 기록이다. `events.csv`, `plans.csv`, `readings.csv`는 각 실행의 상태·계획·관측이다. `replay.zip`은 재생용 기록이며 `full.zip`은 원본이다. 계정 권한이 필요하다.

|실행본|내용|출력 파일|
|---|---|---|
|[09-fleet v1](https://www.kaggle.com/code/geekdele/so101-phase09-fleet/versions/1)|17종·지정·음성대조 240건|`trials.csv, tracks.csv, proposals.csv, fleet.json, fleet_<seed>.npz`|
|[09-fleet v2](https://www.kaggle.com/code/geekdele/so101-phase09-fleet/versions/2)|상면·개방 보완 30건|`trials.csv, tracks.csv, proposals.csv, fleet.json, fleet.zip`|
|[09-fleet v3](https://www.kaggle.com/code/geekdele/so101-phase09-fleet/versions/3)|단독·지정·회귀·두 물체 745건|`trials.csv, tracks.csv, proposals.csv, fleet.json, fleet.zip`|
|[09-fleet v4](https://www.kaggle.com/code/geekdele/so101-phase09-fleet/versions/4)|동일 장면 거리·접촉 진단 11건|`clearance.csv, counterpart.csv, offending_contact.csv, clearance.json`|
|[09-adapt-pilot v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/1)|5개 합성 시연·실물 초기화 비교|`pilot.json, pilot.csv, curve.csv, trials.csv, steps.csv, replay.zip, diffusion_mix.pt`|
|[09-adapt-pilot v2](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/2)|BC 시연 규모와 Diffusion 분리 대조, 집게 위임 비교|`prefix.json, prefix.csv, factor.json, factor_trials.csv, factor_replay.zip, freeze.json, trials.csv, replay.zip, full.zip`|
|[09-adapt-pilot v3](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/3)|5개·17개 시연 대조, 동일 집게 상태의 고전 기준과 17개 비교|`matched_training.json, matched_scores.csv, matched_dev.csv, matched_freeze.json, matched_new.csv, matched_replay.zip, matched_full.zip, full_17.pt`|
|[09-adapt-pilot v4](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/4)|5개 미세조정 및 혼합 재현·같은 24개 장면|`matched_repeat_training.json, matched_repeat_dev.csv, matched_repeat_freeze.json, matched_repeat_new.csv, matched_repeat_replay.zip, matched_repeat_full.zip`|
|[09-adapt-pilot v5](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/5)|학습 시드 47·53의 개발 대조|`matched_seeds_training.json, matched_seeds_dev.csv, matched_seeds_scores.csv, matched_seeds_replay.zip, matched_seeds_full.zip`|
|[09-adapt-gpu v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-gpu/versions/1)|T4 두 장 코드만 저장, 미실행|`출력 없음. 실행 후 adapt_gpu.json 확인`|
|[10-observation v1](https://www.kaggle.com/code/geekdele/so101-phase10-observation/versions/1)|환경 API와 처리량|`api.json, benchmarks.csv, timings.csv`|
|[10-observation v2](https://www.kaggle.com/code/geekdele/so101-phase10-observation/versions/2)|관측 PPO|`options.csv, learning.csv, decisions.csv, selection.json, active.pt`|
|[10-observation v3](https://www.kaggle.com/code/geekdele/so101-phase10-observation/versions/3)|관측·운반 전략과 9r 전이|`routing_trials.csv, routing_probes.csv, routing.npy, active.pt, freeze.json, trials.csv, replay.zip, full.zip`|
|[10-observation v4](https://www.kaggle.com/code/geekdele/so101-phase10-observation/versions/4)|고정 규칙·추가 확인·모방 결합·잔차|`midpoint_trials.csv, active.pt, freeze.json, trials.csv, replay.zip, full.zip`|
|[10-reference v1](https://www.kaggle.com/code/geekdele/so101-phase10-reference/versions/1)|공통 기준선·회귀|`freeze.json, trials.csv, plans.csv, replay.zip, full.zip`|
|[10-reference v2](https://www.kaggle.com/code/geekdele/so101-phase10-reference/versions/2)|과거 공통 실패의 원인 대조|`freeze.json, trials.csv, plans.csv, replay.zip, full.zip`|
|[10-residual v1](https://www.kaggle.com/code/geekdele/so101-phase10-residual/versions/1)|잔차 훈련·초기 정지 시험|`train.csv, updates.csv, validation.csv, fault.csv, trials.csv, freeze.json, R.pt, W.pt, proposals.zip, replay.zip, full.zip`|
|[10-residual v2](https://www.kaggle.com/code/geekdele/so101-phase10-residual/versions/2)|가중치 재현과 독립 외란 대조|`train.csv, fault.csv, fault_events.csv, residual_gate.json, residual.pt, replay.zip, full.zip`|
|[10-residual v3](https://www.kaggle.com/code/geekdele/so101-phase10-residual/versions/3)|PPO 원본 대조와 SAC 개발|`sac_protocol.json, sac_train.csv, sac_updates.csv, sac_validation.csv, S.pt, residual.pt, residual_gate.json`|

## 경로와 용도

링크는 기존 저장소 main을 가리킨다. 버전별 원본 지문, 시드와 저장 경로는 실행 정보 파일을 함께 확인한다.

### 운영과 설계

|연구 및 용도|GitHub|Ubuntu 절대 경로|
|---|---|---|
|파일 보존 범위|[.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|`/home/rokey/SO101-Robot-Learning/.gitignore`|
|실험 순서 및 허용 범위|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|
|기능별 상태|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|
|채택 근거|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|
|제어 구조|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|
|실행 이력|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|
|남은 검증|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|
|의사결정 단계|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|
|주요 결과 및 실행|[README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md)|`/home/rokey/SO101-Robot-Learning/README.md`|
|진행 요약|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|

### 연구 보고서

|연구 및 용도|GitHub|Ubuntu 절대 경로|
|---|---|---|
|9r-c·d · 실물 학습이 시뮬레이션 집게 제어에 도움이 되는가|[phase09_adapt.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_adapt.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_adapt.md`|
|9r-e · 합성 시연 수와 갱신 예산|[phase09_adapt_efficiency.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_adapt_efficiency.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_adapt_efficiency.md`|
|9r-d·e 후속 · 합성 시연 5개와 17개의 실제 집게 위임|[phase09_adapt_matched.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_adapt_matched.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_adapt_matched.md`|
|Phase 9o · 큐브, 원통, 직육면체를 각각 집고 통에 넣기|[phase09_fleet.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_fleet.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_fleet.md`|
|Phase 9o · 실험 경로와 재현|[phase09_fleet_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_fleet_files.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_fleet_files.md`|
|Phase 9o · 여러 물체에서 지정한 하나를 선택하고 남은 장면을 재확인하기|[phase09_fleet_sequence.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_fleet_sequence.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_fleet_sequence.md`|
|Phase 10 · 쉬운 관측부터 시작하면 달라질까|[phase10_curriculum.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_curriculum.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_curriculum.md`|
|Phase 10a · 관측 복구의 학습 단위와 비용|[phase10_environment.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_environment.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_environment.md`|
|저장 경로와 버전별 출력|[phase10_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_files.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_files.md`|
|Phase 10 · 과거에 일곱 제어기가 모두 실패한 73개 배치|[phase10_generalization.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_generalization.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_generalization.md`|
|Phase 10 · 반복 행동과 보상 악용 검사|[phase10_hacking.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_hacking.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_hacking.md`|
|Phase 10c · 재확인 후 운반 경로의 검사 순서 선택|[phase10_motion.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_motion.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_motion.md`|
|10b · 팔을 움직일지 카메라를 바꿀지 학습할 수 있을까|[phase10_ppo.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_ppo.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_ppo.md`|
|Phase 10c·g·h · 비교군과 데이터 경계|[phase10_protocol.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_protocol.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_protocol.md`|
|Phase 10 · 강화학습이 기존 실패를 얼마나 줄였나|[phase10_reinforcement_learning.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_reinforcement_learning.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_reinforcement_learning.md`|
|9o·9r·10 · 실행 근거와 재현|[phase10_reproduce.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_reproduce.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_reproduce.md`|
|Phase 10d · 하강과 집게 폐쇄의 연속 잔차 PPO|[phase10_residual.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_residual.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_residual.md`|
|Phase 10f · 제한된 잔차 정책을 사용할 때의 외란과 위험 정지|[phase10_residual_fault.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_residual_fault.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_residual_fault.md`|
|Phase 10d 후속 · 같은 하강과 조임에서 PPO와 SAC 비교|[phase10_residual_sac.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_residual_sac.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_residual_sac.md`|
|Phase 10f · 실제 위험 조건에 도달했는지 구분한 독립 정지 검증|[phase10_residual_verify.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_residual_verify.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_residual_verify.md`|
|Phase 10 · 보상 설계와 가중치 비교|[phase10_reward.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_reward.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_reward.md`|
|Ubuntu에서 9o·9r·10 비교 기록 재생|[phase10_viewer.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_viewer.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_viewer.md`|

### 소스와 설정

|연구 및 용도|GitHub|Ubuntu 절대 경로|
|---|---|---|
|전이 모델 구성|[phase09_adapt.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt.py`|
|버전과 재생 지문 대조|[phase09_adapt_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_archive.py`|
|분할·노출량 설계|[phase09_adapt_design.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_design.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_design.py`|
|학습 후 집게 위임 시험 준비|[phase09_adapt_dose.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_dose.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_dose.py`|
|시연 수 비교|[phase09_adapt_efficiency.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_efficiency.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_efficiency.py`|
|출력 검증|[phase09_adapt_eligibility.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_eligibility.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_eligibility.py`|
|초기화와 혼합 분리|[phase09_adapt_factor.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_factor.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_factor.py`|
|수동 T4 학습|[phase09_adapt_gpu.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_gpu.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_gpu.py`|
|동일 예산의 집게 전이 비교|[phase09_adapt_matched.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_matched.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_matched.py`|
|버전과 재생 지문 대조|[phase09_adapt_matched_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_matched_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_matched_archive.py`|
|실행 허가 판정|[phase09_adapt_matched_gate.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_matched_gate.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_matched_gate.py`|
|비공개 실행본 생성|[phase09_adapt_matched_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_matched_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_matched_notebook.py`|
|시연 5개 학습 재현|[phase09_adapt_matched_repeat.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_matched_repeat.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_matched_repeat.py`|
|학습 시드별 통합 진단|[phase09_adapt_matched_repeats.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_matched_repeats.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_matched_repeats.py`|
|5개 시연 재현 승인|[phase09_adapt_matched_replica.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_matched_replica.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_matched_replica.py`|
|통계와 그래프|[phase09_adapt_matched_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_matched_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_matched_report.py`|
|학습 시드 추가 대조|[phase09_adapt_matched_seeds.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_matched_seeds.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_matched_seeds.py`|
|비공개 실행본 생성|[phase09_adapt_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_notebook.py`|
|중첩 시연|[phase09_adapt_prefix.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_prefix.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_prefix.py`|
|이벤트 분석|[phase09_adapt_probe.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_probe.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_probe.py`|
|통계와 그래프|[phase09_adapt_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_report.py`|
|폐루프 집게 위임|[phase09_adapt_roll.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_roll.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_roll.py`|
|후보 선택|[phase09_adapt_selection.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_selection.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_selection.py`|
|물체별 실험|[phase09_fleet.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_fleet.py`|
|원통 후퇴 간격|[phase09_fleet_clearance.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_clearance.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_fleet_clearance.py`|
|비공개 실행본 생성|[phase09_fleet_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_fleet_notebook.py`|
|물체별 안착|[phase09_fleet_place.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_place.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_fleet_place.py`|
|행동 후보와 권한 검사|[phase09_fleet_policy.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_policy.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_fleet_policy.py`|
|실험 배정|[phase09_fleet_protocol.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_protocol.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_fleet_protocol.py`|
|통계와 그래프|[phase09_fleet_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_fleet_report.py`|
|복수 물체|[phase09_fleet_sequence.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_sequence.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_fleet_sequence.py`|
|Ubuntu 재생|[phase09_fleet_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_fleet_viewer.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_fleet_viewer.py`|
|버전과 재생 지문 대조|[phase10_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_archive.py`|
|840회 재검산|[phase10_baseline.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_baseline.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_baseline.py`|
|분리 처리량 측정|[phase10_bench.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_bench.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_bench.py`|
|통합 비교|[phase10_comparison.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_comparison.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_comparison.py`|
|실행 시각 대조|[phase10_costs.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_costs.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_costs.py`|
|효과 분해|[phase10_diagnostics.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_diagnostics.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_diagnostics.py`|
|Gymnasium 관측 환경|[phase10_env.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_env.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_env.py`|
|비공개 실행본 생성|[phase10_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_notebook.py`|
|시점 선택과 운반 우선순위|[phase10_policy.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_policy.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_policy.py`|
|관측 PPO 및 밴딧|[phase10_ppo.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_ppo.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_ppo.py`|
|기존 평가 장면·결과 지문|[phase10_regression.json](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_regression.json)|`/home/rokey/SO101-Robot-Learning/research/phase10_regression.json`|
|통계와 그래프|[phase10_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_report.py`|
|제한된 잔차 PPO|[phase10_residual.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual.py`|
|버전과 재생 지문 대조|[phase10_residual_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_archive.py`|
|외란에 도달했는지 확인|[phase10_residual_exposure.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_exposure.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_exposure.py`|
|비공개 실행본 생성|[phase10_residual_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_notebook.py`|
|동일 학습 재현|[phase10_residual_recheck.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_recheck.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_recheck.py`|
|통계와 그래프|[phase10_residual_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_report.py`|
|실행 정보|[phase10_residual_run.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_run.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_run.py`|
|연속 잔차 SAC|[phase10_residual_sac.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_sac.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_sac.py`|
|버전과 재생 지문 대조|[phase10_residual_sac_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_sac_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_sac_archive.py`|
|비공개 실행본 생성|[phase10_residual_sac_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_sac_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_sac_notebook.py`|
|통계와 그래프|[phase10_residual_sac_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_sac_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_sac_report.py`|
|관측과 보정량 범위|[phase10_residual_spec.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_spec.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_spec.py`|
|버전과 재생 지문 대조|[phase10_residual_verify_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_verify_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_verify_archive.py`|
|비공개 실행본 생성|[phase10_residual_verify_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_verify_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_verify_notebook.py`|
|통계와 그래프|[phase10_residual_verify_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_residual_verify_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_residual_verify_report.py`|
|점수 원장과 가중치|[phase10_reward.json](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_reward.json)|`/home/rokey/SO101-Robot-Learning/research/phase10_reward.json`|
|점수 원장과 가중치|[phase10_reward.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_reward.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_reward.py`|
|다중 대상 점수 검산|[phase10_sequence_score.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_sequence_score.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_sequence_score.py`|
|개발 검증 후 독립 평가|[phase10_test.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_test.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_test.py`|
|Ubuntu 재생|[phase10_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_viewer.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_viewer.py`|

### 자동 검증

|연구 및 용도|GitHub|Ubuntu 절대 경로|
|---|---|---|
|phase09_adapt 자동 검증|[test_phase09_adapt.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_adapt.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_adapt.py`|
|phase09_adapt_matched 자동 검증|[test_phase09_adapt_matched.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_adapt_matched.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_adapt_matched.py`|
|phase09_fleet 자동 검증|[test_phase09_fleet.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_fleet.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_fleet.py`|
|phase10_control 자동 검증|[test_phase10_control.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_control.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_control.py`|
|phase10_observation 자동 검증|[test_phase10_observation.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_observation.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_observation.py`|
|phase10_residual 자동 검증|[test_phase10_residual.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_residual.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_residual.py`|
|phase10_residual_exposure 자동 검증|[test_phase10_residual_exposure.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_residual_exposure.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_residual_exposure.py`|
|phase10_residual_sac 자동 검증|[test_phase10_residual_sac.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_residual_sac.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_residual_sac.py`|
|phase10_reward 자동 검증|[test_phase10_reward.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_reward.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_reward.py`|
|phase10_sequence_score 자동 검증|[test_phase10_sequence_score.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_sequence_score.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_sequence_score.py`|

### 그래프와 기록

|연구 및 용도|GitHub|Ubuntu 절대 경로|
|---|---|---|
|adapt · 이벤트 혼동행렬|[confusion.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/confusion.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/confusion.png`|
|adapt · 시연 수 비교|[efficiency.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/efficiency.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/efficiency.png`|
|adapt · 초기화와 혼합 분리|[factor.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/factor.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/factor.png`|
|adapt · 30Hz 물리 기록 재생|[factor_replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/factor_replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/factor_replay.zip`|
|adapt · 제어 인계|[handoff.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/handoff.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/handoff.png`|
|adapt · 동일 예산의 집게 전이 비교|[matched.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/matched.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/matched.png`|
|adapt · 30Hz 물리 기록 재생|[matched_repeat_replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/matched_repeat_replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/matched_repeat_replay.zip`|
|adapt · 30Hz 물리 기록 재생|[matched_replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/matched_replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/matched_replay.zip`|
|adapt · 학습 시드 추가 대조|[matched_seeds.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/matched_seeds.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/matched_seeds.png`|
|adapt · 30Hz 물리 기록 재생|[matched_seeds_replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/matched_seeds_replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/matched_seeds_replay.zip`|
|adapt · 훈련 조건|[matched_training.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/matched_training.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/matched_training.png`|
|adapt · 소규모 비교|[pilot.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/pilot.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/pilot.png`|
|adapt · 30Hz 물리 기록 재생|[replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/adapt/replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/adapt/replay.zip`|
|fleet · 원통 후퇴 간격|[clearance.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/clearance.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/clearance.png`|
|fleet · 단계별 기회|[funnel.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/funnel.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/funnel.png`|
|fleet · 조작 경로와 접촉|[motion.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/motion.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/motion.png`|
|fleet · 두 물체 첫 HOME 후 하중|[occupied.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/occupied.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/occupied.png`|
|fleet · 대응 비교|[paired.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/paired.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/paired.png`|
|fleet · 30Hz 물리 기록 재생|[replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/replay.zip`|
|fleet · 후보 선택|[selection.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/fleet/selection.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/fleet/selection.png`|
|control · 30Hz 물리 기록 재생|[attribution0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/attribution0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/attribution0.zip`|
|control · 대응 비교|[changes.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/changes.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/changes.png`|
|control · 30Hz 물리 기록 재생|[decisions0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/decisions0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/decisions0.zip`|
|control · 30Hz 물리 기록 재생|[decisions1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/decisions1.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/decisions1.zip`|
|control · 30Hz 물리 기록 재생|[decisions2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/decisions2.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/decisions2.zip`|
|control · 30Hz 물리 기록 재생|[decisions3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/decisions3.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/decisions3.zip`|
|control · 30Hz 물리 기록 재생|[decisions4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/decisions4.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/decisions4.zip`|
|control · 실패 분포|[failures.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/failures.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/failures.png`|
|control · 30Hz 물리 기록 재생|[hybrid0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/hybrid0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/hybrid0.zip`|
|control · 30Hz 물리 기록 재생|[hybrid1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/hybrid1.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/hybrid1.zip`|
|control · 30Hz 물리 기록 재생|[hybrid2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/hybrid2.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/hybrid2.zip`|
|control · 30Hz 물리 기록 재생|[hybrid3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/hybrid3.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/hybrid3.zip`|
|control · 30Hz 물리 기록 재생|[hybrid4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/hybrid4.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/hybrid4.zip`|
|control · 30Hz 물리 기록 재생|[hybrid5.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/hybrid5.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/hybrid5.zip`|
|control · 30Hz 물리 기록 재생|[imitation0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/imitation0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/imitation0.zip`|
|control · 30Hz 물리 기록 재생|[imitation1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/imitation1.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/imitation1.zip`|
|control · 비용 기여도|[penalty.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/penalty.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/penalty.png`|
|control · 과거 실패의 복구|[recovery.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/recovery.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/recovery.png`|
|control · 30Hz 물리 기록 재생|[reference0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/reference0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/reference0.zip`|
|control · 30Hz 물리 기록 재생|[reference1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/reference1.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/reference1.zip`|
|control · 30Hz 물리 기록 재생|[reference2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/reference2.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/reference2.zip`|
|control · 30Hz 물리 기록 재생|[reference3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/reference3.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/reference3.zip`|
|control · 30Hz 물리 기록 재생|[reference4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/reference4.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/reference4.zip`|
|control · 30Hz 물리 기록 재생|[reference5.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/reference5.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/reference5.zip`|
|control · 누적 보상|[returns.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/returns.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/returns.png`|
|control · 53의 운반 시간 대조|[seed53.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/seed53.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/seed53.png`|
|control · 단계별 성적|[stages.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/stages.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/stages.png`|
|control · 완료율|[success.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/success.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/success.png`|
|control · 공간별 완료|[workspace.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/control/workspace.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/control/workspace.png`|
|observation · 관측 행동 선택|[choices.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/observation/choices.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/observation/choices.png`|
|observation · 학습 추이|[learning.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/observation/learning.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/observation/learning.png`|
|observation · 단일 관측 선택의 사후 한계|[opportunity.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/observation/opportunity.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/observation/opportunity.png`|
|residual · 외란 처리|[faults.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/residual/faults.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/residual/faults.png`|
|residual · 대응 비교|[paired.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/residual/paired.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/residual/paired.png`|
|residual · 30Hz 물리 기록 재생|[replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/residual/replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/residual/replay.zip`|
|residual · 훈련 조건|[sac_training.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/residual/sac_training.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/residual/sac_training.png`|
|residual · 학습 기록|[train.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/residual/train.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/residual/train.png`|
|residual · 외란에 도달했는지 확인|[v2_exposure.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/residual/v2_exposure.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/residual/v2_exposure.png`|
|residual · 저마찰 정지|[v2_friction.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/residual/v2_friction.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/residual/v2_friction.png`|

### 측정값과 집계

|연구 및 용도|GitHub|Ubuntu 절대 경로|
|---|---|---|
|phase09-adapt-v1 · 학습 추이|[curve.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/curve.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/curve.csv`|
|phase09-adapt-v1 · 오차 추정|[estimates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/estimates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/estimates.csv`|
|phase09-adapt-v1 · 상태 전이|[events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/events.csv`|
|phase09-adapt-v1 · 초기화와 혼합 분리|[factor.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/factor.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/factor.json`|
|phase09-adapt-v1 · 대응 비교|[factor_changes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/factor_changes.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/factor_changes.csv`|
|phase09-adapt-v1 · 학습 추이|[factor_curve.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/factor_curve.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/factor_curve.csv`|
|phase09-adapt-v1 · 상태 전이|[factor_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/factor_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/factor_events.csv`|
|phase09-adapt-v1 · 이벤트 분석|[factor_probe.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/factor_probe.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/factor_probe.csv`|
|phase09-adapt-v1 · 조건별 집계|[factor_rollup.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/factor_rollup.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/factor_rollup.csv`|
|phase09-adapt-v1 · 시점별 위임|[factor_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/factor_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/factor_steps.csv`|
|phase09-adapt-v1 · 시도별 결과|[factor_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/factor_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/factor_trials.csv`|
|phase09-adapt-v1 · 대응 비교|[handoff_changes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/handoff_changes.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/handoff_changes.csv`|
|phase09-adapt-v1 · 집게 이벤트|[jaw.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/jaw.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/jaw.csv`|
|phase09-adapt-v1 · 훈련·검증 손실|[loss.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/loss.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/loss.csv`|
|phase09-adapt-v1 · 학습 시드별 대조|[matched_by_seed.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_by_seed.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_by_seed.csv`|
|phase09-adapt-v1 · 학습 추이|[matched_curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_curves.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_curves.csv`|
|phase09-adapt-v1 · 개발 배치 기록|[matched_dev.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_dev.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_dev.csv`|
|phase09-adapt-v1 · 상태 전이|[matched_dev_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_dev_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_dev_events.csv`|
|phase09-adapt-v1 · 성공률 및 신뢰구간|[matched_dev_rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_dev_rates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_dev_rates.csv`|
|phase09-adapt-v1 · 시점별 위임|[matched_dev_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_dev_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_dev_steps.csv`|
|phase09-adapt-v1 · 동결 규약|[matched_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_freeze.json`|
|phase09-adapt-v1 · 동일 배치의 제어 권한 비교|[matched_integrated.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_integrated.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_integrated.csv`|
|phase09-adapt-v1 · 중단 원인|[matched_integrated_stops.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_integrated_stops.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_integrated_stops.csv`|
|phase09-adapt-v1 · 운반 전후 실패 분석|[matched_interpretation.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_interpretation.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_interpretation.json`|
|phase09-adapt-v1 · 집게 이벤트|[matched_jaw.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_jaw.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_jaw.csv`|
|phase09-adapt-v1 · 시도별 대표값|[matched_jaw_medians.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_jaw_medians.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_jaw_medians.csv`|
|phase09-adapt-v1 · 신규 평가|[matched_new.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_new.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_new.csv`|
|phase09-adapt-v1 · 상태 전이|[matched_new_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_new_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_new_events.csv`|
|phase09-adapt-v1 · 성공률 및 신뢰구간|[matched_new_rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_new_rates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_new_rates.csv`|
|phase09-adapt-v1 · 시점별 위임|[matched_new_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_new_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_new_steps.csv`|
|phase09-adapt-v1 · 대응 비교|[matched_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_pairs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_pairs.csv`|
|phase09-adapt-v1 · 학습 추이|[matched_repeat_curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_curves.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_curves.csv`|
|phase09-adapt-v1 · 개발 배치 기록|[matched_repeat_dev.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_dev.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_dev.csv`|
|phase09-adapt-v1 · 상태 전이|[matched_repeat_dev_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_dev_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_dev_events.csv`|
|phase09-adapt-v1 · 시점별 위임|[matched_repeat_dev_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_dev_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_dev_steps.csv`|
|phase09-adapt-v1 · 동결 규약|[matched_repeat_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_freeze.json`|
|phase09-adapt-v1 · 신규 평가|[matched_repeat_new.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_new.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_new.csv`|
|phase09-adapt-v1 · 상태 전이|[matched_repeat_new_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_new_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_new_events.csv`|
|phase09-adapt-v1 · 시점별 위임|[matched_repeat_new_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_new_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_new_steps.csv`|
|phase09-adapt-v1 · 실행 정보|[matched_repeat_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_run.json`|
|phase09-adapt-v1 · 실행 환경|[matched_repeat_runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_runtime.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_runtime.json`|
|phase09-adapt-v1 · 학습별 점수|[matched_repeat_scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_scores.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_scores.csv`|
|phase09-adapt-v1 · 훈련 조건|[matched_repeat_training.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_repeat_training.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_repeat_training.json`|
|phase09-adapt-v1 · 저장본 재현 검사|[matched_reproduction.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_reproduction.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_reproduction.csv`|
|phase09-adapt-v1 · 실행 정보|[matched_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_run.json`|
|phase09-adapt-v1 · 실행 환경|[matched_runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_runtime.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_runtime.json`|
|phase09-adapt-v1 · 학습별 점수|[matched_scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_scores.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_scores.csv`|
|phase09-adapt-v1 · 오차 추정|[matched_seed_estimates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seed_estimates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seed_estimates.csv`|
|phase09-adapt-v1 · 집게 이벤트|[matched_seed_jaw.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seed_jaw.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seed_jaw.csv`|
|phase09-adapt-v1 · 학습 추이|[matched_seeds_curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seeds_curves.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seeds_curves.csv`|
|phase09-adapt-v1 · 개발 배치 기록|[matched_seeds_dev.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seeds_dev.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seeds_dev.csv`|
|phase09-adapt-v1 · 상태 전이|[matched_seeds_dev_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seeds_dev_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seeds_dev_events.csv`|
|phase09-adapt-v1 · 시점별 위임|[matched_seeds_dev_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seeds_dev_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seeds_dev_steps.csv`|
|phase09-adapt-v1 · 실행 정보|[matched_seeds_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seeds_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seeds_run.json`|
|phase09-adapt-v1 · 실행 환경|[matched_seeds_runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seeds_runtime.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seeds_runtime.json`|
|phase09-adapt-v1 · 학습별 점수|[matched_seeds_scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seeds_scores.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seeds_scores.csv`|
|phase09-adapt-v1 · 훈련 조건|[matched_seeds_training.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_seeds_training.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_seeds_training.json`|
|phase09-adapt-v1 · 훈련 조건|[matched_training.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_training.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_training.json`|
|phase09-adapt-v1 · 학습 표본 시점|[matched_training_windows.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/matched_training_windows.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/matched_training_windows.csv`|
|phase09-adapt-v1 · 대응 비교|[paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/paired.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/paired.csv`|
|phase09-adapt-v1 · 소규모 비교|[pilot.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/pilot.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/pilot.csv`|
|phase09-adapt-v1 · 소규모 비교|[pilot.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/pilot.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/pilot.json`|
|phase09-adapt-v1 · 중첩 시연|[prefix.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/prefix.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/prefix.csv`|
|phase09-adapt-v1 · 중첩 시연|[prefix.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/prefix.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/prefix.json`|
|phase09-adapt-v1 · 이벤트 분석|[prefix_probe.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/prefix_probe.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/prefix_probe.csv`|
|phase09-adapt-v1 · 조건별 집계|[rollup.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/rollup.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/rollup.csv`|
|phase09-adapt-v1 · 실행 지문|[runs.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/runs.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/runs.json`|
|phase09-adapt-v1 · 시점별 위임|[steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/steps.csv`|
|phase09-adapt-v1 · 시도별 결과|[trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-adapt-v1/trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-adapt-v1/trials.csv`|
|phase09-fleet-v1 · 방향 오차|[angles.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/angles.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/angles.csv`|
|phase09-fleet-v1 · 원통 후퇴 간격|[clearance.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/clearance.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/clearance.csv`|
|phase09-fleet-v1 · 원통 후퇴 간격|[clearance.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/clearance.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/clearance.json`|
|phase09-fleet-v1 · 동일 배치 대조|[counterpart.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/counterpart.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/counterpart.csv`|
|phase09-fleet-v1 · 물체별 실험|[dev_fleet.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/dev_fleet.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/dev_fleet.json`|
|phase09-fleet-v1 · 파지 후보|[dev_proposals.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/dev_proposals.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/dev_proposals.csv`|
|phase09-fleet-v1 · 대상 추적|[dev_tracks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/dev_tracks.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/dev_tracks.csv`|
|phase09-fleet-v1 · 시도별 결과|[dev_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/dev_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/dev_trials.csv`|
|phase09-fleet-v1 · 진단 환경|[diagnostic.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/diagnostic.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/diagnostic.json`|
|phase09-fleet-v1 · 마지막 단계|[endpoints.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/endpoints.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/endpoints.csv`|
|phase09-fleet-v1 · 인스턴스 검증|[instances.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/instances.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/instances.csv`|
|phase09-fleet-v1 · 접촉 상대|[offending_contact.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/offending_contact.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/offending_contact.csv`|
|phase09-fleet-v1 · 대응 비교|[paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/paired.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/paired.csv`|
|phase09-fleet-v1 · 성공률 및 신뢰구간|[rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/rates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/rates.csv`|
|phase09-fleet-v1 · 재생 지문|[replay.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/replay.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/replay.csv`|
|phase09-fleet-v1 · 물체별 실험|[shape_fleet.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/shape_fleet.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/shape_fleet.json`|
|phase09-fleet-v1 · 파지 후보|[shape_proposals.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/shape_proposals.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/shape_proposals.csv`|
|phase09-fleet-v1 · 대상 추적|[shape_tracks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/shape_tracks.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/shape_tracks.csv`|
|phase09-fleet-v1 · 시도별 결과|[shape_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/shape_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/shape_trials.csv`|
|phase09-fleet-v1 · 단계별 성적|[stages.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/stages.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/stages.csv`|
|phase09-fleet-v1 · 분포 요약|[statistics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/statistics.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/statistics.csv`|
|phase09-fleet-v1 · 요약|[summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/summary.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/summary.json`|
|phase09-fleet-v1 · 물체별 실험|[test_fleet.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/test_fleet.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/test_fleet.json`|
|phase09-fleet-v1 · 파지 후보|[test_proposals.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/test_proposals.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/test_proposals.csv`|
|phase09-fleet-v1 · 대상 추적|[test_tracks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/test_tracks.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/test_tracks.csv`|
|phase09-fleet-v1 · 시도별 결과|[test_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-fleet-v1/test_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-fleet-v1/test_trials.csv`|
|phase10-control-v1 · 상태 전이|[attribution_dev_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_dev_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_dev_events.csv`|
|phase10-control-v1 · 경로 후보|[attribution_dev_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_dev_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_dev_plans.csv`|
|phase10-control-v1 · 시점별 관측|[attribution_dev_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_dev_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_dev_readings.csv`|
|phase10-control-v1 · 시도별 결과|[attribution_dev_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_dev_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_dev_trials.csv`|
|phase10-control-v1 · 개발 기록 및 재생 지문|[attribution_development.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_development.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_development.csv`|
|phase10-control-v1 · 상태 전이|[attribution_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_events.csv`|
|phase10-control-v1 · 동결 규약|[attribution_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_freeze.json`|
|phase10-control-v1 · 경로 후보|[attribution_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_plans.csv`|
|phase10-control-v1 · 시점별 관측|[attribution_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_readings.csv`|
|phase10-control-v1 · 실행 정보|[attribution_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_run.json`|
|phase10-control-v1 · 시도별 결과|[attribution_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/attribution_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/attribution_trials.csv`|
|phase10-control-v1 · 비용 민감도|[cost_sensitivity.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/cost_sensitivity.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/cost_sensitivity.csv`|
|phase10-control-v1 · 상태 전이|[decisions_dev_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_dev_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_dev_events.csv`|
|phase10-control-v1 · 경로 후보|[decisions_dev_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_dev_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_dev_plans.csv`|
|phase10-control-v1 · 시점별 관측|[decisions_dev_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_dev_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_dev_readings.csv`|
|phase10-control-v1 · 시도별 결과|[decisions_dev_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_dev_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_dev_trials.csv`|
|phase10-control-v1 · 개발 기록 및 재생 지문|[decisions_development.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_development.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_development.csv`|
|phase10-control-v1 · 상태 전이|[decisions_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_events.csv`|
|phase10-control-v1 · 동결 규약|[decisions_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_freeze.json`|
|phase10-control-v1 · 경로 후보|[decisions_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_plans.csv`|
|phase10-control-v1 · 시점별 관측|[decisions_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_readings.csv`|
|phase10-control-v1 · 훈련용 경로 검사|[decisions_routing_probes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_routing_probes.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_routing_probes.csv`|
|phase10-control-v1 · 시도별 결과|[decisions_routing_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_routing_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_routing_trials.csv`|
|phase10-control-v1 · 실행 정보|[decisions_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_run.json`|
|phase10-control-v1 · 시도별 결과|[decisions_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/decisions_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/decisions_trials.csv`|
|phase10-control-v1 · 제어기별 성공 전환|[effects.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/effects.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/effects.csv`|
|phase10-control-v1 · 실패 분포|[failures.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/failures.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/failures.csv`|
|phase10-control-v1 · 연속 지표 분포|[gauges.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/gauges.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/gauges.csv`|
|phase10-control-v1 · 위임 전 상태 대조|[handoffs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/handoffs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/handoffs.csv`|
|phase10-control-v1 · 상태 전이|[hybrid_dev_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_dev_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_dev_events.csv`|
|phase10-control-v1 · 경로 후보|[hybrid_dev_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_dev_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_dev_plans.csv`|
|phase10-control-v1 · 시점별 관측|[hybrid_dev_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_dev_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_dev_readings.csv`|
|phase10-control-v1 · 시도별 결과|[hybrid_dev_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_dev_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_dev_trials.csv`|
|phase10-control-v1 · 개발 기록 및 재생 지문|[hybrid_development.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_development.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_development.csv`|
|phase10-control-v1 · 상태 전이|[hybrid_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_events.csv`|
|phase10-control-v1 · 동결 규약|[hybrid_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_freeze.json`|
|phase10-control-v1 · 상태 전이|[hybrid_midpoint_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_midpoint_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_midpoint_events.csv`|
|phase10-control-v1 · 경로 후보|[hybrid_midpoint_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_midpoint_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_midpoint_plans.csv`|
|phase10-control-v1 · 시점별 관측|[hybrid_midpoint_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_midpoint_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_midpoint_readings.csv`|
|phase10-control-v1 · 시도별 결과|[hybrid_midpoint_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_midpoint_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_midpoint_trials.csv`|
|phase10-control-v1 · 경로 후보|[hybrid_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_plans.csv`|
|phase10-control-v1 · 시점별 관측|[hybrid_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_readings.csv`|
|phase10-control-v1 · 실행 정보|[hybrid_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_run.json`|
|phase10-control-v1 · 시도별 결과|[hybrid_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/hybrid_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/hybrid_trials.csv`|
|phase10-control-v1 · 상태 전이|[imitation_dev_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_dev_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_dev_events.csv`|
|phase10-control-v1 · 경로 후보|[imitation_dev_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_dev_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_dev_plans.csv`|
|phase10-control-v1 · 시점별 관측|[imitation_dev_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_dev_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_dev_readings.csv`|
|phase10-control-v1 · 시도별 결과|[imitation_dev_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_dev_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_dev_trials.csv`|
|phase10-control-v1 · 개발 기록 및 재생 지문|[imitation_development.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_development.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_development.csv`|
|phase10-control-v1 · 상태 전이|[imitation_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_events.csv`|
|phase10-control-v1 · 동결 규약|[imitation_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_freeze.json`|
|phase10-control-v1 · 경로 후보|[imitation_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_plans.csv`|
|phase10-control-v1 · 시점별 관측|[imitation_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_readings.csv`|
|phase10-control-v1 · 실행 정보|[imitation_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_run.json`|
|phase10-control-v1 · 시도별 결과|[imitation_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/imitation_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/imitation_trials.csv`|
|phase10-control-v1 · 선택지별 결과|[interventions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/interventions.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/interventions.csv`|
|phase10-control-v1 · 실행 시각 대조|[kaggle_costs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/kaggle_costs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/kaggle_costs.csv`|
|phase10-control-v1 · 무학습 고정 보정 대조|[midpoint.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/midpoint.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/midpoint.csv`|
|phase10-control-v1 · 단계 도달 수|[milestones.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/milestones.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/milestones.csv`|
|phase10-control-v1 · 시드와 지문 중복 감사|[overlap.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/overlap.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/overlap.csv`|
|phase10-control-v1 · 시험 범위와 전체 결과|[overview.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/overview.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/overview.json`|
|phase10-control-v1 · 대응 비교|[pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/pairs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/pairs.csv`|
|phase10-control-v1 · 성공률 및 신뢰구간|[rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/rates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/rates.csv`|
|phase10-control-v1 · 종료 점수 검산|[receipts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/receipts.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/receipts.csv`|
|phase10-control-v1 · 과거 실패의 복구|[recovery.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/recovery.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/recovery.csv`|
|phase10-control-v1 · 상태 전이|[reference_dev_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_dev_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_dev_events.csv`|
|phase10-control-v1 · 경로 후보|[reference_dev_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_dev_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_dev_plans.csv`|
|phase10-control-v1 · 시점별 관측|[reference_dev_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_dev_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_dev_readings.csv`|
|phase10-control-v1 · 시도별 결과|[reference_dev_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_dev_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_dev_trials.csv`|
|phase10-control-v1 · 개발 기록 및 재생 지문|[reference_development.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_development.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_development.csv`|
|phase10-control-v1 · 상태 전이|[reference_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_events.csv`|
|phase10-control-v1 · 동결 규약|[reference_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_freeze.json`|
|phase10-control-v1 · 경로 후보|[reference_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_plans.csv`|
|phase10-control-v1 · 시점별 관측|[reference_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_readings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_readings.csv`|
|phase10-control-v1 · 실행 정보|[reference_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_run.json`|
|phase10-control-v1 · 시도별 결과|[reference_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/reference_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/reference_trials.csv`|
|phase10-control-v1 · 과거 배치 재실행|[regression.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/regression.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/regression.csv`|
|phase10-control-v1 · 운반 전 상태가 같은 경로 대조|[routes.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/routes.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/routes.csv`|
|phase10-control-v1 · 요약|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-control-v1/summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-control-v1/summary.csv`|
|phase10-observation-v1 · 검증 후보별 성적|[ablation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/ablation.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/ablation.csv`|
|phase10-observation-v1 · 환경 검사|[api.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/api.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/api.json`|
|phase10-observation-v1 · 병렬 처리량|[benchmarks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/benchmarks.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/benchmarks.csv`|
|phase10-observation-v1 · 행동 선택과 채점|[decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/decisions.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/decisions.csv`|
|phase10-observation-v1 · 학습 추이|[learning.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/learning.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/learning.csv`|
|phase10-observation-v1 · 단일 관측 선택의 사후 한계|[opportunity.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/opportunity.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/opportunity.csv`|
|phase10-observation-v1 · 장면별 선택지|[options.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/options.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/options.csv`|
|phase10-observation-v1 · 실행 지문|[runs.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/runs.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/runs.json`|
|phase10-observation-v1 · 검증 구성과 체크포인트|[selection.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/selection.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/selection.json`|
|phase10-observation-v1 · 두 물체 첫 작업 보상 검산|[sequence_audit.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/sequence_audit.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/sequence_audit.csv`|
|phase10-observation-v1 · 요약|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/summary.csv`|
|phase10-observation-v1 · 처리 시간|[timings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-observation-v1/timings.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-observation-v1/timings.csv`|
|phase10-residual-v1 · 학습 추이|[curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/curves.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/curves.csv`|
|phase10-residual-v1 · 외란별 처리|[disturbances.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/disturbances.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/disturbances.csv`|
|phase10-residual-v1 · 단계별 계산 시간|[elapsed.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/elapsed.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/elapsed.json`|
|phase10-residual-v1 · 상태 전이|[events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/events.csv`|
|phase10-residual-v1 · 오류 주입|[fault.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/fault.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/fault.csv`|
|phase10-residual-v1 · 상태 전이|[fault_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/fault_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/fault_events.csv`|
|phase10-residual-v1 · 개입 시점|[fault_timing.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/fault_timing.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/fault_timing.csv`|
|phase10-residual-v1 · 동결 규약|[freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/freeze.json`|
|phase10-residual-v1 · 평가 지표|[metrics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/metrics.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/metrics.csv`|
|phase10-residual-v1 · 대응 비교|[paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/paired.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/paired.csv`|
|phase10-residual-v1 · 집합 검사|[population.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/population.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/population.csv`|
|phase10-residual-v1 · 성공률 및 신뢰구간|[rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/rates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/rates.csv`|
|phase10-residual-v1 · 재생 지문|[replay.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/replay.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/replay.csv`|
|phase10-residual-v1 · 실행 정보|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/run.json`|
|phase10-residual-v1 · 실행 환경|[runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/runtime.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/runtime.json`|
|phase10-residual-v1 · 학습 추이|[sac_curves.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/sac_curves.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/sac_curves.csv`|
|phase10-residual-v1 · 상태 전이|[sac_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/sac_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/sac_events.csv`|
|phase10-residual-v1 · 평가 지표|[sac_metrics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/sac_metrics.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/sac_metrics.csv`|
|phase10-residual-v1 · 대응 비교|[sac_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/sac_pairs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/sac_pairs.csv`|
|phase10-residual-v1 · 실험 배정|[sac_protocol.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/sac_protocol.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/sac_protocol.json`|
|phase10-residual-v1 · 실행 정보|[sac_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/sac_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/sac_run.json`|
|phase10-residual-v1 · 학습 기록|[sac_train.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/sac_train.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/sac_train.csv`|
|phase10-residual-v1 · PPO 갱신|[sac_updates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/sac_updates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/sac_updates.csv`|
|phase10-residual-v1 · 개발 검증|[sac_validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/sac_validation.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/sac_validation.csv`|
|phase10-residual-v1 · 학습 기록|[train.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/train.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/train.csv`|
|phase10-residual-v1 · 시도별 결과|[trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/trials.csv`|
|phase10-residual-v1 · PPO 갱신|[updates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/updates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/updates.csv`|
|phase10-residual-v1 · 외란별 처리|[v2_disturbances.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/v2_disturbances.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/v2_disturbances.csv`|
|phase10-residual-v1 · 오류 주입|[v2_fault.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/v2_fault.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/v2_fault.csv`|
|phase10-residual-v1 · 상태 전이|[v2_fault_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/v2_fault_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/v2_fault_events.csv`|
|phase10-residual-v1 · 저마찰 정지|[v2_friction.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/v2_friction.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/v2_friction.csv`|
|phase10-residual-v1 · 대응 비교|[v2_pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/v2_pairs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/v2_pairs.csv`|
|phase10-residual-v1 · 성공률 및 신뢰구간|[v2_rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/v2_rates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/v2_rates.csv`|
|phase10-residual-v1 · 실행 허가 판정|[v2_residual_gate.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/v2_residual_gate.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/v2_residual_gate.json`|
|phase10-residual-v1 · 실행 정보|[v2_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/v2_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/v2_run.json`|
|phase10-residual-v1 · 개발 검증|[validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/validation.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/validation.csv`|
|phase10-residual-v1 · 상태 전이|[validation_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-residual-v1/validation_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-residual-v1/validation_events.csv`|
