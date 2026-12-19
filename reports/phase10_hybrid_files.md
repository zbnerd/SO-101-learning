# 9r-f와 10i~l 산출물 색인

[통합 성적](phase10_hybrid.md) · [재현과 Viewer](phase10_hybrid_protocol.md) · [연구 판정](../DECISIONS.md)

## 비공개 원격 기록

Kaggle 소유 계정 `geekdele`로 로그인한다. 출력의 기준 경로는 `/kaggle/working/`이다. CPU 원본과 모델은 해당 버전에 보관하고 Git에는 분석용 기록과 축소 재생본만 둔다. 10l은 `trials.csv`, `events.csv`, `plans.csv`, 학습 정책에 해당하는 `steps.csv`, `runtime.json`, `dose_input.json`과 `replay.zip`, `full.zip`을 구분한다. 선택기 개발분에는 `pilot_` 접두사가 붙는다. 두 T4 버전은 코드 저장본이다.

|연구|버전|출력 또는 상태|
|---|---|---|
|9r-f 합성 시연|[so101-phase09-extend-data-00 v1](https://www.kaggle.com/code/geekdele/so101-phase09-extend-data-00/versions/1)|마지막 환경 정보 작성 오류. 시도별 기록과 저장 목록 보존|
|9r-f 샘플러|[so101-phase09-extend-sampler v1](https://www.kaggle.com/code/geekdele/so101-phase09-extend-sampler/versions/1)|검증 시점별 비교|
|9r-f T4|[so101-phase09-extend-ddpm v1](https://www.kaggle.com/code/geekdele/so101-phase09-extend-ddpm/versions/1)|실행 전. 저장 예정 폴더 `extend/`|
|10i|[so101-phase10-jaw-development v1](https://www.kaggle.com/code/geekdele/so101-phase10-jaw-development/versions/1)|원본·잔차 PPO 및 SAC, `jaw_gate.json`|
|10j|[so101-phase10-choice-pilot v1](https://www.kaggle.com/code/geekdele/so101-phase10-choice-pilot/versions/1)|선택 학습과 `choice_gate.json`|
|10k|[so101-phase10-routes v1](https://www.kaggle.com/code/geekdele/so101-phase10-routes/versions/1)|인자 누락 오류|
|10k|[so101-phase10-routes v2](https://www.kaggle.com/code/geekdele/so101-phase10-routes/versions/2)|48개 에피소드, `points.csv`와 하강 진단|
|10k T4|[so101-phase10-route-ddim v1](https://www.kaggle.com/code/geekdele/so101-phase10-route-ddim/versions/1)|실행 전. 저장 예정 폴더 `routes_ddim/`|
|10l 제어|[so101-phase10-hybrid-control v1](https://www.kaggle.com/code/geekdele/so101-phase10-hybrid-control/versions/1)|360회|
|10l 집게|[so101-phase10-hybrid-diffusion v1](https://www.kaggle.com/code/geekdele/so101-phase10-hybrid-diffusion/versions/1)|240회|
|10l 선택|[so101-phase10-hybrid-pilot v1](https://www.kaggle.com/code/geekdele/so101-phase10-hybrid-pilot/versions/1)|개발 18회와 승인된 선택기 독립 평가 120회|

### 로컬 전용 GPU 코드 사본

웹에서 404가 뜰 때도 코드와 목차를 확인할 수 있다. 인증이 필요한 비공개 입력을 로컬에 복사하지 않는다. 노트북과 입력 명세의 공개본은 생성기 및 검증 기록으로 대체한다.

- [so101-phase09-extend-ddpm 편집](https://www.kaggle.com/code/geekdele/so101-phase09-extend-ddpm/edit) · `/home/rokey/SO101-Robot-Learning/experiments/so101-phase09-extend-ddpm-v1/so101-phase09-extend-ddpm.ipynb`
- [so101-phase09-extend-ddpm 편집](https://www.kaggle.com/code/geekdele/so101-phase09-extend-ddpm/edit) · `/home/rokey/SO101-Robot-Learning/experiments/so101-phase09-extend-ddpm-v1/kernel-metadata.json`
- [so101-phase10-route-ddim 편집](https://www.kaggle.com/code/geekdele/so101-phase10-route-ddim/edit) · `/home/rokey/SO101-Robot-Learning/experiments/so101-phase10-route-ddim-v1/so101-phase10-route-ddim.ipynb`
- [so101-phase10-route-ddim 편집](https://www.kaggle.com/code/geekdele/so101-phase10-route-ddim/edit) · `/home/rokey/SO101-Robot-Learning/experiments/so101-phase10-route-ddim-v1/kernel-metadata.json`

## 보고서

|용도|파일과 GitHub|로컬 절대 경로|
|---|---|---|
|9r-f 연구 근거와 재현|[phase09_extend.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_extend.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_extend.md`|
|9r-f 연구 근거와 재현|[phase09_extend_gpu.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_extend_gpu.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_extend_gpu.md`|
|10j 연구 근거와 재현|[phase10_choice.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_choice.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_choice.md`|
|10l 연구 근거와 재현|[phase10_hybrid.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_hybrid.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_hybrid.md`|
|10l 연구 근거와 재현|[phase10_hybrid_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_hybrid_files.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_hybrid_files.md`|
|10l 연구 근거와 재현|[phase10_hybrid_protocol.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_hybrid_protocol.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_hybrid_protocol.md`|
|10i 연구 근거와 재현|[phase10_jaw.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_jaw.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_jaw.md`|
|10i 연구 근거와 재현|[phase10_jaw_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_jaw_files.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_jaw_files.md`|
|10k 연구 근거와 재현|[phase10_routes.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_routes.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_routes.md`|
|10k 연구 근거와 재현|[phase10_routes_diffusion.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_routes_diffusion.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_routes_diffusion.md`|
|10k 연구 근거와 재현|[phase10_routes_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_routes_files.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_routes_files.md`|

## 그래프와 저장 궤적

|용도|파일과 GitHub|로컬 절대 경로|
|---|---|---|
|9r-f 측정 결과 시각화|[experts.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/extend/experts.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/extend/experts.png`|
|9r-f 측정 결과 시각화|[sampler.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/extend/sampler.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/extend/sampler.png`|
|10j 실제 물리 실행의 압축 재생본|[archive0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/choice/archive0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/choice/archive0.zip`|
|10j 측정 결과 시각화|[policy.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/choice/policy.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/choice/policy.png`|
|10l 실제 물리 실행의 압축 재생본|[control_archive0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/control_archive0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/control_archive0.zip`|
|10l 실제 물리 실행의 압축 재생본|[control_archive1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/control_archive1.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/control_archive1.zip`|
|10l 실제 물리 실행의 압축 재생본|[control_archive2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/control_archive2.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/control_archive2.zip`|
|10l 실제 물리 실행의 압축 재생본|[control_archive3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/control_archive3.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/control_archive3.zip`|
|10l 측정 결과 시각화|[decisions.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/decisions.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/decisions.png`|
|10l 실제 물리 실행의 압축 재생본|[diffusion_archive0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/diffusion_archive0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/diffusion_archive0.zip`|
|10l 실제 물리 실행의 압축 재생본|[diffusion_archive1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/diffusion_archive1.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/diffusion_archive1.zip`|
|10l 측정 결과 시각화|[jaw_effect.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/jaw_effect.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/jaw_effect.png`|
|10l 측정 결과 시각화|[paired.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/paired.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/paired.png`|
|10l 실제 물리 실행의 압축 재생본|[pilot_archive0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/pilot_archive0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/pilot_archive0.zip`|
|10l 실제 물리 실행의 압축 재생본|[selector_archive0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/selector_archive0.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/selector_archive0.zip`|
|10l 측정 결과 시각화|[success.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/success.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/success.png`|
|10l 측정 결과 시각화|[workspace.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/hybrid/workspace.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/hybrid/workspace.png`|
|10i 측정 결과 시각화|[costs.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/costs.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/costs.png`|
|10i 측정 결과 시각화|[pulses.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/pulses.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/pulses.png`|
|10i 실제 물리 실행의 압축 재생본|[replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/replay.zip`|
|10i 측정 결과 시각화|[timing.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/timing.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/timing.png`|
|10i 측정 결과 시각화|[training.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/training.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/training.png`|
|10i 측정 결과 시각화|[validation.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/jaw/validation.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/jaw/validation.png`|
|10k 측정 결과 시각화|[clearance.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/routes/clearance.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/routes/clearance.png`|
|10k 측정 결과 시각화|[planning.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/routes/planning.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/routes/planning.png`|
|10k 측정 결과 시각화|[proposals.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/routes/proposals.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/routes/proposals.png`|
|10k 실제 물리 실행의 압축 재생본|[replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/routes/replay.zip)|`/home/rokey/SO101-Robot-Learning/figures/phase10/routes/replay.zip`|

## 실험별 CSV와 JSON

|용도|파일과 GitHub|로컬 절대 경로|
|---|---|---|
|9r-f 시도·조건별 측정과 계산값|[attempts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/attempts.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/attempts.csv`|
|9r-f 시도·조건별 측정과 계산값|[capacity.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/capacity.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/capacity.csv`|
|9r-f 시도·조건별 측정과 계산값|[data_features.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/data_features.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/data_features.csv`|
|9r-f 시도·조건별 측정과 계산값|[data_overlap.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/data_overlap.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/data_overlap.csv`|
|9r-f 동결 설정·측정 요약·계보|[data_pairs.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/data_pairs.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/data_pairs.json`|
|9r-f 동결 설정·측정 요약·계보|[data_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/data_receipt.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/data_receipt.json`|
|9r-f 동결 설정·측정 요약·계보|[data_recovered.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/data_recovered.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/data_recovered.json`|
|9r-f 시도·조건별 측정과 계산값|[data_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/data_summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/data_summary.csv`|
|9r-f 시도·조건별 측정과 계산값|[extend_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/extend_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/extend_events.csv`|
|9r-f 시도·조건별 측정과 계산값|[extend_normal.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/extend_normal.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/extend_normal.csv`|
|9r-f 시도·조건별 측정과 계산값|[extend_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/extend_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/extend_plans.csv`|
|9r-f 시도·조건별 측정과 계산값|[extend_recovery.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/extend_recovery.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/extend_recovery.csv`|
|9r-f 동결 설정·측정 요약·계보|[gpu_notebook.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/gpu_notebook.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/gpu_notebook.json`|
|9r-f 시도·조건별 측정과 계산값|[reference.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/reference.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/reference.csv`|
|9r-f 동결 설정·측정 요약·계보|[sampler.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/sampler.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/sampler.json`|
|9r-f 시도·조건별 측정과 계산값|[sampler_average.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/sampler_average.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/sampler_average.csv`|
|9r-f 시도·조건별 측정과 계산값|[sampler_latency.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/sampler_latency.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/sampler_latency.csv`|
|9r-f 동결 설정·측정 요약·계보|[sampler_receipt.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/sampler_receipt.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/sampler_receipt.json`|
|9r-f 시도·조건별 측정과 계산값|[sampler_scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-extend-v1/sampler_scores.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-extend-v1/sampler_scores.csv`|
|10j 시도·조건별 측정과 계산값|[costs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/costs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/costs.csv`|
|10j 시도·조건별 측정과 계산값|[curve.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/curve.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/curve.csv`|
|10j 동결 설정·측정 요약·계보|[dose_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/dose_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/dose_input.json`|
|10j 동결 설정·측정 요약·계보|[eligibility.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/eligibility.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/eligibility.json`|
|10j 시도·조건별 측정과 계산값|[events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/events.csv`|
|10j 동결 설정·측정 요약·계보|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/run.json`|
|10j 시도·조건별 측정과 계산값|[steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/steps.csv`|
|10j 시도·조건별 측정과 계산값|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/summary.csv`|
|10j 시도·조건별 측정과 계산값|[trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/trials.csv`|
|10j 시도·조건별 측정과 계산값|[validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-choice-v1/validation.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-choice-v1/validation.csv`|
|10l 동결 설정·측정 요약·계보|[baseline.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/baseline.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/baseline.json`|
|10l 시도·조건별 측정과 계산값|[conditional.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/conditional.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/conditional.csv`|
|10l 동결 설정·측정 요약·계보|[control_dose_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/control_dose_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/control_dose_input.json`|
|10l 시도·조건별 측정과 계산값|[control_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/control_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/control_events.csv`|
|10l 시도·조건별 측정과 계산값|[control_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/control_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/control_plans.csv`|
|10l 동결 설정·측정 요약·계보|[control_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/control_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/control_run.json`|
|10l 동결 설정·측정 요약·계보|[control_runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/control_runtime.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/control_runtime.json`|
|10l 시도·조건별 측정과 계산값|[control_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/control_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/control_trials.csv`|
|10l 시도·조건별 측정과 계산값|[decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/decisions.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/decisions.csv`|
|10l 동결 설정·측정 요약·계보|[diffusion_dose_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/diffusion_dose_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/diffusion_dose_input.json`|
|10l 시도·조건별 측정과 계산값|[diffusion_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/diffusion_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/diffusion_events.csv`|
|10l 시도·조건별 측정과 계산값|[diffusion_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/diffusion_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/diffusion_plans.csv`|
|10l 동결 설정·측정 요약·계보|[diffusion_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/diffusion_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/diffusion_run.json`|
|10l 동결 설정·측정 요약·계보|[diffusion_runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/diffusion_runtime.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/diffusion_runtime.json`|
|10l 시도·조건별 측정과 계산값|[diffusion_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/diffusion_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/diffusion_steps.csv`|
|10l 시도·조건별 측정과 계산값|[diffusion_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/diffusion_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/diffusion_trials.csv`|
|10l 시도·조건별 측정과 계산값|[failures.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/failures.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/failures.csv`|
|10l 시도·조건별 측정과 계산값|[handoff.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/handoff.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/handoff.csv`|
|10l 시도·조건별 측정과 계산값|[independence.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/independence.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/independence.csv`|
|10l 시도·조건별 측정과 계산값|[metrics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/metrics.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/metrics.csv`|
|10l 동결 설정·측정 요약·계보|[pilot_dose_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/pilot_dose_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/pilot_dose_input.json`|
|10l 시도·조건별 측정과 계산값|[pilot_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/pilot_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/pilot_events.csv`|
|10l 동결 설정·측정 요약·계보|[pilot_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/pilot_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/pilot_freeze.json`|
|10l 시도·조건별 측정과 계산값|[pilot_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/pilot_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/pilot_plans.csv`|
|10l 동결 설정·측정 요약·계보|[pilot_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/pilot_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/pilot_run.json`|
|10l 동결 설정·측정 요약·계보|[pilot_runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/pilot_runtime.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/pilot_runtime.json`|
|10l 시도·조건별 측정과 계산값|[pilot_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/pilot_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/pilot_trials.csv`|
|10l 시도·조건별 측정과 계산값|[recheck_9r.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/recheck_9r.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/recheck_9r.csv`|
|10l 동결 설정·측정 요약·계보|[reference_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/reference_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/reference_freeze.json`|
|10l 동결 설정·측정 요약·계보|[residual_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/residual_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/residual_freeze.json`|
|10l 시도·조건별 측정과 계산값|[selection.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/selection.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/selection.csv`|
|10l 동결 설정·측정 요약·계보|[selector_dose_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/selector_dose_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/selector_dose_input.json`|
|10l 시도·조건별 측정과 계산값|[selector_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/selector_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/selector_events.csv`|
|10l 동결 설정·측정 요약·계보|[selector_freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/selector_freeze.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/selector_freeze.json`|
|10l 시도·조건별 측정과 계산값|[selector_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/selector_plans.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/selector_plans.csv`|
|10l 동결 설정·측정 요약·계보|[selector_run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/selector_run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/selector_run.json`|
|10l 동결 설정·측정 요약·계보|[selector_runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/selector_runtime.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/selector_runtime.json`|
|10l 시도·조건별 측정과 계산값|[selector_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/selector_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/selector_steps.csv`|
|10l 시도·조건별 측정과 계산값|[selector_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/selector_trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/selector_trials.csv`|
|10l 동결 설정·측정 요약·계보|[submissions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/submissions.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/submissions.json`|
|10l 시도·조건별 측정과 계산값|[transitions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/transitions.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/transitions.csv`|
|10l 동결 설정·측정 요약·계보|[union.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/union.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/union.json`|
|10l 시도·조건별 측정과 계산값|[unresolved75.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-hybrid-v1/unresolved75.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-hybrid-v1/unresolved75.csv`|
|10i 시도·조건별 측정과 계산값|[ablation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/ablation.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/ablation.csv`|
|10i 시도·조건별 측정과 계산값|[decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/decisions.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/decisions.csv`|
|10i 동결 설정·측정 요약·계보|[dose_input.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/dose_input.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/dose_input.json`|
|10i 시도·조건별 측정과 계산값|[jaw_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_events.csv`|
|10i 시도·조건별 측정과 계산값|[jaw_fit_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_fit_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_fit_steps.csv`|
|10i 동결 설정·측정 요약·계보|[jaw_gate.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_gate.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_gate.json`|
|10i 시도·조건별 측정과 계산값|[jaw_steps.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_steps.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_steps.csv`|
|10i 시도·조건별 측정과 계산값|[jaw_train.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_train.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_train.csv`|
|10i 시도·조건별 측정과 계산값|[jaw_updates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_updates.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_updates.csv`|
|10i 시도·조건별 측정과 계산값|[jaw_validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/jaw_validation.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/jaw_validation.csv`|
|10i 시도·조건별 측정과 계산값|[pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/pairs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/pairs.csv`|
|10i 시도·조건별 측정과 계산값|[response.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/response.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/response.csv`|
|10i 동결 설정·측정 요약·계보|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/run.json`|
|10i 시도·조건별 측정과 계산값|[sensitivity.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/sensitivity.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/sensitivity.csv`|
|10i 시도·조건별 측정과 계산값|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/summary.csv`|
|10i 시도·조건별 측정과 계산값|[timing.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-jaw-v1/timing.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-jaw-v1/timing.csv`|
|10k 시도·조건별 측정과 계산값|[choices.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/choices.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/choices.csv`|
|10k 시도·조건별 측정과 계산값|[clearances.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/clearances.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/clearances.csv`|
|10k 시도·조건별 측정과 계산값|[costs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/costs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/costs.csv`|
|10k 시도·조건별 측정과 계산값|[decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/decisions.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/decisions.csv`|
|10k 시도·조건별 측정과 계산값|[events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/events.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/events.csv`|
|10i 시도·조건별 측정과 계산값|[jaw_3304003.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/jaw_3304003.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/jaw_3304003.csv`|
|10k 시도·조건별 측정과 계산값|[methods.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/methods.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/methods.csv`|
|10k 시도·조건별 측정과 계산값|[pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/pairs.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/pairs.csv`|
|10k 시도·조건별 측정과 계산값|[paths.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/paths.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/paths.csv`|
|10k 동결 설정·측정 요약·계보|[planner_gpu.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/planner_gpu.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/planner_gpu.json`|
|10k 시도·조건별 측정과 계산값|[points.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/points.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/points.csv`|
|10k 동결 설정·측정 요약·계보|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/run.json`|
|10k 동결 설정·측정 요약·계보|[runtime.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/runtime.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/runtime.json`|
|10k 시도·조건별 측정과 계산값|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/summary.csv`|
|10k 시도·조건별 측정과 계산값|[trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/trials.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/trials.csv`|
|10k 시도·조건별 측정과 계산값|[walls.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-routes-v1/walls.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-routes-v1/walls.csv`|

## 구현·분석·검증

|용도|파일과 GitHub|로컬 절대 경로|
|---|---|---|
|9r-e 회귀 구현과 검증|[phase09_adapt_grid_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_adapt_grid_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_adapt_grid_report.py`|
|9r-f 구현과 검증|[phase09_extend_audit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_audit.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_audit.py`|
|9r-f 구현과 검증|[phase09_extend_audit_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_audit_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_audit_notebook.py`|
|9r-f 구현과 검증|[phase09_extend_cpu.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_cpu.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_cpu.py`|
|9r-f 구현과 검증|[phase09_extend_data.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_data.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_data.py`|
|9r-f 구현과 검증|[phase09_extend_dev.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_dev.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_dev.py`|
|9r-f 구현과 검증|[phase09_extend_dev_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_dev_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_dev_notebook.py`|
|9r-f 구현과 검증|[phase09_extend_gpu.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_gpu.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_gpu.py`|
|9r-f 구현과 검증|[phase09_extend_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_notebook.py`|
|9r-f 구현과 검증|[phase09_extend_progress.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_progress.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_progress.py`|
|9r-f 구현과 검증|[phase09_extend_receipt.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_receipt.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_receipt.py`|
|9r-f 구현과 검증|[phase09_extend_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_report.py`|
|9r-f 구현과 검증|[phase09_extend_sampler.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_sampler.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_sampler.py`|
|9r-f 구현과 검증|[phase09_extend_sampler_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_sampler_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_sampler_notebook.py`|
|9r-f 구현과 검증|[phase09_extend_spec.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_spec.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_spec.py`|
|9r-f 구현과 검증|[phase09_extend_verify.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_extend_verify.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_extend_verify.py`|
|10j 구현과 검증|[phase10_choice.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_choice.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_choice.py`|
|10j 구현과 검증|[phase10_choice_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_choice_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_choice_notebook.py`|
|10j 구현과 검증|[phase10_choice_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_choice_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_choice_report.py`|
|10j 구현과 검증|[phase10_choice_roll.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_choice_roll.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_choice_roll.py`|
|10l 구현과 검증|[phase10_hybrid_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_archive.py`|
|10l 구현과 검증|[phase10_hybrid_baseline.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_baseline.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_baseline.py`|
|10l 구현과 검증|[phase10_hybrid_effects.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_effects.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_effects.py`|
|10l 구현과 검증|[phase10_hybrid_freeze.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_freeze.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_freeze.py`|
|10l 구현과 검증|[phase10_hybrid_gate.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_gate.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_gate.py`|
|10l 구현과 검증|[phase10_hybrid_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_notebook.py`|
|10l 구현과 검증|[phase10_hybrid_protocol.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_protocol.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_protocol.py`|
|10l 구현과 검증|[phase10_hybrid_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_report.py`|
|10l 구현과 검증|[phase10_hybrid_roll.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_roll.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_roll.py`|
|10l 구현과 검증|[phase10_hybrid_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_hybrid_viewer.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_hybrid_viewer.py`|
|10i 구현과 검증|[phase10_jaw.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_jaw.py`|
|10i 구현과 검증|[phase10_jaw_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_jaw_archive.py`|
|10i 구현과 검증|[phase10_jaw_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_jaw_notebook.py`|
|10i 구현과 검증|[phase10_jaw_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_jaw_report.py`|
|10i 구현과 검증|[phase10_jaw_run.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_run.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_jaw_run.py`|
|10i 구현과 검증|[phase10_jaw_spec.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_jaw_spec.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_jaw_spec.py`|
|10k 구현과 검증|[phase10_routes.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_routes.py`|
|10k 구현과 검증|[phase10_routes_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_archive.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_routes_archive.py`|
|10k 구현과 검증|[phase10_routes_diffusion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_diffusion.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_routes_diffusion.py`|
|10k 구현과 검증|[phase10_routes_draft.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_draft.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_routes_draft.py`|
|10k 구현과 검증|[phase10_routes_gpu.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_gpu.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_routes_gpu.py`|
|10k 구현과 검증|[phase10_routes_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_notebook.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_routes_notebook.py`|
|10k 구현과 검증|[phase10_routes_paths.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_paths.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_routes_paths.py`|
|10k 구현과 검증|[phase10_routes_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_routes_report.py`|
|10k 구현과 검증|[phase10_routes_roll.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_routes_roll.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_routes_roll.py`|

## 자동 회귀 검증

|용도|파일과 GitHub|로컬 절대 경로|
|---|---|---|
|9r-f 구현과 검증|[test_phase09_extend.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_extend.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_extend.py`|
|9r-f 구현과 검증|[test_phase09_extend_records.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_extend_records.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_extend_records.py`|
|9r-f 구현과 검증|[test_phase09_extend_validation.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_extend_validation.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_extend_validation.py`|
|10j 구현과 검증|[test_phase10_choice.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_choice.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_choice.py`|
|10l 구현과 검증|[test_phase10_hybrid.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_hybrid.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_hybrid.py`|
|10i 구현과 검증|[test_phase10_jaw.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_jaw.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_jaw.py`|
|10k 구현과 검증|[test_phase10_routes.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_routes.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_routes.py`|

## 공통 문서와 저장 규칙

|용도|파일과 GitHub|로컬 절대 경로|
|---|---|---|
|공통 공개 제외 규칙|[.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|`/home/rokey/SO101-Robot-Learning/.gitignore`|
|공통 연구 근거와 재현|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|
|공통 연구 근거와 재현|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|
|공통 연구 근거와 재현|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|
|공통 연구 근거와 재현|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|
|공통 연구 근거와 재현|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|
|공통 연구 근거와 재현|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|
|공통 연구 근거와 재현|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|
|공통 연구 근거와 재현|[README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md)|`/home/rokey/SO101-Robot-Learning/README.md`|
|공통 연구 근거와 재현|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|
