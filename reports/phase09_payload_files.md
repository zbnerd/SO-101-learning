# 9q-e 후속·9q-f·9q-g 산출물 색인

[연구 결론](phase09_payload.md) · 기준 커밋 [3847518](https://github.com/zbnerd/SO-101-learning/commit/38475184a9740452431f4b0f641b070b8192e550)

## 비공개 Kaggle CPU 실행본

모든 링크는 해당 계정에서 접근한다. 출력 경로는 각 버전의 작업 디렉터리 기준이다. GPU 실행과 재학습용 원본 배포는 하지 않았다.

| 실행본 | 용도 | 주요 출력 경로 |
|---|---|---|
| [payload-id v1](https://www.kaggle.com/code/geekdele/so101-phase09-payload-id/versions/1) | 첫 진단 중 MuJoCo import 오류 | `/kaggle/working/` · `실패 로그만 보존` |
| [payload-pixels v1](https://www.kaggle.com/code/geekdele/so101-phase09-payload-pixels/versions/1) | 동일 자세 시점 교체와 분할 | `/kaggle/working/` · `trials.csv, views.csv, parts.csv, id_<seed>_<camera>.npz` |
| [payload-link v1](https://www.kaggle.com/code/geekdele/so101-phase09-payload-link/versions/1) | 하강 거부 형상 | `/kaggle/working/` · `trials.csv, witness.csv, options.csv` |
| [payload-guard v1](https://www.kaggle.com/code/geekdele/so101-phase09-payload-guard/versions/1) | 개발 음성 대조 | `/kaggle/working/` · `trials.csv, controls.csv` |
| [payload-safety v1](https://www.kaggle.com/code/geekdele/so101-phase09-payload-safety/versions/1) | 독립 음성 대조 | `/kaggle/working/` · `trials.csv, controls.csv` |
| [payload-expert v1](https://www.kaggle.com/code/geekdele/so101-phase09-payload-expert/versions/1) | 전문가 구간 | `/kaggle/working/` · `experts.csv, expert_<seed>.npz` |
| [payload-ridge v1](https://www.kaggle.com/code/geekdele/so101-phase09-payload-ridge/versions/1) | 모델 선택 | `/kaggle/working/` · `features.csv, errors.csv, selection.csv, local_bc.npz` |
| [payload-pixels v2](https://www.kaggle.com/code/geekdele/so101-phase09-payload-pixels/versions/2) | 후속 하강·개발·동결·독립 및 회귀 | `/kaggle/working/` · `freeze.json, runtime.json, {links_,pilot_,빈 접두사}{trials,events,plans,readings}.csv, replay.zip, full.zip` |

진단 깊이·원본 영상, 모델, 원래 600 Hz 명령 및 전해상도 깊이는 비공개 출력에 남긴다. `sources.json`과 `runs.json`에 코드·입력·출력 검증 정보를 담았다. v1과 v2는 버전 번호로 구분한다. `payload-preview`는 신규 노트북 생성 제한으로 실행본을 만들지 못했다.

## 저장소 파일

링크는 GitHub의 main 파일을 가리킨다. 절대 경로는 Ubuntu 연구 환경 기준이다.

### 공통 문서와 저장 규칙

| 용도 | GitHub | 로컬 절대 경로 |
|---|---|---|
| 새 지표와 그림 저장 범위 | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) | `/home/rokey/SO101-Robot-Learning/.gitignore` |
| 연구 운영 범위 | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) | `/home/rokey/SO101-Robot-Learning/AGENTS.md` |
| 기능 검증 범위 | [CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) | `/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md` |
| 채택 판단 | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` |
| 연구 설계 | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) | `/home/rokey/SO101-Robot-Learning/DESIGN.md` |
| 실험 이력 | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` |
| 미해결 과제 | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` |
| 입출력 변경 | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` |
| 실행 안내 | [README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) | `/home/rokey/SO101-Robot-Learning/README.md` |
| 진행 상황 | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` |

### 보고서

| 용도 | GitHub | 로컬 절대 경로 |
|---|---|---|
| 독립 통합 평가와 재생 안내 | [phase09_payload.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_payload.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_payload.md` |
| 버전과 파일별 경로 | [phase09_payload_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_payload_files.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_payload_files.md` |
| 파지 물체와 외부 점유 분리 | [phase09_payload_filter.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_payload_filter.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_payload_filter.md` |
| Goal BC 데이터와 오차 | [phase09_payload_goal.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_payload_goal.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_payload_goal.md` |
| 링크 간섭과 사전 검사 | [phase09_payload_motion.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_payload_motion.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_payload_motion.md` |
| 자기 장애물 진단 | [phase09_payload_pixels.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_payload_pixels.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_payload_pixels.md` |
| 카메라 역할 비교 | [phase09_payload_roles.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_payload_roles.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_payload_roles.md` |

### 구현

| 용도 | GitHub | 로컬 절대 경로 |
|---|---|---|
| 노트북·물리 기록·해시 검증 | [phase09_payload_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_archive.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_archive.py` |
| 점군과 추정 표면 | [phase09_payload_cloud.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_cloud.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_cloud.py` |
| 전문가 구간 수집 | [phase09_payload_data.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_data.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_data.py` |
| 개발 검증과 동결 및 물리 평가 | [phase09_payload_eval.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_eval.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_eval.py` |
| 선형·Ridge 후보 학습 | [phase09_payload_fit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_fit.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_fit.py` |
| 픽셀 출처 감사 | [phase09_payload_id.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_id.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_id.py` |
| 기존 네 거부 재현 | [phase09_payload_link.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_link.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_link.py` |
| 공통 분리면과 하강 예측 | [phase09_payload_motion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_motion.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_motion.py` |
| 센서와 외부 물체 음성 대조 | [phase09_payload_negative.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_negative.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_negative.py` |
| 비공개 CPU 실행본 작성 | [phase09_payload_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_notebook.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_notebook.py` |
| 장면 배정과 지문 | [phase09_payload_protocol.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_protocol.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_protocol.py` |
| 결과 집계와 그래프 | [phase09_payload_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_report.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_report.py` |
| FSM과 위임 연결 | [phase09_payload_task.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_task.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_task.py` |
| Ubuntu 3D 재생 | [phase09_payload_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_payload_viewer.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_payload_viewer.py` |

### 자동 검증

| 용도 | GitHub | 로컬 절대 경로 |
|---|---|---|
| 안전·분할·회귀·기록 | [test_phase09_payload.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_payload.py) | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_payload.py` |

### 실험별 기록

| 용도 | GitHub | 로컬 절대 경로 |
|---|---|---|
| 필터 대조 통계 | [ablation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/ablation.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/ablation.csv` |
| 비용·거리·오차 | [costs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/costs.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/costs.csv` |
| 개발 결과 요약 | [diagnosis.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/diagnosis.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/diagnosis.json` |
| 개별 판정과 오차 | [diagnostics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/diagnostics.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/diagnostics.csv` |
| FSM 상태 기록 | [events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/events.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/events.csv` |
| 대표 기록 | [example.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/example.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/example.json` |
| expert · 훈련·검증·예측 시도와 사용 여부 | [expert_experts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/expert_experts.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/expert_experts.csv` |
| 실패 원인과 시드 | [failures.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/failures.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/failures.csv` |
| guard · 조건별 위험 판정 | [guard_controls.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/guard_controls.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/guard_controls.csv` |
| guard · 성공·실패가 포함된 실행 기록 | [guard_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/guard_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/guard_trials.csv` |
| link · 대체 경로별 예측 | [link_options.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/link_options.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/link_options.csv` |
| link · 성공·실패가 포함된 실행 기록 | [link_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/link_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/link_trials.csv` |
| link · 거부 형상 확인 | [link_witness.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/link_witness.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/link_witness.csv` |
| links · FSM 상태 기록 | [links_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/links_events.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/links_events.csv` |
| links · 경로별 신청과 판정 | [links_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/links_plans.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/links_plans.csv` |
| links · 시점과 통 관측 | [links_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/links_readings.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/links_readings.csv` |
| links · 성공·실패가 포함된 실행 기록 | [links_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/links_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/links_trials.csv` |
| 동일 장면의 성공·실패 전환 | [pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/pairs.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/pairs.csv` |
| pilot · FSM 상태 기록 | [pilot_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/pilot_events.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/pilot_events.csv` |
| pilot · 경로별 신청과 판정 | [pilot_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/pilot_plans.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/pilot_plans.csv` |
| pilot · 시점과 통 관측 | [pilot_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/pilot_readings.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/pilot_readings.csv` |
| pilot · 성공·실패가 포함된 실행 기록 | [pilot_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/pilot_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/pilot_trials.csv` |
| pixels · 검출 출처와 간격 | [pixels_parts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/pixels_parts.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/pixels_parts.csv` |
| pixels · 성공·실패가 포함된 실행 기록 | [pixels_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/pixels_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/pixels_trials.csv` |
| pixels · 카메라별 판정 | [pixels_views.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/pixels_views.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/pixels_views.csv` |
| 경로별 신청과 판정 | [plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/plans.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/plans.csv` |
| 기존 성공을 잃은 사례 | [previous_losses.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/previous_losses.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/previous_losses.csv` |
| 기존 인양과 카메라 선택 | [previous_views.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/previous_views.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/previous_views.csv` |
| 시점과 통 관측 | [readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/readings.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/readings.csv` |
| 기존 10개 시드 | [regression.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/regression.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/regression.csv` |
| ridge · 모델 간 명령 오차 | [ridge_errors.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/ridge_errors.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/ridge_errors.csv` |
| ridge · 입력 분포 | [ridge_features.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/ridge_features.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/ridge_features.csv` |
| ridge · 검증 후보와 오차 | [ridge_selection.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/ridge_selection.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/ridge_selection.csv` |
| 카메라 역할 비교 | [roles.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/roles.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/roles.csv` |
| 동결·버전·재생 해시 | [runs.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/runs.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/runs.json` |
| safety · 조건별 위험 판정 | [safety_controls.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/safety_controls.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/safety_controls.csv` |
| safety · 성공·실패가 포함된 실행 기록 | [safety_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/safety_trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/safety_trials.csv` |
| 입력별 예측 오차 | [scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/scores.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/scores.csv` |
| 선행 6개 실행본과 해시 | [sources.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/sources.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/sources.json` |
| 진입별 조건부·전체 비율 | [stages.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/stages.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/stages.csv` |
| 전체 및 분포별 요약 | [summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/summary.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/summary.json` |
| 상태별 물리 시간과 연산 시간 | [timing.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/timing.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/timing.csv` |
| 성공·실패가 포함된 실행 기록 | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-payload-v1/trials.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-payload-v1/trials.csv` |

### 그림과 재생 기록

| 용도 | GitHub | 로컬 절대 경로 |
|---|---|---|
| 점군과 상자 전후 | [cloud.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/cloud.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/cloud.png` |
| 완료율과 신뢰구간 | [completion.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/completion.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/completion.png` |
| 모델 간 명령 오차 | [errors.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/errors.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/errors.png` |
| 입력 분포 | [features.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/features.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/features.png` |
| 검출 출처와 안전 대조 | [safety.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/safety.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/safety.png` |
| 시작 좌표별 완료율 | [space.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/space.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/space.png` |
| 검증한 30 Hz 궤적 조각 0 | [tracks0.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/tracks0.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/tracks0.zip` |
| 검증한 30 Hz 궤적 조각 1 | [tracks1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/tracks1.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/tracks1.zip` |
| 검증한 30 Hz 궤적 조각 2 | [tracks2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/tracks2.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/tracks2.zip` |
| 검증한 30 Hz 궤적 조각 3 | [tracks3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/tracks3.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/tracks3.zip` |
| 검증한 30 Hz 궤적 조각 4 | [tracks4.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/tracks4.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/tracks4.zip` |
| 검증한 30 Hz 궤적 조각 5 | [tracks5.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/tracks5.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/tracks5.zip` |
| 검증한 30 Hz 궤적 조각 6 | [tracks6.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/tracks6.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/tracks6.zip` |
| 검증한 30 Hz 궤적 조각 7 | [tracks7.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/payload/tracks7.zip) | `/home/rokey/SO101-Robot-Learning/figures/phase09/payload/tracks7.zip` |
