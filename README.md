# SO-101 Robot Learning

## 9r-f와 10i~l · 집게 제어와 정책 선택

새 120개 배치의 [720회 물리 시험](reports/phase10_hybrid.md)에서 일반 Diffusion은 22개, 실물 가중치로 초기화한 Diffusion은 29개를 완료했습니다. 두 방법 모두 그리퍼 폐쇄 한 축만 제어했습니다. 고전 FSM은 41개, 폐쇄 전에 하위 정책을 고르는 PPO는 39개를 완료했습니다.

[비교 그래프](figures/phase10/hybrid/success.png) · [재현과 조작법](reports/phase10_hybrid_protocol.md) · [실험별 파일과 실행 버전](reports/phase10_hybrid_files.md)

Ubuntu에서 아래 명령으로 저장된 물리 궤적을 재생합니다. 스페이스바로 시작하고 숫자 1과 6으로 같은 배치의 기존 FSM과 PPO 선택기를 비교합니다.

```bash
.venv/bin/python research/phase10_hybrid_viewer.py --seed 3643026 --policy select
```

## 단일 물체 조작, 실물 가중치 전이와 강화학습

[통합 비교](reports/phase10_reinforcement_learning.md) · [실패 73건 분석](reports/phase10_generalization.md) · [물체 17종](reports/phase09_fleet.md) · [실물에서 합성으로 전이](reports/phase09_adapt_matched.md) · [강화학습과 보상](reports/phase10_reward.md) · [전체 파일](reports/phase10_files.md)

새로운 120개 배치에서 15가지 제어 방법을 비교했습니다. 기존 FSM은 38건, 관측 PPO에 대상 재확인을 추가한 방식은 39건을 완료했습니다. 두 방식 모두 엄격한 기준으로는 36건을 통과했습니다. 큐브와 통 위치가 함께 바뀐 30개에서는 어느 방법도 작업을 마치지 못했습니다. [배치별 개선과 회귀](figures/phase10/control/changes.png) · [중단 원인](figures/phase10/control/failures.png)

이전 일곱 제어기가 모두 실패한 73개 시나리오 중 3172001과 3172005에서 큐브를 집고 통에 놓은 뒤 HOME으로 돌아왔습니다. 두 시드 모두 보조 카메라로 작업 대상을 다시 확인했습니다. 같은 절차를 사용하는 가시성 규칙도 같은 궤적으로 완료했습니다. 제한적인 성공 사례를 강화학습의 고유한 개선으로 해석하지 않았습니다.

```bash
.venv/bin/python research/phase10_viewer.py --seed 3172005 --policy K
```

Kaggle의 물리 실행을 Ubuntu MuJoCo에서 재생합니다. 첫 장면에서 멈춰 시작하며 `Space`로 재생합니다. `1`로 기존 FSM의 출발 보류, `Z`로 같은 배치의 다음 제어기, `O`로 다른 복구 사례, `Q`로 오류 주입 사례, `M`으로 물체별 창을 확인합니다. [키 설명](reports/phase10_viewer.md) · [재현 방법](reports/phase10_reproduce.md)

두 물체에서는 첫 큐브를 놓고 HOME 복귀까지 14/20을 기록했습니다. 다음 물체의 하중과 빈 공간을 안전하게 확인하지 못해 두 번째 파지는 허가하지 않았습니다. [여러 물체가 있는 장면의 판정](reports/phase09_fleet_sequence.md)을 함께 참고하세요.

## 9r 실물 가중치 전이와 집게 제어

[사용자 저장 모델 40개와 후속 MuJoCo 평가](reports/phase09_adapt_grid.md) · [결과 파일과 Kaggle 버전](reports/phase09_adapt_grid_files.md)

좁은 범위의 새 장면 30개에서 고전 제어 23개, 실물 초기화 Diffusion 20개, 무작위 초기화 Diffusion 14개를 완료했습니다. 두 Diffusion 모두 합성 시연 17개로 학습했고 집게 한 축만 맡았습니다. 새로 6개를 완료했고 기존 성공을 잃은 장면은 없었습니다. 80% 완료에 필요한 시연 절감량은 아직 확인되지 않았습니다.

```bash
.venv/bin/python research/phase10_viewer.py --group gpu_test --seed 3304004 --policy diffusion_full_17_43_jaw
```

위 장면은 무작위 초기화에서 접촉이 불안정했지만 전이 후 HOME까지 마친 기록입니다. `G`로 파지 구간에 맞추고 `Space`로 재생합니다. `5`와 `6`으로 두 모델을 전환합니다.

## 앞선 연구

**[9q-g 단일 큐브 위치 일반화](reports/phase09_payload.md) · [파지 물체 진단](reports/phase09_payload_pixels.md) · [잔차 BC](reports/phase09_payload_goal.md) · [산출물 색인](reports/phase09_payload_files.md)**

같은 인양 상태에서 집게에 든 큐브가 장애물 두 개로 잡혔습니다. 중복을 분리하자 3172023은 28.83초에 안착과 HOME을 마쳤습니다. 독립 120개 배치의 완료는 기존 단일 시점 FSM 41건, 이전 9q-e 제어기 26건, 세 시점 분리 40건이었습니다.

```bash
.venv/bin/python research/phase09_payload_viewer.py
```

Kaggle 물리 기록을 일시정지 상태로 엽니다. 스페이스로 재생하고 같은 배치에서 이전 방식은 `2`, 같은 카메라의 필터 적용은 `3`, 다중 시점은 `4`, 하강 예측은 `5`로 비교합니다. `Z`로 인양 직후에 멈추고 `D`로 점군과 장애물 상자를 전환합니다.

**[9q 실제 능동 관측과 조작](reports/phase09_sight.md) · [운반 실패 원인](reports/phase09_sight_motion.md) · [9r-b 실물 정책 입력 대조](reports/phase09_domain_probe.md) · [자료와 실행 방법](reports/phase09_sight_files.md)**

로봇이 팔을 움직여 가려진 통을 확인하고 27.83초에 큐브 안착과 HOME 복귀까지 마친 배치가 있습니다. 넓은 90개에서 통 확인은 기존 58건에서 71건으로 늘었지만 완료는 13건에서 12건으로 줄어 기본 제어기를 유지했습니다. 아래 명령은 Ubuntu에서 저장한 Kaggle 물리 기록을 일시정지 상태로 엽니다. 같은 배치의 기준 FSM은 `1`, 개선 방식은 `5`, 재생은 스페이스입니다.

```bash
.venv/bin/python research/phase09_sight_viewer.py --seed 3144026 --policy E
```

**[9q 자기 가림과 관측 자세](reports/phase09_active.md) · [9r 실물·합성 정책 출처](reports/phase09_source_audit.md) · [재현과 산출물](reports/phase09_active_files.md)**

새 90개 장면에서 HOME 자세로 빈 통을 확인한 경우는 48개였습니다. 같은 장면의 깊이 영상에서 로봇만 숨기자 90개 모두 확인됐습니다. 이 대조군으로 자기 가림을 확인했고, 관측 자세까지의 안전 이동은 후속 9q-c에서 확인했습니다. 9r에서는 기존 실물 정책과 합성 시연으로 학습한 정책을 분리해 비교합니다.

**[9o 위치 일반화](reports/phase09_range.md) · [다섯 시드 재검증](reports/phase09_range_legacy.md) · [9p 독립 비교](reports/phase09_range_hybrid.md) · [통합 Viewer와 결과 파일](reports/phase09_range_files.md)**

고전 FSM은 기존 위치에서 29/30, 큐브만 옮기면 10/30, 통만 또는 양쪽을 옮기면 각각 1/30을 마쳤습니다. 별도 9p 평가에서 폐쇄 이력 보정은 기존 위치의 Goal BC를 24/30에서 29/30으로 개선했습니다. 넓은 위치에서는 네 방식 모두 0/30이었습니다.

Ubuntu에서 `./.venv/bin/python research/phase09_range_viewer.py --seed 3121008 --policy goal_history`로 Kaggle 기록을 재생합니다. 같은 배치에서 3·4로 이력 보정 전후, P로 배치, X로 종료 판정을 확인합니다. B는 실험군, M은 9c의 과거 다섯 장면, A·S는 시드를 바꿉니다.

**[9p 전용 MuJoCo Viewer](reports/phase09_goal_viewer.md)** · Ubuntu에서 `./.venv/bin/python research/phase09_goal_viewer.py`를 실행하면 FSM + ACT 100의 2963000 성공 기록으로 시작합니다. 1~7은 방식, S는 시드, G는 파지, P는 배치, X는 마지막으로 이동합니다. 5·6으로 2964001의 바닥 지지 실패와 이력 보정 후 완료를 비교하세요. Kaggle 실행 기록을 재생하며 실시간 추론은 하지 않습니다.

[Phase 9p · 목표 조건부 하이브리드 제어](reports/phase09_goal.md) · [9n 실패 원인과 축별 인계](reports/phase09_act_probe.md) · [그림·CSV·Kaggle 영상](reports/phase09_act_probe_files.md)

새 단일 큐브 12배치에서 ACT 100이 집게 폐쇄축만 맡으면 12건, BC 100은 7건을 안착하고 HOME으로 복귀했습니다. 다른 12배치에서 새 목표 조건부 BC가 하강과 폐쇄를 맡으면 고전 인양·운반까지 12건, 안착·HOME까지 7건입니다. 고전 FSM은 두 시험에서 각각 12건을 마쳤습니다. 이 결과는 제어를 분담한 범위에 한정합니다.

[9p 후속 연구](reports/phase09_goal_contact.md)에서 같은 12개 배치의 하강·폐쇄 담당을 바꿔 바닥 지지 실패를 분석했습니다. [크기별 ACT 시험](figures/phase09/goal/size.png)은 집게 폐쇄까지 확인했습니다.

[Phase 9o · 무작위 다중 물체 Pick & Place](reports/phase09_randomized.md) · [9c의 다섯 배치](figures/phase09/randomized/layouts.png) · [9n 합성 정책 결과](reports/phase09_scale.md) · [그림·CSV·코드·Kaggle 파일 위치](reports/phase09_scale_files.md)

9n 후속의 새 30개 배치에서 고전 제어는 29건을 안착하고 HOME으로 복귀했습니다. 시연 50개와 100개로 학습한 BC·ACT·Diffusion은 각 조건에서 양쪽 패드 접촉이 0/30이었습니다. 9o에서는 위치, 주변 물체, 형상, 연속 작업을 단계별로 검증합니다. 미사용 100개 배치의 최종 시험과 Phase 10은 보류 중입니다.

**9n 회귀 비교용**으로 Ubuntu에서 `./.venv/bin/python research/phase09_scale_viewer.py --speed 4`로 [저장된 단일 큐브 기록](reports/phase09_scale.md#ubuntu-viewer)을 봅니다. 1~4로 FSM·BC·ACT·Diffusion을 전환하고 T·W·F로 시점을 바꿉니다. 기존 9c의 시드 선택 재생기는 `./.venv/bin/python research/phase09_player.py`입니다.

[Phase 9n 첫 비교](reports/phase09_compare.md) · [작업 결과와 중단 원인](figures/phase09/compare/comparison.png) · [후퇴 명령과 지연](figures/phase09/compare/withdraw.png) · [실험별 파일과 Kaggle 버전](reports/phase09_compare_files.md)

같은 새 배치 30개에서 고전 FSM은 첫 시도 25건과 재관측 5건을 합쳐 30건 모두 안착과 HOME 복귀를 마쳤다. 실물 시연으로 학습한 기존 BC·ACT·Diffusion은 각각 0/30이었다. 공통 명령 감시를 추가하자 접촉 경보로 끝난 실행이 세 모델 합계 90건에서 30건으로 감소했다. 후속 합성 학습 결과는 위에 별도로 기록했다.

[Phase 9m 상태 관리와 HOME 복귀](reports/phase09_fsm.md) · [27개 상태와 전이 조건](PIPELINE.md) · [물체별 검증 범위](CAPABILITY_MATRIX.md) · [그래프·CSV·비공개 시연 색인](reports/phase09_fsm_files.md)

비공개 Kaggle CPU MuJoCo에서 정적 큐브 한 개를 빈 원형·사각 통에 놓고 복귀했다. 신규 30건 중 24건이 첫 시도에, 5건이 추가 관측 후 완료됐다. 안착을 확인한 29건 모두 HOME으로 돌아왔고 선행 품질까지 통과한 작업은 28건이다. 한 건은 출발 전 보류했다. 같은 통에 여러 개를 넣는 자동 반복과 실기 운용은 미검증이다.

[Phase 9l 후속 후퇴 안정화](reports/phase09_place_stability.md)에서 얻은 30/30과 엄격 27/30은 기존 배치의 안착 성적이다. 아래 기록은 그 이전 실험부터 보존한다.

[Phase 9l 단독 큐브 Pick & Place](reports/phase09_place.md) · [실험별 표·그래프·영상 경로](reports/phase09_place_files.md) · [카메라와 물리 판정](results/phase09-place-v1/test.csv)

MuJoCo의 빈 통 한 개와 정적 큐브 한 개에서 처음 관측한 장면을 유지했다. 새 30건 중 19건이 배치·후퇴·2초 정지까지 성공했다. 기존 폐쇄 품질까지 포함하면 17건이다. 후퇴 때 5건에서 왼쪽 패드가 큐브에 다시 닿아 자동 반복은 보류한다. 추가 모의 깊이 카메라와 바닥 하중계를 썼다.

[Phase 9k 목적지 재관측과 파지 후 경로 사전 검증](reports/phase09_path.md) · [코드·표·그래프·영상 색인](reports/phase09_path_files.md)

[Phase 9j 정적 큐브 인양과 유지](reports/phase09_lift.md) · [지표·코드·그래프·비공개 영상](reports/phase09_lift_files.md)

[물체별 기능·9j 판정](CAPABILITY_MATRIX.md) · [9h 후속 실험과 파일 색인](reports/phase09_pregrasp_files.md) · [안경 가림 분석](reports/phase09_prepose.md) · [Transformer 비교](reports/phase09_transformer.md) · [통합 시험](reports/phase09_integration.md)

[Phase 9i 정적 큐브 정밀 하강과 접촉 판정](reports/phase09_contact.md) · [코드, 지표, 그림 및 비공개 영상 위치](reports/phase09_contact_files.md)

정적 단독 큐브는 카메라 기반 접근과 집게 폐쇄 후의 접촉 판정에서 멈춘다. 다른 물체는 상단 정지까지 물체별로 검증했다. 인양과 파지 안정성은 미검증이다.

[23단계 로봇 동작](PIPELINE.md) · [기능별 검증 현황과 누락](GAP_ANALYSIS.md) · [Phase 9d~9g 검출과 접근](reports/phase09_perception.md)

[다중 객체 상세 보고서](reports/phase09_multi.md) · [실행 버전과 파일 경로](reports/phase09_multi_files.md)

[Phase 9h 이동 중 큐브 재인식과 위치 보정](reports/phase09_servo.md) · [Kaggle 버전과 파일 위치](reports/phase09_servo_files.md) · [조건별 결과표](results/phase09-servo-v1/servo_summary.csv)

[Phase 9g 접지와 경로 진단](reports/phase09_stability.md)에서 튜브 20/20, 컵 19/20, 병 18/20을 기록했습니다. 병과 컵은 상단 50mm를 기준으로 삼은 별도 시험입니다. [후속 산출물](reports/phase09_stability_files.md)

앞선 MuJoCo 연구에서 깊이 영상으로 17종의 물체와 2종의 통을 구분했습니다. 단독 접근 기준은 큐브와 케이스만 통과했습니다. 동일한 색의 두 큐브 중 지정한 쪽에 정지한 결과는 10/10입니다. 실물 검출과 파지는 검증하지 않았습니다.

초기 RGB 실험은 주황 큐브 위에서 열린 집게로 멈추는 과제였습니다. 단독 RGB는 30/30, 같은 배치에서 YOLO와 색상 확인은 29/30, 별도 통 동반 접근은 30/30이었습니다. 파지와 운반은 후속 과제입니다.

실제 SO-101 관절 상태, 제어 명령과 카메라 영상으로 로봇 학습을 연구합니다. 기존 Kaggle 분석 노트북을 보존하고 Phase별 비공개 Kaggle 실행에서 전처리, 학습 및 평가를 수행합니다. 검증된 지표와 그래프는 로컬 연구 보고서와 연결합니다. [연구 진행 상황](RESEARCH_SUMMARY.md)

## 현재 실데이터 연구

CPU 실험은 Kaggle CLI에서 자동 실행합니다. GPU 실험은 Codex가 비공개 노트북을 실행 없이 저장하고 사용자가 웹 Draft에서 시작합니다. 저장된 출력의 지표와 그래프만 회수합니다. [실행 규칙](AGENTS.md) · [실험 기록](EXPERIMENTS.md) · [채택 근거](DECISIONS.md)

[Phase 4 Dynamics](reports/phase04_dynamics_model.md)는 웹 Draft v2를 회수해 검증했습니다. 재학습 없이 저장된 지표와 Kaggle 체크포인트를 사용합니다. [Phase 5 컴퓨터 비전](reports/phase05_computer_vision.md)에서 두 카메라의 동일 시점 관측을 비교합니다.

Phase 5d의 12회 학습과 고정 후보 Test 평가를 마쳤습니다. [검증 곡선](figures/phase05/validation_sensitivity.png)에서 시드별 차이를 확인할 수 있습니다. 원래의 학습과 Test를 다시 실행하지 않습니다.

Phase 5e·5f 영상 후보 8,408개의 마스크 복원과 추적 비교를 마쳤습니다. [Phase 6 행동 복제](reports/phase06_behavior_cloning.md)에서 21개 학습 결과를 회수하고 고정한 후보를 Test 4개 에피소드에서 비교했습니다. 관절 이력에 두 카메라를 더하자 전체 명령 RMSE는 4.80% 줄고 팔 5축 오차는 1.77% 늘었습니다.

[Phase 7 ACT](reports/phase07_act.md)에서는 두 T4의 24개 학습과 최종 Test 검증을 마쳤습니다. CVAE를 제거한 K=8 모델의 6시점 RMSE가 0.134659로 시점별 Ridge보다 1.89% 낮았습니다. 팔 오차는 6.51% 높아 Ridge도 유지합니다.

[Phase 8 Diffusion Policy](reports/phase08_diffusion_policy.md)의 기본 학습 12건을 검증했습니다. 관절 이력 모델의 Validation RMSE가 0.205266으로 확산 모델 중 가장 낮았습니다. 같은 명령에서 ACT는 0.140272였습니다.

[8c 잔차 블록 활성함수 비교](reports/phase08_activation.md)에서 GELU가 세 시드 모두 SiLU보다 낮은 Validation RMSE를 기록했습니다. 평균 0.205266에서 0.203784로 0.72% 감소해 다음 최적화의 기준으로 정했습니다.

[8d 비교](reports/phase08_optimization.md)에서 Adam 0.001의 Validation RMSE가 0.199891이었습니다. 이후 최적화는 전체 학습 뒤로 미뤘습니다.

**[Phase 9 전체 Train 학습](reports/phase09_mujoco.md)** · Kaggle CPU에서 관절 Train 3,493개 시연·1,974,306프레임과 영상 Train 34개 시연·23,289쌍의 30Hz 입력을 준비했습니다. 전체 관절 Ridge H8의 Validation RMSE는 0.084735였습니다. 과거 모델 6개의 복원 검사를 통과했습니다.

[Phase 9b 전체 학습 결과](reports/phase09_mujoco.md)에서 관절 BC와 영상 BC의 최저 Validation RMSE는 각각 0.062411과 0.057646입니다. 영상 BC는 8 epoch 이후 과적합 징후가 나타났고 영상 Diffusion은 14 epoch에서 0.092996으로 최저였습니다. [실제 학습 곡선](figures/phase09/full_learning.png)과 [화면에서 복구한 지표](results/phase09-full-gpu-v3/rendered_metrics.json)를 보존했습니다. v3에서 가중치가 마운트되지 않아 Test와 MuJoCo 평가는 보류했습니다.

[영상 Diffusion 30 epoch 실험](figures/phase09/epochs.png)에서는 29 epoch가 최저점이었습니다. [전체 영상 BC와 혼합한 결과](reports/phase09_hybrid.md)에서 BC 80%와 Diffusion 20%가 BC 단독 대비 30Hz 첫 명령 검증 RMSE를 0.057666에서 0.056731로 1.62% 줄였습니다. 추론 p95는 1.76ms에서 20.70ms로 증가했습니다.

[GPU v2 저장본](https://www.kaggle.com/code/geekdele/so101-phase09-bc-hybrid/versions/2) · [학습 및 혼합 그래프](figures/phase09/hybrid.png) · [평가 지표](results/phase09-bc-hybrid-v2/hybrid.json) · [모델 참조 및 비율](results/phase09-bc-hybrid-v2/policy.json)

[저장본 복원과 명령 변화 검증](figures/phase09/hybrid_replay.png)에서 혼합의 명령 차분 RMSE가 BC보다 1.02% 높았습니다. 30Hz 제어 검증은 BC 8 epoch를 첫 후보로 삼습니다. 저장한 가중치는 Kaggle에 유지하며 이번 비교를 위해 다시 학습할 필요는 없습니다.

## Phase 9c · 학습한 정책의 MuJoCo 결과 보기

프로젝트 루트에서 아래 명령을 실행합니다. 현재 로컬 Linux 가상 환경에는 MuJoCo 3.3.7, NumPy, Pillow와 Tk가 설치돼 있습니다. EGL과 [SO-101 시뮬레이션 자산](https://huggingface.co/lerobot/so101-tabletop-mujoco/tree/4684f500b94d07194f2c860314c4e27cb9349e8c)의 해당 리비전이 로컬 Hugging Face 기본 캐시에 필요합니다.

```sh
./.venv/bin/python research/phase09_player.py
```

- **배치 시드**에서 11·23·37·53·71을 고릅니다. 원통형 통과 안경·큐브·파란 원통·노란 블록의 초기 위치가 바뀝니다.
- **모델**에서 BC, Diffusion, 80 대 20 혼합, 초기 ACT를 선택하면 같은 시점에 멈춰 비교할 수 있습니다. 물체 이름을 누르면 손과 물체의 중심이 가장 가까웠던 시점으로 이동합니다. 스페이스로 재생·정지하고 방향키로 한 프레임씩 이동합니다.
- [학습 정책 평가](reports/phase09_simulation.md)에서 네 정책 모두 0/5였습니다. Kaggle에서 정책이 매번 새 영상과 관절 이력으로 직접 만든 동작을 로컬에서 재생합니다. 가중치 다운로드나 실기 연결은 없습니다. 별도의 사각 통 역기구학 시연은 실행 명령 끝에 `--ik`를 붙입니다.

## 기존 시뮬레이션 스모크 도구

아래 명령은 과거 시뮬레이션 프로젝트의 운영 기록입니다. 현재 실데이터 연구는 위 절차를 따릅니다.

로컬 관리 도구는 Python 3.12 표준 라이브러리, GNU Make, 인증된 Kaggle CLI 2.2.5를 사용합니다.

```bash
make test
make quota
make status
make preflight
make smoke
make dataset-list
make dataset-sync
```

`make smoke`, `make submit`, `make resume`, `make dataset-sync`, `make dataset-mount`의 기본 동작은 Dry Run입니다. `EXECUTE=1`은 지속 권한과 최신 상태·예산 검사에 따라 Batch를 시작합니다. `CHECKED=1`은 별도로 확인한 웹 세션 상태를 기록하는 옵션입니다. `make preflight`는 조건을 충족하지 않으면 종료 코드 2를 반환합니다. 예산 초과, 결제, 영구 삭제, 비공개 산출물 공개, 핵심 설계 변경과 실기 제어는 사용자 승인 대상입니다.

```bash
make smoke LOCAL=1 LOCAL_OUT=results/local/phase0-recheck
make status RUN=phase0-smoke-001
make monitor RUN=phase0-smoke-001
make collect RUN=phase0-smoke-001
make report
```

로컬 스모크는 Python 가상환경에 버전이 고정된 의존성을 설치하고 시뮬레이터 소스와 메시만 받습니다. 모니터링과 수집은 제출에 성공해 생성된 버전별 영수증을 사용합니다.

| 문서 | 내용 |
|---|---|
| [DESIGN.md](DESIGN.md) | 원본 분석, 연구 단계, 평가 정의 |
| [AGENTS.md](AGENTS.md) | Kaggle 실행 및 한국어 연구 보고 원칙 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 관측 결과와 실험 추적 방법 |
| [DECISIONS.md](DECISIONS.md) | 알고리즘 비교 기준 및 채택 근거 |
| [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md) | 단계별 진행 상황과 보고서 |
| [세션 관리](docs/KAGGLE_SESSION_MANAGEMENT.md) | 승인, 예산, 장애 진단, 체크포인트와 재개 |
| [데이터 관리](docs/DATASET_MANAGEMENT.md) | CPU 게시, 데이터 재사용, 버전과 무결성 검증 |

## MuJoCo 재생 CSV와 rosbag2

재생 CSV는 모델과 시드에 관계없이 모두 `results/phase09_playback/`에 저장됩니다. 파일 이름은 `playback_bc_F_seed_11_20261217_224840_834020.csv`처럼 모델·실험 조건·시드·시각을 담습니다. **CSV 폴더**를 누르면 저장 폴더를 엽니다. `--csv-dir`로 저장 위치를 바꿔도 기존 센서 원본 경로는 유지됩니다. 일시정지 후 재개하면 같은 파일에 이어 쓰고, 위치 이동·모델 변경·시드 변경 후 재생하면 새 파일을 만듭니다. 표시가 건너뛴 프레임도 30Hz 기준으로 보존합니다.

이 작업 공간의 `results/phase09_telemetry/<모델>/seed_<번호>/`에는 기존 측정 CSV가 있습니다. 새로 복제한 환경에서는 [비공개 분석 출력](https://www.kaggle.com/code/geekdele/so101-phase09-bag-report/versions/1)의 `bc_seed_11_csv.zip` 등을 해당 폴더에 풀면 명령·토크·접촉력도 재생 CSV에 포함됩니다. 별도 CSV가 없을 때는 기존 그래프에 들어 있는 관절과 물체 자세만 기록합니다. [Kaggle 파일과 토픽 안내](reports/phase09_telemetry.md)

## Phase 9c 제어 실험

[첫 33ms 명령을 바꾼 실험과 시연 재생](reports/phase09_response.md)에서 네 정책의 관절 이력 의존성, 팔과 그리퍼의 응답, 접근과 파지 실패를 확인할 수 있습니다. [개입 그래프](figures/phase09/pulse.png) · [접근 거리 그래프](figures/phase09/approach.png) · [모델별 수치](results/phase09-pulse-v1/pulse.csv)


**실험 조건**에서 원래 정책과 응답 보정을 고를 수 있습니다. 현재 작업 공간에서 `./.venv/bin/python research/phase09_player.py --condition F --play`는 BC 팔 지연 3프레임·감쇠 4배를 한 번 재생합니다. J는 그리퍼 힘 제한만 2배로 바꾼 조건입니다. 첫 명령 0~100%의 네 구간은 자동으로 0.05배속이 됩니다. [제어 기록 준비와 CSV 열](reports/phase09_telemetry.md#제어-실험-재생)을 참고하세요. 재생 데이터가 없는 조건은 표시하지 않습니다.
