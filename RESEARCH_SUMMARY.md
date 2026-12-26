# SO-101 실데이터 연구 요약

| Phase | 상태 | 핵심 결과 |
|---|---|---|
| 1 PCA | Kaggle CPU 검증 완료, 조건부 채택 | 6→5차원에서 Train 설명 분산 98.49%, Test 표준화 RMSE 0.1210. 평균 자세 대비 87.76% 감소. 두 관절의 원래 스케일 오차로 실기 적용은 추가 검증 필요. |
| 2 군집화 | Kaggle CPU 검증 완료, 탐색용 조건부 채택 | Test Silhouette 자세 K-means 0.3121, 행동 MiniBatch K-means 0.3084. 현재 DBSCAN 설정 기각. |
| 3 Autoencoder | 웹 Draft에서 T4 x2 DDP 학습 완료, v3 출력 검증 | 4차원 비선형 AE를 복원용으로 조건부 채택. Test RMSE 0.175755로 같은 차원의 PCA 대비 43.80% 감소. 5차원 PCA는 0.121032. Pan과 Wrist Roll 오차 증가로 제어 입력은 6차원 유지. |
| 4 Dynamics | T4 x2 비교 완료. 전체 6축 1초 예측에 MLP H=8 조건부 채택 | Test 30스텝 RMSE 0.039541로 Ridge H=8보다 14.41% 감소. 그리퍼를 제외한 팔 5축은 오히려 22.04% 증가. CPU 재로드에서 MLP·LSTM은 통과했고 Transformer는 허용치 초과. |
| 5a~5d 컴퓨터 비전 | 43개 에피소드·28,974쌍 정합성 확인, 5d 분산학습과 고정 Test 평가 완료 | 양쪽 CNN은 3개 시드 중 1개에서만 후반 Train 감소·Validation 악화. Dropout 0.2는 후반 Validation RMSE를 14.33% 줄였지만 그리퍼 Test에서 기본 1.647 대비 1.732로 5.16% 높았다. 일반화 효과는 추가 검증 필요. 5c ViT의 CPU 재현 오차는 기준 초과. |
| 5e~5f 검출·분할·추적 | 두 T4의 1,292장 추론과 8,408개 마스크 복원 확인 | 인접 프레임 ID 연결률의 클립 평균은 상단 93.73%, 손목 71.41%. 상단 15프레임 ID 115개 중 87개는 중심 반경 5px 이내였다. 독립 라벨과 좌표 보정값이 없어 탐색용으로 한정한다. |
| 6 행동 복제 | [T4 두 장에서 21개 학습 및 CPU Test 완료](reports/phase06_behavior_cloning.md) | 단일 지시의 5Hz 관측 444개에서 H8 MLP 대비 H8 + CNN의 Test RMSE가 0.070412에서 0.067031로 4.80% 감소했다. 그리퍼 7.10% 개선, 팔 1.77% 악화. 오프라인 비교용으로 조건부 채택했다. |
| 7 ACT | [24개 학습과 고정 Test 평가 완료](reports/phase07_act.md) | 5Hz 관측에서 30Hz 명령 6개씩 평가했다. CVAE 제거 K=8은 Test RMSE 0.134659로 Ridge 대비 1.89%, BC 반복 대비 8.29% 감소했다. Ridge 대비 팔은 6.51% 악화해 오프라인 비교용으로 조건부 채택했다. |
| 8a~8b Diffusion Policy | [T4 두 장에서 12개 학습 및 검증 완료](reports/phase08_diffusion_policy.md) | H8 관절 전용 모델의 8회 복원 Validation RMSE 0.205266, p95 17.583ms. ACT 대비 오차가 46.33% 높아 내부 비교용으로만 채택했다. 4회 복원은 0.199095, 8.724ms였다. |
| 8c 활성함수 비교 | [9개 신규 학습 및 SiLU 3개 대조 완료](reports/phase08_activation.md) | GELU의 Validation RMSE 0.203784로 SiLU 대비 0.72% 감소. 세 시드 모두 개선했으나 p95는 0.128ms 늘었다. 후속 비교용 조건부 채택. |
| 8d 학습률과 옵티마이저 | [GPU v2 검증 완료](reports/phase08_optimization.md) | Adam 0.001의 Validation RMSE 0.199891, 8c 대비 1.91% 개선. 같은 학습률 AdamW 대비 개선은 0.26%로 작아 관절 확산 모델용 조건부 채택. 추가 최적화는 전체 학습 후로 연기했다. |
| 9a 전체 입력 검증 | [현재 보유분 검증 완료](reports/phase09_mujoco.md) | Train 관절 3,493개·1,974,306프레임, 두 카메라 34개·23,289쌍 전체를 30Hz로 준비했다. 영상의 장면 수와 단일 지시 제약은 유지된다. |
| 9b 전체 학습 | [T4 두 장에서 6개 모델 학습 확인](reports/phase09_mujoco.md) | 같은 30Hz 검증 시점에서 관절 BC 0.062411, 영상 BC 0.057646이 각 입력 조건의 최저 RMSE였다. 영상 BC는 8 epoch 이후 검증 오차가 4회 연속 증가했다. [가중치 마운트 검사](results/phase09-artifacts-v1/artifacts.json)에서 6개 모두 미확인이다. |
| 9b 영상 Diffusion 학습 기간 | [30 epoch 학습](figures/phase09/epochs.png) 및 [저장본 복원 검증](results/phase09-diffusion-replay-v1/diffusion_replay.json) | 같은 실행의 14→30 epoch에서 0.092990→0.079625로 14.37% 개선했다. 29 epoch의 0.078030을 확산 후보로 조건부 채택했다. |
| 9b BC + Diffusion | [전체 영상 BC 복원과 혼합 비교](reports/phase09_hybrid.md) · [학습 곡선](figures/phase09/hybrid.png) | BC 8 epoch 0.057666, BC 80% + Diffusion 20% 0.056731. 첫 명령 RMSE는 1.62% 개선됐고 p95는 1.76→20.70ms로 늘었다. 5개 검증 시연 중 4개에서 개선됐다. |
| 9b 저장본 복원 | [Kaggle CPU 검증](results/phase09-hybrid-replay-v1/hybrid_replay.json) · [변화량 비교](figures/phase09/hybrid_replay.png) | BC와 혼합의 명령 차분 RMSE는 0.038545와 0.038939였다. 변화량 오차와 지연을 고려해 BC를 제어 검증의 첫 후보로 유지한다. |
| 9c MuJoCo 환경 | [무부하 재생과 IK 대조](reports/phase09_simulation.md) | 기록 재생에서 추가 시차 4프레임으로 검증 RMSE가 3.045°에서 1.549°로 감소했다. 좌표를 아는 IK의 사각 통 성공 3/5는 학습 모델 평가에서 제외한다. |
| 9c 학습 정책 | [원통형 통 폐루프 평가](reports/phase09_simulation.md) | BC·Diffusion·80 대 20 혼합·초기 ACT 각각 0/5. BC 첫 3초의 과거 변위를 0으로 입력하자 팔 각도 변화 RMS가 6.921°에서 0.517°로 감소했다. 작업 성공 개선은 미확인이다. |
| 9d~9g 검출·지정·접근 | [정적 합성 장면 부분 검증](reports/phase09_multi.md) | 단독 17종 중 2종 통과, 복수 중 큐브 9/10, 같은 색 큐브의 좌우 ID 10/10. 실제 생활용품 일반화는 미검증. |

[시드별 Validation 민감도](figures/phase05/validation_sensitivity.png) · [고정 후보 Test 비교](figures/phase05/gripper_test.png)

[BC 학습 곡선](figures/phase06/bc_learning.png) · [BC Test 비교](figures/phase06/bc_test.png) · [시점별 명령 오차](figures/phase07/chunks.png)

[ACT 학습 곡선](figures/phase07/act_learning.png) · [ACT Test 비교](figures/phase07/act_test.png) · [확산 모델 CPU 검사](results/phase08-diffusion-check-v1/diffusion_check.json)

[확산 모델 학습 곡선](figures/phase08/diffusion_learning.png) · [활성함수 검사 결과](results/phase08-activation-check-v1/activation_check.json)

[활성함수 비교 그래프](figures/phase08/activation_learning.png) · [학습률·옵티마이저 검사](results/phase08-optimization-check-v1/optimization_check.json)

[학습률·옵티마이저 비교](figures/phase08/optimization_learning.png) · [30Hz 전체 관절 그래프](figures/phase09/joint_controls.png) · [영상 시점 관절 기준선](figures/phase09/video_controls.png)

**학습 규모** · 6~8의 5Hz Train 관측은 3,827개였다. 9b 영상 Train은 같은 34개 시연에서 30Hz 23,289시점으로 6.09배 늘었다. 관절 Train은 919개 작업 ID의 1,974,306시점이다. 두 표본은 일부가 겹쳐 합산하지 않는다. [6개 곡선](figures/phase09/full_learning.png) · [78개 epoch와 최종 비교표](results/phase09-full-gpu-v3/rendered_metrics.json)

기존 Kaggle 분석본 v4 분할 코드로 4,367개 에피소드와 2,465,943프레임의 분할을 재현했다. 각 분할의 에피소드·프레임·영상 후보 집계가 기존 보고와 일치하며 중복 검사를 통과했다. 고정 ID와 PCA 파라미터는 `geekdele/so101-phase01-pca/1` 출력에 보관한다. 후속 실험에서 이 ID를 사용한다.

[Phase 1 상세 보고서](reports/phase01_pca.md) · [Phase 2 상세 보고서](reports/phase02_clustering.md) · [Phase 3 상세 보고서](reports/phase03_autoencoder.md) · [Phase 4 상세 보고서](reports/phase04_dynamics_model.md) · [Phase 5 상세 보고서](reports/phase05_computer_vision.md) · [실험 기록](EXPERIMENTS.md) · [채택 근거](DECISIONS.md)

[Phase 9c의 실패 기록](reports/phase09_telemetry.md) · MuJoCo rosbag2 20개, 28,800개 명령, 두 카메라 영상과 CSV를 보존했다. 양 턱의 물체 법선력이 동시에 양수였던 때는 총 4시점이었다. 모델 개선 시 최초 실패와 같은 배치에서 비교한다.

[Phase 9c 응답과 초기 증폭](reports/phase09_response.md) · 첫 팔 명령만 절반으로 줄이면 두 번째 목표 거리가 20/20회 작아졌다. 이력만 절반으로 바꿔도 33.64% 감소했다. 첫 명령을 0으로 둬도 네 구간 내 최고 속도 초과는 20/20이었다. 팔 응답을 시연에 맞추면 초기 수평 이탈이 줄었으나 BC 파지는 0/20이다. 그리퍼 응답을 빠르게 하면 닫힘이 더 일찍 나타났다. [첫 명령과 이력 비교](figures/phase09/pulse.png) · [접근과 닫힘](figures/phase09/approach.png)

[Phase 9c BC 진동](reports/phase09_spectrum.md) · 팔 지연만 추가한 G에서 5/5배치에 약 6Hz 진동이 생겼다. 감쇠를 키운 F에서도 남아 현재 폐루프의 3프레임 지연을 기각했다. 팔 이력을 지우자 첫 10초의 6Hz 부근 속도 RMS가 F에서 99.6%, G에서 11.9% 감소했다. 팔 이력의 영향은 감쇠에 따라 달랐다. [비교 그래프](figures/phase09/spectrum.png) · [결정 근거](DECISIONS.md)

[Phase 9c 하한 진입 전 비교](reports/phase09_prelimit.md) · 두 실행 중 먼저 어깨 하한에 접근한 시점 직전까지만 봐도 팔 이력을 지운 쪽의 가속도 RMS가 A 90.3%, C 91.1% 낮았다. 초기 움직임은 작아졌지만 10초 동안 하한에 오래 머물러 제어 적용은 기각했다. [그래프](figures/phase09/prelimit.png)

[Phase 9c 손목 진단](reports/phase09_wrist.md) · 팔꿈치 관측이 손목 하강을 지속시키는 데 영향을 줬다. 입력을 고정하면 다른 축이 한계에 접근했다. [주황 큐브 접근 기준선](reports/phase09_hover.md) · 별도 색상 검출과 k-NN 회귀를 사용해 새로운 단독 배치 30/30회에서 집게를 열고 큐브 중심 5cm 위에 0.5초 정지했다. 부재·가림 45회 접근 0회. 기존 정책의 파지와 실제 로봇 성능은 미검증이다.

[Phase 9d~9g · 검출과 접근](reports/phase09_perception.md) · [23단계](PIPELINE.md) · [누락과 검증 범위](GAP_ANALYSIS.md). 고정 상단 RGB의 두 클래스 검출 mAP50:95는 RGB 0.273, 경량 YOLO 0.716이었다. 단독 접근은 기존 30/30을 유지한다. 새 방식은 같은 배치 29/30, 통이 있는 별도 배치 30/30에서 큐브 위에 멈췄다. 위험 장면 150장의 오허가 0건은 정적 검사 결과다. 가림 판별, 미지 높이, 이동 중 보정, 파지·운반과 복구가 남아 있다. Phase 10은 보류했다.
## 2026-12-18 · 다중 객체를 구분하고 접근할 수 있는 범위

[물체 후보](results/phase09-multi-v1/observations.csv) · [상세 보고서](reports/phase09_multi.md) · [기능별 현황](GAP_ANALYSIS.md) · [모든 경로](reports/phase09_multi_files.md)

- 관절 4,367개 시연 중 상단 43, 손목 45, 양쪽 정합 43개다. 59,096장 전체 수치 검사와 262장 육안 판독으로 실제 등장 후보를 기록했다. 전수 물체 라벨은 없다.
- [17종과 통 2종](figures/phase09/multi_catalog.png)을 확장했다. [기본 검출](figures/phase09/multi_detection.png)은 깊이 기반 671/671이지만 뚜껑 펜은 4/16이다. 미지 클래스 6/48을 오인했다. 두 다중 클래스 YOLO는 이전 큐브 Test에서 0/180이어서 기존 전용 모델을 대체하지 않는다.
- [정지 과제](figures/phase09/multi_reach.png)는 단독 112/190, 통과한 2종의 복수 환경 16/20이다. 같은 색 큐브 두 개 중 좌우로 지정한 개체에 10/10회 정지했다. 고정 합성 환경의 제한된 결과다. 펜과 튜브의 자체 이동과 높은 물체의 경로 검사 실패가 남아 있다. 9d~9g를 유지하며 하강·파지·강화학습으로 전환하지 않았다.
## 2026-12-18 · Phase 9g 물체별 실패 분리

[보고서](reports/phase09_stability.md) · [그래프와 결과 경로](reports/phase09_stability_files.md) · [설계](DESIGN.md)

- 정지한 팔에서도 발생한 펜과 튜브의 하강·구름은 다중 접촉과 구름 저항을 같이 적용해 독립 40/40회 2mm 이내로 억제했다. 실제 이동에서 튜브 20/20, 펜 16/20, 큐브 18/20이다. 펜 4회는 가림 의심 보류로 남았다.
- 기존 경로 거부 37건은 집게 34건, 어깨 3건이었다. 새로운 상단 목표로 컵 19/20, 병은 기울기 후속 짝비교에서 12/20→18/20이다. 이 결과를 기존 중심 과제의 성공으로 합산하지 않는다.
- 정지 관측에서 색 렌더를 생략하면 102/102쌍의 출력이 같았고 p95가 237.48→96.72ms로 줄었다. 인식과 30Hz 제어의 시간 분리가 필요하다. 정밀 하강·파지나 GPU 재학습은 수행하지 않았다.

## Phase 9h · 이동 중 관측과 열린 집게의 위치 보정

[상세 보고서](reports/phase09_servo.md) · [조건별 성적](figures/phase09/pbvs_outcomes.png) · [TCP와 추정 위치](figures/phase09/pbvs_shift.png) · [실행본 및 파일](reports/phase09_servo_files.md)

큐브가 12mm 움직인 뒤 고정 경로 A와 중간 정지 B의 기존 성공은 똑같이 6/6이었지만 5mm 정밀 정지는 0/6과 6/6이었다. B에서 최종 오차 중앙값이 12.24→2.99mm로 감소했고 정적 시험도 19/20을 유지했다. B를 초기 0.8초 안에 다시 관측 가능한 단독 큐브 조건에 한정한다. 주기·비동기 보정은 늦은 관측에서 멈추는 문제가 남았다. 비동기 제어는 5,670개 명령을 전달하면서 시간 슬롯 267개를 놓쳤다. 12단계는 부분 검증이며 정밀 하강과 파지는 미연결이다.

## 9h 후속 · 2026-12-18

[현재 능력과 9i 판단](CAPABILITY_MATRIX.md) · [상세 보고서와 전체 파일](reports/phase09_pregrasp_files.md) · [결정](DECISIONS.md)

- 안경은 기존 5각도 모두 분류와 상단 IK에 성공했다. 팔이 주변 2픽셀 안에 들어와 4건 보류됐고 2건은 실제 가림이 없었다. 다른 상단 시점에서는 관측 허가 5/5다. 렌즈를 피하는 실제 파지는 미검증이다.
- 단독 7종 열린 상단 정지 34/35. 미사용 물체의 낙하로 인한 깊이 이상을 별도 실험에서 확인하고 격리했다. 새 큐브 21배치에서 고정 경로 6건, 위치·축 피드백 13건 성공했다. 정적 큐브만 다음 모의 연구 후보이며 실제 하강과 파지는 수행하지 않았다.
- 깊이와 ViT 확률을 결합하면 미지 오인이 6→1/48로 감소하는 대신 새 형상 장면의 알려진 물체 정답 10건을 잃었다. 300ms 위치 예측은 등속과 Transformer 결합 3.21mm, 방향은 관측 Transformer 단독 4.43°가 가장 낮았다. 이들 예측을 제어에 투입하지 않았다. 전체 VLA 비교는 Phase 12다.

### 9h 요약 수치 정정

앞선 대화 요약에서 CNN의 미지·배경 오인을 부분 가림 정답과 혼동했다. [저장 CSV](results/phase09-pregrasp-v1/patch_accuracy.csv)의 unknown 행 false_known은 17/48, partial 행 correct는 알려진 97개 중 42개다. 기존 보고서와 원자료는 정확하며 판정은 유지한다.

### Phase 9i · 정적 단독 큐브

- [독립 시험](reports/phase09_contact.md) 16개 배치 중 적응형은 14개에서 정밀 하강과 양쪽 접촉 및 이동 한도를 통과했다. 최초 인식 1개, 정면 재확인 1개에서 보류했다. 비의도적 충돌과 오접근은 관측되지 않았다.
- 같은 집게 명령에서 팔로 중점을 보정하면 밀림 중앙값이 6.067→0.882mm였다. 개구 폭과 폐쇄까지 적응한 방법은 0.750mm, 패드 최대 힘 중앙값 2.98N이었다. [단계별 판단](CAPABILITY_MATRIX.md)은 정적 단독 큐브의 폐쇄까지로 한정한다. 실제로 들고 유지하는 능력은 미검증이다.

### Phase 9j · 큐브 인양과 2초 유지

[상세 결과](reports/phase09_lift.md) · [파일 색인](reports/phase09_lift_files.md) · [현재 능력](CAPABILITY_MATRIX.md)

정적 26g 큐브의 독립 30배치에서 두 방식 모두 26회 상승, 24회 유지했다. 관측 폭 방식의 상승·유지 최대 접촉력 중앙값은 명목 폭 대비 30.6% 감소했다. 양쪽 접선력의 수직 합은 유지 중 약 0.255N으로 무게와 맞았다. 기존 폐쇄 밀림 제한까지 적용하면 명목 폭 22/30, 관측 폭 23/30이다. 패드 μ 0.025에서는 네 번 모두 일측 경보 전에 미끄러짐이 2mm를 넘었다. 명목 조건에 한해 관측 폭 제어를 조건부 채택하며 9k와 실제 운반은 진행하지 않았다.

## 2026-12-18 · [Phase 9k 운반 전 사전 검증](reports/phase09_path.md)

9j의 23/30을 재현했다. 별도 단독 30배치에서 명령 보간으로 유지는 19/21에서 21/21이 됐다. 통 동반 신규 30배치에서 25건은 유지 후 목적지를 확인했고 높이 경유 경로는 모두 복제 장면에서 통과했다. 앞 단계까지 합치면 24/30이다. 승인한 101개 후보 중 물리 충돌은 0건, 거부 경로의 독립 시험에서는 33건이다. 팔 가림에서 광선 검사를 더해도 오허가 2/136이 남았다. 무장애·비가림 조건의 후속 연구만 조건부로 권하고, 주 장면 운반과 안착은 미실행이다. [전체 경로](reports/phase09_path_files.md) · [능력 매트릭스](CAPABILITY_MATRIX.md)

## Phase 9l · 단일 큐브 Pick & Place

정적 큐브 한 개와 빈 통 한 개를 둔 MuJoCo에서 최초 관측부터 후퇴와 안착까지 같은 장면으로 실행했다. 신규 30배치 중 원형 9/15, 사각 10/15, 합계 **19/30**이 물리 성공했다. 기존 폐쇄 품질까지 적용하면 **17/30**이다. 이전 9k의 24/30은 운반 전 경로 판정이었다. 9l에는 추가 모의 깊이 카메라와 통 바닥 하중 스위치가 필요했다.

장면 보류 4건, 목표 IK 실패 2건, 후퇴 중 왼쪽 패드 재접촉 5건이었다. 후퇴 시의 큐브 간섭과 미세한 공중 간격에서 생기는 영상 오인을 먼저 보완해야 한다. 9m과 반복 작업은 보류했다. [상세 보고서](reports/phase09_place.md) · [영상·시연·그래프 색인](reports/phase09_place_files.md)

## Phase 9l 후속 · 정적 큐브와 빈 통의 후퇴 안정화

[상세 연구](reports/phase09_place_stability.md) · [산출물과 비공개 영상](reports/phase09_place_stability_files.md) · [기능별 상태](CAPABILITY_MATRIX.md)

기존 19/30을 재현하고 같은 30개 과거 배치의 기존 성공 19건을 보존했다. 새 30개 배치에서는 기존 13건과 개선 30건이 안착했다. 고정 턱을 먼저 떼고 회전해 공통 개방 17건의 재접촉 4건을 없앴고, 추가 시점과 다중 초기값으로 이전 단계 13건을 복구했다. 엄격 통과는 12→27건이다. 폐쇄 밀림 3건, 센서 대조 양성 보류 32/48, 실시간 지연과 저마찰 문제가 남았다. 9m은 이 조건의 안전 정지 연구에 한해 조건부 진입 가능하다. 자동 반복과 실기 적용은 보류한다.

## Phase 9m · 명령 검증, 실패 복구와 HOME 복귀

[상태별 계약](PIPELINE.md) · [상세 보고서](reports/phase09_fsm.md) · [영상·그래프·표](reports/phase09_fsm_files.md)

기존 30건의 모든 명령 해시와 물리 30/30·엄격 27/30을 보존했다. 새 30건 중 한 번에 24건, 재관측 포함 29건이 안착 후 HOME으로 돌아왔다. 1건은 대상 불확실로 출발하지 않았고 완료한 1건은 폐쇄 밀림을 초과해 엄격 통과는 28/30이다. 오류 주입에서 복구 대상 13/14가 안착을 확인했고 차단 대상 26/26은 멈췄다. 정지는 추가 명령 차단으로 검증했다.

통에 이미 큐브가 있으면 기존 하중 기준에 맞지 않는다. 두 큐브의 인식·접근 계획도 두 번째 위치에 따라 0/6~5/6이라 반복 작업은 보류한다. 정적 단일 큐브에서 9n 비교 연구에 조건부 진입할 수 있다. 실시간 운영과 실기 안전은 미검증이다. 9n 종료 후 Phase 10 전에 Ubuntu 로컬 Viewer 검증 계획을 유지한다.

## Phase 9n · 첫 동일 배치 비교와 합성 전문가 시연

[보고서](reports/phase09_compare.md) · [상세 경로](reports/phase09_compare_files.md) · [작업 비교](figures/phase09/compare/comparison.png) · [후퇴 구간 비교](figures/phase09/compare/withdraw.png)

고전 FSM은 새 30개 배치에서 25건을 첫 시도에 마치고 5건을 재관측으로 완료했다. 동결한 실물 시연 기반 BC·ACT·Diffusion은 기본과 명령 감시 각각 0/30이었다. 감시로 BC·ACT의 접촉 경보는 줄었고 Diffusion의 자기 접촉은 그대로였다. 전문가 후퇴 324시점에서 최저 학습 모델 명령 오차 1.409°도 현재각 기준 0.171°보다 컸다. 기존 안전 검사 포함 4.196초의 절감 여부는 미확인이다.

개별 수집 117회에서 엄격 성공 108개를 확보했다. 별도 13개 검증 시연을 고정해 50·100개 집합의 입력 검사를 마쳤다. 사용자 실행 GPU 학습, 새 폐루프 검증과 추가 규모 판정이 남았다. 9n 완료와 Phase 10 사이의 Ubuntu 로컬 Viewer 검증 계획을 유지한다.

## Phase 9n 합성 시연 비교와 Phase 9o 계획

[합성 시연 50·100개 비교](reports/phase09_scale.md) · [수행 단계 그림](figures/phase09/scale/task.png) · [9o 배치도](figures/phase09/randomized/layouts.png)

기존과 다른 새 30개 배치에서 고전 FSM은 첫 시도 27건과 재관측 2건을 합쳐 29건을 안착하고 복귀했다. 합성 학습으로 세 정책 모두 검증 명령 오차가 작아졌지만 유지·보간 모두 양쪽 접촉에 도달한 배치는 없었다. 감시를 추가하면 접촉·과부하로 끝난 기록은 238→48건으로 줄었다. 후퇴 명령 변화율을 통과한 BC와 ACT 100도 실제 후퇴 성공은 미검증이다.

[9o](reports/phase09_randomized.md)를 정식 추가했다. 단일 큐브 로컬 Viewer 점검, 위치 무작위화, 과거 다섯 배치에서 큐브 재검증, 지정 대상 선택, 종류별 파지, 네 물체 연속 안착과 미사용 100개 평가 순서다. 초기 좌표 대조와 표시 확인은 새 작업 성공률에 포함하지 않는다. 강화학습은 보류한다.

## Phase 9p · Goal-Conditioned Hybrid Robot Learning

[상세](reports/phase09_goal.md) · [그림과 파일 위치](reports/phase09_act_probe_files.md). 기존 FSM을 유지하고 인계 범위를 좁혔다. 새 12배치에서 ACT가 폐쇄축만 담당하면 안착·HOME 12/12, 같은 조건 BC는 7/12다. 다른 12배치에서 정밀 하강·폐쇄 전체를 맡긴 새 목표 조건부 선형 BC는 FSM의 후속 인양·운반까지 12/12, 안착·HOME 7/12였다. 고전 제어 단독은 각 12/12다. 이력만 쓴 조건 대비 명령 오차 감소와 전체 작업 품질을 구분한다. [9o](reports/phase09_randomized.md) 및 로컬 Viewer 검증은 유지하고 Phase 10은 대기한다.

## Phase 9p 후속 · 하강과 폐쇄를 잇는 시점

[바닥 간격과 크기 대조](reports/phase09_goal_contact.md) · [산출물](reports/phase09_goal_contact_files.md). 바닥 지지에 실패한 4건에서 큐브 최하단은 끝까지 0.090~0.396mm 떠 있었다. Goal BC에 하강과 폐쇄를 함께 맡기면 7/12, 각각 한 구간씩만 맡기면 두 조합 모두 12/12 완료했다. 기존 배치의 원인 분석이다. 30mm 큐브에서 폐쇄를 시작한 다섯 건 중 ACT는 세 건, FSM은 다섯 건이 접촉을 확인했다.

[폐쇄 직전 이력 개입](results/phase09-goal-contact-v1/history_control.csv)으로 학습 시연 17건의 평균 관절 변위를 사용했을 때 같은 12건 모두 엄격 통과했다. 기존 결과 6/12는 보존하며, 새 배치에서의 효과는 미검증이다.

## 2026-12-19 · 단일 큐브 위치 일반화와 제어 분담

[9o](reports/phase09_range.md)는 기존 위치 29/30, 큐브 이동 10/30, 통 이동과 동시 이동 각각 1/30이다. [과거 배치](reports/phase09_range_legacy.md)에서 53은 안착하고 시간 제한에 걸렸다. [9p 새 비교](reports/phase09_range_hybrid.md)는 좁은 범위에서 ACT 폐쇄축 28/30, Goal BC 24/30, 이력 평균 교체와 고전 FSM 각각 29/30이다. 넓은 범위는 모두 0/30이며 두 Goal 조건은 집게를 닫기 전에 중단됐다. 기존 범위의 개선과 작업공간 확대를 구분한다. [통합 Viewer](reports/phase09_range_files.md)에서 확인할 수 있다. Phase 10 진입은 보류한다.

## Phase 9q·9r · 시야와 학습 출처 분리

- [9q](reports/phase09_active.md)에서 신규 90건의 목적지 관측은 HOME 48건, 로봇을 영상에서 숨긴 원인 대조 90건이었다. |Y| 125mm 규칙은 경계 48건 중 12건 틀렸다. 자세를 바꿔 정지 영상을 얻을 수 있다면 보완 가능성이 크지만 안전한 자세 전환과 안착·HOME은 새로 검증하지 않았다.
- [9r](reports/phase09_source_audit.md)에서 9p 집게축의 ACT는 합성 시연 100개로 학습한 파일임을 확인했다. 과거 개발 3개 시연의 후퇴에서 실물 전용보다 합성 전용의 한 시점 오차가 작았다. 합성 Validation 13개 전체에서도 같은 방향이었으며 폐쇄 구간의 ACT 집게 RMSE는 실물 1.9400°, 합성 0.0557°였다. 사전학습의 시연 절감 여부는 별도 과제로 남아 있다. [실험과 산출물](reports/phase09_active_files.md).

## 2026-12-19 · 움직여서 다시 보는 9q와 정책을 따로 평가한 9r-b

[새 배치 600회](reports/phase09_sight.md)에서 기존 FSM이 통을 못 찾은 32개 중 고정 시점으로 9개, 능동 이동으로 4개를 더 확인했다. 경로 개선까지 연결한 E가 3144002와 3144026에서 인양·배치·복귀와 Strict를 모두 통과했다. 넓은 범위 A 13/90→E 12/90, 좁은 범위 28/30→13/30이므로 기본 방식은 유지한다. [Viewer와 실험 색인](reports/phase09_sight_files.md).

[동결 정책 6종](reports/phase09_domain_probe.md)에서 실물 ACT는 합성 검증의 비폐쇄 구간 97.7%에도 폐쇄를 예측했다. 실물 관절 신호의 시차, 시각 구도와 행동 분포를 함께 정렬한 뒤 전이 효과를 검증해야 한다. 실물 파인튜닝 및 강화학습은 시작하지 않았다.

## 9q-g까지 · 파지한 물체와 장애물을 분리하면 무엇이 달라지나

[진단과 통합](reports/phase09_payload.md) · [결과 색인](reports/phase09_payload_files.md)

기존 경로를 막은 후보의 594픽셀 모두 큐브였다. 독립 840회에서 세 시점 분리 D가 이전 E(이번 B)의 완료 26/120을 40/120으로 높였다. 같은 배치의 기본 FSM은 41/120이었다. 넓은 위치에서는 13→14/90으로 차이가 작고 두 위치 동시 이동은 모두 0/30이다. G는 하강 진입 59건을 모두 파지·인양했지만 전체 HOME 완료는 37/120이다. 관측과 경로 확보부터 더 검증해야 한다. 9r-c와 Phase 10은 시작하지 않았다.

## 3df8713 이후 병행 연구 · 2026-12-19

기준 시점에 9q-g 일곱 제어기 중 한 번이라도 성공한 장면은 47/120이었다. 모두 실패한 73개를 회귀 분석에만 사용했다. 그중 44개에서는 모든 제어기가 첫 관측 또는 대상 선택에서 멈췄다. 잔차 BC가 하강에 도달한 59건에서 59건 모두 인양을 유지해도 전체 완료는 37/120이었다. 이 차이를 출발점으로 관측과 계획 선택, 실제 위임 기회, 전체 작업을 분리했다.

- [9o 단독 형상](reports/phase09_fleet.md)에서 큐브·직육면체·원통은 각각 21·25·5건을 30개씩의 독립 장면에서 완료했다. [두 물체](reports/phase09_fleet_sequence.md)에서는 첫 물체를 놓은 뒤 기존 하중과 점유를 확인했다. 둘째 출발 전에 검증이 끝나 전체 순차 성공의 근거는 없다.
- [9r 전이학습](reports/phase09_adapt.md)에서 실물 초기화의 효과가 큰 후보는 제한된 집게 제어의 Diffusion이었다. [시연 수](reports/phase09_adapt_matched.md)와 [다른 학습 예산](reports/phase09_adapt_efficiency.md)은 구분한다.
- [10a 환경](reports/phase10_environment.md), [10b 관측 선택](reports/phase10_ppo.md), [보상](reports/phase10_reward.md), [반례](reports/phase10_hacking.md)와 [난이도](reports/phase10_curriculum.md)를 각각 검증했다. 한 번의 선택에서 관측 통과는 PPO·가시성 규칙 모두 25/40이었다. 이 결과에 안착이나 HOME을 포함하지 않았다.
- [10c 운반 후보](reports/phase10_motion.md)와 [10d 잔차](reports/phase10_residual.md)는 감독기가 승인할 수 있는 동작만 제안한다. [10f 외란](reports/phase10_residual_verify.md)에서는 실제 위험 정지를 추가 작업 성공으로 세지 않았다. [10g·h 통합 결과](reports/phase10_reinforcement_learning.md) · [73개 회귀](reports/phase10_generalization.md) · [전체 파일과 실행 버전](reports/phase10_files.md)
- **신규 단일 큐브 120개에서 고전 FSM 38건, 대상 재확인 Q와 경로 순위를 더한 K는 각각 39건**을 완료했다. 세 방식의 Strict는 36건씩이다. 과거 73건에서는 K와 규칙 U가 같은 2건을 살렸다. 관측 PPO와 규칙의 완료 배치도 같았다. 현재 우선 과제는 목적지와 대상의 추가 관측, 운반·하강 경로 검증이다.
- [9r의 별도 24개 장면](reports/phase09_adapt_matched.md)에서 합성 시연 17개로 미세조정한 집게 정책과 고전 방식은 각각 20건을 완료했다. 절감한 시연 수는 확정할 수 없다. [잔차 PPO와 고정 보정](results/phase10-control-v1/midpoint.csv)도 각각 4/6으로 동률이었다. Phase 11로 넘어가지 않는다.

## 2026-12-19 · 실물 초기화가 집게의 접촉 유지에 미친 영향

[9r-d/e 후속 결과](reports/phase09_adapt_grid.md)에서 사용자가 저장한 모델 40개를 확인했다. 개발 138회를 거쳐 신규 30장면 × 8종을 평가했다. 실물 가중치로 시작한 Diffusion은 합성 시연 17개에서 무작위 초기화보다 6개 더 완료했다(14→20/30). 이전 성공의 퇴행은 없었다. 고전 제어는 23/30이다. ACT 전이는 양쪽이 한 번 닿은 29개 중 14개에서 접촉을 잃었다. 시연 절감은 아직 확인하지 못했다. [파일 색인과 실행 버전](reports/phase09_adapt_grid_files.md) · [재생](reports/phase10_viewer.md)

## 2026-12-19 · 9r-f 및 10i~l

[10l의 새 120개 배치](reports/phase10_hybrid.md)에서 고전 제어 3종, Diffusion 집게 2종, Masked PPO 선택기 1종을 720회 실행했다. 기존 FSM과 다중 시점은 각각 41개, 하강 예측을 더한 E는 40개, 일반 Diffusion은 22개, 전이는 29개, PPO 선택은 39개를 완료했다. 여섯 방법의 사후 성공 합집합도 43개에 머물렀다. 두 위치가 동시에 바뀐 30개를 완료한 방법은 없었다.

[집게 잔차](reports/phase10_jaw.md)와 [정책 선택](reports/phase10_choice.md)의 개발 조건에서는 학습에 필요한 성공과 실패 차이가 적었다. [강화한 운반·하강 경로](reports/phase10_routes.md)는 기존 하강 거부를 해결하지 못했다. [신규 전문가](reports/phase09_extend.md)는 48회에서 Strict 14개를 기록했다. [학습 확대](reports/phase09_extend_gpu.md)는 사용자 실행과 저장본 검증 전이다. 다음 실험은 파지 전 보류와 통 주변의 운반·하강 가능성을 우선한다. Phase 11과 실기 제어는 보류한다.

## 9r-g · 실물 전체 사전학습

[Diffusion 1에폭](reports/phase09_vault.md)을 4,367개 시연으로 완료했다. 전체 2,465,943시점 중 두 영상이 유효한 시점은 2,460,174개다. ACT·BC 학습과 신규 독립 폐루프 평가는 남아 있다.

[BC·ACT 통합 노트북](reports/phase09_pair.md)을 비공개 v1로 등록했다. 사용자가 실행해 두 모델의 출력이 저장되면 동일한 1에폭 조건에서 세 모델을 검증한다.

[BC·ACT v2](reports/phase09_pair.md)도 각각 9,793회 갱신을 완료했다. 세 모델의 4,367개 시연별 사용량과 영상 정합이 일치한다. 입력 누락은 5개 단일 카메라 시연과 6개 관절 전용 시연이다.

[9r-g 제어 평가](reports/phase09_pair_eval.md)에서 신규 120배치에 걸쳐 폐쇄 위임이 가능했던 48건 중 기존 실물 Diffusion은 47건, 신규는 20건에서 인양을 유지했다. 신규의 일반 완료는 하락했고 공통 성공에서 물체 변위 중앙값은 감소했다.

## 9r-i~m · 1에폭 모델의 추론과 폐쇄 제어

[상세 보고서](reports/phase09_reflex.md) · [물리 파라미터 비교](reports/phase09_reflex_physics.md) · [산출물 색인](reports/phase09_reflex_files.md)

기존 9r-g 1,000회와 분리한 동결 모델 실험이다. 첫 패드 이후 101.7~238.3 ms가 남았고 BC와 ACT는 개발 배치에서 최초 접촉 뒤 폐쇄 요구량을 줄여 0/6에서 6/6으로 회복했다. Diffusion은 같은 시각에 대한 과거·현재 예측을 결합해 재개방이 평균 22.83회에서 4.17회로 줄었다. 같은 잡음을 반복하는 대안은 잡음 시드에 민감했다. 실물 관절 신호만으로 모터 토크와 접촉 물성을 추정할 수 없었다.

독립 120개 배치에서 전체 완료 / Strict는 FSM 42/37, BC 37/34, ACT 34/7, Diffusion 38/30건이었다. 좁은 범위에서는 Diffusion과 FSM이 각각 30/30 완료했다. 전체 성공 합집합은 43/120이며 67개에서 폐쇄 전에 멈췄다. 관측과 운반 계획이 남았다. 추가 학습과 실물 적용은 보류했다.

### 9s~9u · 인식, 연결 가능한 동작, 학습 기록

[9s](reports/phase09_gates.md)에서 미분류 픽셀만 제외했을 때의 최종 복구는 0/23이었다. 통합 후보가 새 120개에서 인양 유지를 50→66으로 높였으나 전체 완료는 42건 그대로였다. [9t](reports/phase09_tamp.md)는 멀리 있는 큐브 접근·인양 피치 조정과 사전 계획으로 진단 10건 중 8건을 완료했다. 다중 물체의 계획 발견과 실제 안착은 별도 지표다.

[9u 저장 비교](reports/phase09_expert.md)는 T5 진단 10건을 291.43→249.96 MB로 줄이고 원격 변환 파일 60개를 재확인했다. 추후 1,000건 × 30초 예산은 약 31.87 GB다. 출발 전 미확인 영역의 해소, 파지 전 운반 종점 검사, 안전 경로 선택 순으로 검토한다. [전체 파일 및 비공개 버전](reports/phase09_gates_index.md)

9t-f 신규 110개에서 P4 F 기하 계획 발견은 센서 56, Oracle 90이다. 4개 신규 계획은 재배치와 재파지 어느 쪽을 허용해도 나타났다. 실제 조작을 검증할 때까지 작업 성공으로 집계하지 않는다.

[피치 단독 대조](reports/phase09_tamp.md)로 접근 실패 5건의 회복은 접근과 인양 기울기만 조정해도 가능했음을 확인했다. T5는 완료를 더 늘리지 못했지만 엄격 완료 한 건을 추가하고 운반 전 실패 두 건을 파지 전에 차단했다. 새 배치에서의 효력은 미확인이다.

### 9v~9y · 자동 피치와 인식

- [9v·9w 독립 물리](reports/phase09_pitch.md)에서 같은 120개로 비교한 완료 수는 고전 FSM 45개, 고정과 자동 피치 각 46개, 전체 T5와 단계적 탐색 각 48개다. 전체 T5는 Strict 48개였고 기준은 39개였다. 완료율만으로 알고리즘 교체 근거를 확보하지 못했다.
- [9x 복수 물체 독립 계획](reports/phase09_pitch_fusion.md)은 110개 중 A 55개, 관측 외접원 80개, 볼록 껍질 85개, 정답 91개다. 볼록 껍질은 별도 위험 접근 검사 263개 중 14개를 놓쳤다. 실제 움직임은 허가하지 않았다.
- [9y 기존 출발 거부](reports/phase09_ygates.md)는 23개 중 큐브를 18개 올바르게 분류했고 21개에서 가림 보호 조건이 걸렸다. 미분류 픽셀 하나만의 기여는 0개였다. 9y 이후 필요 시 9z까지 진행하고 Phase 10의 다음 미사용 하위 번호로 전환한다. 기존 강화학습 기록은 유지한다.

- 9x [단일 큐브 120배치](reports/phase09_pitch_fusion.md)의 기본 A 49건, 자동 C와 통합 I~L 각각 50건 완료. 전체 계획은 회복과 손실이 공존해 기본 제어기 유지.

- [9y 인식 및 능동 관측](reports/phase09_pitch_redesign.md) 독립 검증과 기록 대조 840/840 완료. A는 45/120, 기존 9x 통합안 B와 신규 통합안 G는 각각 같은 53/120을 완료했다. B 대비 G에서 추가 완료 0건, 대상 확인 손실 1건이다. G의 양쪽 랜덤 30개 중 장면 승인 12개, 회전 전 안전 검사 12개, 전체 계획 6개에서 중단됐다. [기본 제어기 유지](DECISIONS.md). [산출물과 버전](reports/phase09_pitch_index.md)

## 2026-12-21 · Phase 9 종료 및 Robot Policy Learning

[9y](reports/phase09_close.md) G의 목적지 이동 조건에서 60개 중 24개가 대상까지 확인됐고 이 중 21개가 전체 경로 검사에서 멈췄다. [Phase 10](reports/phase10_rpl.md)은 전용 인스턴스 분할과 신규 관절 경로 생성에 집중한다. Kaggle CPU로 720뷰와 80개 시도, Strict 40개 시연을 확보했다. [GPU 저장본 두 개와 결과 색인](reports/phase10_rpl_index.md)은 수동 실행용이다. 신규 모델의 성능과 독립군 완료율은 아직 없다.

## Phase 10 · Robot Policy Learning for Sim-to-Real Transfer

[실물 우선 파일럿](reports/phase10_sim2real.md)에서 4,367개 시연의 캐시 범위를 확인하고 상단 영상 1,668장과 합성 576장을 이용할 여섯 인식 조건을 준비했다. [실험 색인](reports/phase10_transfer_index.md) · [입력 분포](figures/phase10/rpl/sim2real_shift.png). [v2](reports/phase10_sim2real_v2.md)에서 6조건 3,168스텝을 완료했다. E 혼합 모델은 실물 영상 근사 윤곽 61/64, MuJoCo 정적 양성 120/120, 음성 오검출 0/120이었다. 실제 로봇 전이는 미검증이다. 전체 캐시 대상 라벨 확장과 운반 정책의 실물 센서 적합성 검증이 남았다.

### Phase 10 · 실물 전체 Train 준비

[전수 조사](reports/phase10_full.md)에서 Train과 Validation의 고유 RGB 4,387,514장, Train 행동 1,921,919창을 확보했다. [비공개 학습본 두 개](reports/phase10_full_index.md)를 실행 대기로 등록했다. 기존 파일럿 E와 전수 학습을 구분하며 학습·혼합·폐루프 성적은 새 출력 확인 후 기록한다.

### Phase 10.2 · Full-Real v2

[Step 16,200 보존과 복구](reports/phase10_resume.md)를 확인했다. 학생 학습 완료는 대기 중이다. 실물 검수 표본 336장과 혼합 비율 비교용 정적 합성 4,960장을 별도 보존했다.

[Full-Continue v2](reports/phase10_finish.md)에서 실물 상단 적격 1,186,545장 학습을 완료했다. MuJoCo 개발 영상 기본·무작위화 적중은 Full 0·0건, 혼합 E 240·225건이다. Full을 단독 제어에 적용하지 않는다. 실물 검토용 근사 적중 63/64의 일반화 여부는 미확인이다.

[10.2·10.3 저장 검증](reports/phase10_screen.md)에서 두 GPU 학습본을 확인했다. 혼합 R25의 개발 영상 적중은 E보다 8건 증가했지만 통 부재 오경보가 4건 생겼다. 지시 조건부 BC의 첫 명령 MAE는 0.8003, ACT 표본의 8시점 평균은 1.0884다. 새 가중치를 기본 제어기에 연결하지 않았다. [산출물 목록](reports/phase10_screen_index.md)

[Mix-Repeat v2](reports/phase10_repeat.md) 16개 학습과 두 CPU 저장 검사를 완료했다. 새 무작위화 120쌍에서 모델 합의로 통 마스크 적중이 115건에서 119건으로 증가했다. 개선 4건은 모두 목적지 단독 이동이었다. 부재 오경보는 두 방식 모두 없었다. 실물 및 로봇 조작 성능은 확정할 수 없다. [파일과 실행본](reports/phase10_repeat_index.md)

[10.2 전체 혼합](reports/phase10_whole.md)에서 Mix-Negative v2의 여섯 조건을 검증하고 오경보 변동과 적중 손실을 확인했다. 실물 1,186,545장과 합성 3,559,635회 노출을 묶는 Whole-Mix v1의 입력을 검증하고 비공개로 등록했다. 결과 확인 전까지 기존 제어기를 유지한다.

[Whole-Mix 중간 저장본](reports/phase10_whole.md)은 45,400/74,160스텝까지 검증됐다. 두 슬롯과 기존 입력을 연결한 재개본을 별도로 등록했다. GPU 실행과 최종 저장 검증이 남았다.

[10.2 전체 혼합 완료](reports/phase10_whole_results.md)에서 고정 검증 배치의 무작위화 적중 240/240과 부재 오경보 1/240을 기록했다. 기본 환경은 파일럿 E보다 8건 하락했다. 8건 모두 저신뢰 후보에서 맞는 마스크를 확인했다. 실물 배포와 폐루프 성능은 미측정이다.

[10.2 후속 폐루프 평가](reports/phase10_loop.md)에서 동일 120개 배치에 Whole-Mix를 연결하자 고전 FSM은 49→35, 9y G는 50→38회 완료했다. 정지 외관 무작위화 120/120 검출과 조작 중 테두리·안착 공간의 승인 사이에 차이가 있었다. 현 연결 방식의 채택을 기각하고 기본 제어기와 가중치를 보존했다. [파일 색인](reports/phase10_loop_index.md)

### Phase 10 · 2026-12-22 중간 저장

[능동 관측](reports/phase10_affordance.md)은 관측 선택과 팔의 안전한 재관측을 분리했다. [ICROS 2027 추가 실험](reports/phase10_k5_repro.md)은 기존 120회의 사후 재검증과 신규 120쌍을 구분해 수집한다. 두 연구 모두 동결 설정을 유지한다.

[ICROS 추가 360회](reports/phase10_k5.md)를 완료했다. 기존 배치 3×3 대비 5×5 완료 13건 증가, 신규 120쌍에서 깊이와 5×5 완료 45건 일치. 원본 깊이 FSM 유지.

Phase 10.5·10.6 [독립 120장면](reports/phase10_affordance.md)에서 이력 기반 동시 확인 83건, 9y G 72건이었다. 정적 순위 재시도와 같은 성적으로, 양쪽 랜덤 및 blind_zone 개선은 미확인이다. 다음 단계와 실기 제어에는 진입하지 않았다.

### 10.7·10.8 [공간 추정 진단](reports/phase10_spatial.md)

기존 관측 실패 19개 중 출발 형상이 겹친 5개와 8 mm 이내 2개를 확인했다. 12개는 실제 간격이 8 mm를 넘었고 이 중 9개에서 새 경계로 사전 경로가 발견됐다. 이 비교는 사후 진단이다.

### 10.9 [다중 운반 경로의 필요성](reports/phase10_multipath.md)

순서 제한을 제거하고 3,337개를 실행했다. 관측 상한 75/100은 기존 최대 2회 규칙보다 13건 높았다. 새 개발 지그에서는 직접 이동 대비 우회로 3건을 추가 완료했다. 고정 위쪽과 전체 후보 상한은 모두 4/6이었다. 기존 거부 7건은 어깨와 통 외곽 검사로 확인했고 미실행을 유지했다. 새 학습은 보류한다. [결과와 검산](results/phase10-multipath-v1/README.md)

### 10.9 후속 · [통 외곽과 HOME 복귀](reports/phase10_recovery.md)

운반 거부 7건에서 기존 0건, 최종 5건이 안착과 HOME까지 Strict 완료했다. 접근 외곽, 관측 중심 바닥 확인, 복귀 시간의 영향을 분리했다. 나머지 2건은 운반 전 안전 여유 부족으로 거부했다. [원장과 그림](results/phase10-recovery-v1/README.md)에 실패도 보존했다. 기존 독립 평가와 가중치는 유지했다.

### 10.9 후속 · [파지 축과 운반 자세](reports/phase10_posture.md)

기존 2건은 12가지 자세에서 모두 접근 전 거부됐다. 운반 중 어깨 회전각이 0을 지나야 하며 현재 관측에서 HOME 허용 범위 전체의 보호 여유도 부족하다. 기존 5건은 재현했고 신규는 8/12 완료했다. 자세를 변경해 추가로 완료한 장면이 없어 기존 방식을 유지한다.

### 10.9 후속 · [첫 관측과 배치 불가 판정](reports/phase10_first.md)

19건 중 3건을 통이 확인된 직후 파지 계획 전에 거부했다. 안착과 HOME 완료는 13/19로 유지됐다. 이전 진단군의 관측 실패 3건 중 2건은 통과 블록의 동시 가시성 확보가 우선이다. 신규 300건에서 259건만 통을 측정했다. 배치에 따라 미확인 비율이 달라 안전 여유를 유지했다.

### 10.9 후속 · [통과 블록의 동시 관측](reports/phase10_views.md)

5943002·5943004에서 승인된 시야 변경 후 상단 카메라 Y −173, −87 mm 두 위치로 통과 블록을 확인했다. 두 장면 모두 안착과 HOME까지 완료했고 앞선 성공 13건의 궤적도 유지됐다. 신규 20건에서는 대상 선택이 5→9건, 완료는 2→3건이었다. 새로 관측한 네 건 중 두 건은 안착할 바닥 확인이 부족했고 한 건은 파지 전 형상 검사에서 멈췄다.

### 10.9 후속 · [안착 직전 바닥의 미확인 영역 해소](reports/phase10_floor.md)

5971010과 5973066의 미확인 거리는 원래 격자에서 각각 4.533→2.456 mm, 10.188→2.256 mm로 줄었다. 모두 4.5 mm 기준을 지키며 안착과 HOME을 완료했다. 기존 성공 18건을 유지하고 다른 바닥 거부 1건도 복구했다. 신규 무작위군에서는 1건, +Y 선별군에서는 7건이 추가 완료됐다. 8방향 전체의 증거를 확인한 뒤 모두 90°를 썼다. 카메라 수를 줄일 때 점유 거부가 유지되는지 검증이 필요하다.

### 10.9 후속 · [추가 90° 한 대와 8방향](reports/phase10_solo.md)

빈 통에서 양쪽 모두 40/87건이 안착과 HOME을 마쳤다. 추가 관측과 검사에 걸린 CPU 경과 시간 중앙값은 240.1→38.3 ms로 줄었다. 기본 5시점에 가려진 200건 중 한 대는 105건, 8방향은 6건을 오승인했다. 4.5 mm 이내의 바닥 증거만으로 작은 돌출물을 배제할 수 없다. 한 대로 축소하지 않는다.
