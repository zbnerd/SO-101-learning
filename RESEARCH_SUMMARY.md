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
| 8 Diffusion Policy | [CPU 검사 완료](reports/phase08_diffusion_policy.md) · [8b 웹 실행 대기](https://www.kaggle.com/code/geekdele/so101-phase08-diffusion-gpu/edit) | 패딩 변경에 의한 손실 차이 0, 잡음 역산 최대 오차 4.47×10⁻⁷. 6개와 12개씩 적용한 명령 시각 22,881개가 일치했다. GPU 학습과 Test는 아직 수행하지 않았다. |
| 9 전체 Train 학습 및 MuJoCo | [설계 반영, 실행 전](DESIGN.md) | 추가 영상 정합성을 확인하고 세 정책을 입력별 전체 Train으로 학습한다. 30Hz 폐루프에서 Pick & Place 성공률을 비교한다. |

[시드별 Validation 민감도](figures/phase05/validation_sensitivity.png) · [고정 후보 Test 비교](figures/phase05/gripper_test.png)

[BC 학습 곡선](figures/phase06/bc_learning.png) · [BC Test 비교](figures/phase06/bc_test.png) · [시점별 명령 오차](figures/phase07/chunks.png)

[ACT 학습 곡선](figures/phase07/act_learning.png) · [ACT Test 비교](figures/phase07/act_test.png) · [확산 모델 CPU 검사](results/phase08-diffusion-check-v1/diffusion_check.json)

**학습 규모** · 현재 Phase 6~8의 초기 비교는 Train 34개 영상 시연 중 5Hz 공통 관측 3,827개를 사용한다. Phase 7의 22,881개는 이 관측들에 대응하는 30Hz 명령 수다. Phase 9에서는 관절 전용 모델에 기존 Train 3,493개 시연·1,974,306프레임을, 영상 모델에 기존 Train 34개 시연·23,289쌍을 기준으로 추가 시연까지 포함한다. 입력이 유효한 30Hz 시점의 실제 사용률과 제외 사유를 기록한다. Validation과 Test를 학습에 넣지 않는다.

기존 Kaggle 분석본 v4 분할 코드로 4,367개 에피소드와 2,465,943프레임의 분할을 재현했다. 각 분할의 에피소드·프레임·영상 후보 집계가 기존 보고와 일치하며 중복 검사를 통과했다. 고정 ID와 PCA 파라미터는 `geekdele/so101-phase01-pca/1` 출력에 보관한다. 후속 실험에서 이 ID를 사용한다.

[Phase 1 상세 보고서](reports/phase01_pca.md) · [Phase 2 상세 보고서](reports/phase02_clustering.md) · [Phase 3 상세 보고서](reports/phase03_autoencoder.md) · [Phase 4 상세 보고서](reports/phase04_dynamics_model.md) · [Phase 5 상세 보고서](reports/phase05_computer_vision.md) · [실험 기록](EXPERIMENTS.md) · [채택 근거](DECISIONS.md)
