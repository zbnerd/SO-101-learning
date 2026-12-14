# SO-101 실데이터 연구 요약

| Phase | 상태 | 핵심 결과 |
|---|---|---|
| 1 PCA | Kaggle CPU 검증 완료, 조건부 채택 | 6→5차원에서 Train 설명 분산 98.49%, Test 표준화 RMSE 0.1210. 평균 자세 대비 87.76% 감소. 두 관절의 원래 스케일 오차로 실기 적용은 추가 검증 필요. |
| 2 군집화 | Kaggle CPU 검증 완료, 탐색용 조건부 채택 | Test Silhouette 자세 K-means 0.3121, 행동 MiniBatch K-means 0.3084. 현재 DBSCAN 설정 기각. |
| 3 Autoencoder | 웹 Draft에서 T4 x2 DDP 학습 완료, v3 출력 검증 | 4차원 비선형 AE를 복원용으로 조건부 채택. Test RMSE 0.175755로 같은 차원의 PCA 대비 43.80% 감소. 5차원 PCA는 0.121032. Pan과 Wrist Roll 오차 증가로 제어 입력은 6차원 유지. |
| 4 Dynamics | T4 x2 비교 완료. 전체 6축 1초 예측에 MLP H=8 조건부 채택 | Test 30스텝 RMSE 0.039541로 Ridge H=8보다 14.41% 감소. 그리퍼를 제외한 팔 5축은 오히려 22.04% 증가. CPU 재로드에서 MLP·LSTM은 통과했고 Transformer는 허용치 초과. |
| 5a~5d 컴퓨터 비전 | 43개 에피소드·28,974쌍 정합성 확인, 5d 분산학습과 고정 Test 평가 완료 | 양쪽 CNN은 3개 시드 중 1개에서만 후반 Train 감소·Validation 악화. Dropout 0.2는 후반 Validation RMSE를 14.33% 줄였지만 그리퍼 Test에서 기본 1.647 대비 1.732로 5.16% 높았다. 일반화 효과는 추가 검증 필요. 5c ViT의 CPU 재현 오차는 기준 초과. |
| 5e~5f 검출·분할·추적 | 두 T4의 1,292장 추론과 8,408개 마스크 복원 확인 | 인접 프레임 ID 연결률의 클립 평균은 상단 93.73%, 손목 71.41%. 상단 15프레임 ID 115개 중 87개는 중심 반경 5px 이내였다. 독립 라벨과 좌표 보정값이 없어 탐색용으로 한정한다. |
| 6 행동 복제 | [선형 기준과 입력 점검 완료](reports/phase06_behavior_cloning.md). [6b 웹 실행 대기](https://www.kaggle.com/code/geekdele/so101-phase06-bc-gpu/edit) | 단일 작업의 Validation 명령 RMSE가 현재 상태 0.162064에서 8프레임 이력 0.072217로 55.44% 감소했다. H8의 제곱오차 중 그리퍼가 73.13%를 차지했다. 신경망 학습 및 Phase 6 Test는 미실행이다. |

[시드별 Validation 민감도](figures/phase05/validation_sensitivity.png) · [고정 후보 Test 비교](figures/phase05/gripper_test.png)

기존 Kaggle 분석본 v4 분할 코드로 4,367개 에피소드와 2,465,943프레임의 분할을 재현했다. 각 분할의 에피소드·프레임·영상 후보 집계가 기존 보고와 일치하며 중복 검사를 통과했다. 고정 ID와 PCA 파라미터는 `geekdele/so101-phase01-pca/1` 출력에 보관한다. 후속 실험에서 이 ID를 사용한다.

[Phase 1 상세 보고서](reports/phase01_pca.md) · [Phase 2 상세 보고서](reports/phase02_clustering.md) · [Phase 3 상세 보고서](reports/phase03_autoencoder.md) · [Phase 4 상세 보고서](reports/phase04_dynamics_model.md) · [Phase 5 상세 보고서](reports/phase05_computer_vision.md) · [실험 기록](EXPERIMENTS.md) · [채택 근거](DECISIONS.md)
