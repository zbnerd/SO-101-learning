# 연구 결정

## 2026-12-13 · Phase 1 · 관절 상태의 선형 표현

**조건부 채택.** 표준화 PCA의 5차원 표현을 탐색과 Autoencoder 복원의 기준선으로 사용한다. 이 표현의 실시간 제어 적용은 추가 검증이 필요하다.

- `phase01-pca-v1`은 고정 에피소드 분할에서 표준화 PCA, 원시 PCA, 평균 자세와 일부 관절 유지 기준선을 비교했다. Train 누적 설명 분산 98.49%와 Validation 표준화 RMSE 0.1232로 5차원이 사전 설정의 두 문턱을 처음 통과했다.
- Test 표준화 RMSE 0.1210은 평균 자세의 0.9885와 동일 5차원 관절 선택의 0.3848보다 각각 87.76%, 68.54% 낮다. 표준화와 PCA 적합은 0.450초였고 단일 프레임 투영의 CPU p95는 0.256ms였다.
- 두 관절에 남은 원시 스케일 RMSE 8.03과 8.47, 실제 물리 단위 및 폐루프 제어 미검증 때문에 기본 정책 입력은 6차원을 유지한다. Phase 2의 군집 분리와 Phase 3의 동일 차원 Autoencoder 복원 결과를 보고 용도를 재검토한다.

[Phase 1 보고서](reports/phase01_pca.md) · [실측 지표](results/phase01-pca-v1/pca_summary.json)

## 2026-12-13 · Phase 2 · 탐색용 자세와 명령 군집

**조건부 채택.** K-means를 자세 탐색 기준선으로, MiniBatch K-means를 행동 명령 탐색 후보로 기록한다.

- 고정 표본에서 자세 K-means·MiniBatch의 Validation Silhouette는 0.3124로 같았고, MiniBatch의 적합 시간은 19.4ms로 K-means의 73.4ms보다 짧았다. Test 자세 K-means는 Silhouette 0.3121, Davies–Bouldin 1.0876이었다. MiniBatch 자세의 Test 검증은 추가로 필요하다.
- 행동 명령 MiniBatch는 Validation Silhouette를 0.00129 높였으나 Davies–Bouldin 지수는 K-means가 낮았다. Test Silhouette 0.3084와 예측 p95 0.223ms는 탐색용 선택의 근거다. 다른 시드와 에피소드 표본 수에서도 유지되는지 재검토한다.
- 현재 DBSCAN 설정은 일반 분할 모델로 **기각**한다. 여러 군집을 구분한 후보 중 90% Validation 할당 조건을 만족한 후보가 없었다. 이상 후보 의미와 실기 안전 효과는 정답이 포함된 독립 검증이 필요하다.

[Phase 2 보고서](reports/phase02_clustering.md) · [실측 지표](results/phase02-clustering-v1/clustering_summary.json)

## 2026-12-13 · Phase 4 · Dynamics CPU 기준선

**채택.** Persistence와 8프레임 과거 명령 Ridge 회귀를 다음 상태 및 롤아웃 모델의 기준선으로 보존한다.

- `phase04-dynamics-cpu-v2`에서 입력 이력 0·1·4·8프레임을 동일 윈도우에서 비교했다. 8프레임의 Validation 30스텝 RMSE 0.04867이 비교군 중 가장 낮았다.
- Test 30스텝 RMSE 0.04620은 현재 명령만 쓰는 Ridge 0.06409와 Persistence 0.73372보다 각각 27.92%, 93.70% 낮았다. CPU 단일 예측 지연 p95는 0.0506ms였다.
- 현재 롤아웃은 기록된 미래 명령을 사용한다. 모델의 물리적 지연과 폐루프 제어 효과를 판단하려면 추가 실험이 필요하다. 신경망은 같은 에피소드와 평가 윈도우로 비교한다.

[Phase 4 보고서](reports/phase04_dynamics_model.md) · [실측 지표](results/phase04-dynamics-cpu-v2/dynamics_summary.json)

## 2026-12-14 · Phase 3 · 압축 목적에 따른 표현 선택

**4차원 복원에는 비선형 Autoencoder를 조건부 채택한다.** `phase03-autoencoder-v3`은 2026-12-13 웹 Draft 학습의 Quick Save다. Phase 1과 동일한 분할에서 Validation RMSE 0.25를 통과한 최소 차원은 4였다. 3차원 최저값은 0.264644, 4차원은 0.172078이었다. 5차원 AE는 Validation에서 0.069304를 기록했고 Test 평가 대상은 4차원 AE로 고정했다.

- **4차원 비교.** Test RMSE는 PCA 0.312704, 선형 AE 0.313289, 비선형 AE 0.175755였다. 비선형 AE는 PCA 대비 0.136949(43.80%) 낮았고 GPU p95는 0.1467ms에서 0.3309ms로 늘었다. 선형 AE는 비슷한 복원 오차에 더 긴 지연이 있어 이 용도의 대체 모델로 기각한다.
- **Phase 1 결정 유지.** 5차원 PCA의 Test RMSE 0.121032가 4차원 AE보다 낮다. 4차원 잠재 공간의 K-means도 Validation Silhouette에서 PCA 0.2903, AE 0.1311이었다. PCA는 선형 기준선과 탐색에 유지한다.
- **제어 적용은 추가 검증 필요.** 4차원 PCA와 비교해 Wrist Flex는 59.0% 개선됐으나 Pan과 Wrist Roll의 원래 스케일 RMSE는 0.657과 1.762 증가했다. 실기 허용 오차, 여러 시드, 제어 성공률·충돌률을 확인하기 전까지 Dynamics 기본 입력은 6차원이다.

[Phase 3 보고서](reports/phase03_autoencoder.md) · [회수한 원본 지표](results/phase03-autoencoder-v3/autoencoder_summary.json) · [학습 곡선](figures/phase03/autoencoder_curves.png)

## 2026-12-14 · Kaggle 실행 방식

**채택.** CPU 실험은 CLI로 자동 실행하고 GPU 실험은 사용자가 웹 Draft에서 시작한다. GPU 배치 v1은 대기 중 취소됐고 웹 Draft에서 두 T4의 실제 업데이트를 확인했다. 이 관측으로 스케줄러 내부 원인은 특정할 수 없다. v2의 빈 출력과 v3의 파일 보존 결과에 따라, 이후 Quick Save는 해당 버전의 출력 저장을 선택하고 파일 목록과 지표를 확인한다. [실행 규칙](AGENTS.md) · [버전별 기록](EXPERIMENTS.md)

## 2026-12-14 · Phase 4 · 1초 뒤 관절 상태 예측

**MLP H=8을 개방 루프 6축 예측 연구에 조건부 채택한다.** 2026-12-13 결정의 Ridge H=8을 경량 기준선과 팔 5축의 비교 모델로 유지한다. `phase04-dynamics-gpu-v2`에서 고정 Validation 2,185개 시작점으로 선택한 MLP의 30스텝 표준화 RMSE는 0.041001이었다. Test는 MLP 0.039541, Ridge 0.046196으로 14.41% 감소했다. MLP의 T4 p95는 0.4786ms, 학습 시간은 13.20초였다. Ridge의 CPU p95는 0.0506ms였다. 장치와 지연 측정에 사용한 분할이 다르다.

- **조건의 근거.** MLP의 Test 30스텝 MAE는 0.51% 증가했다. 그리퍼 RMSE는 27.12% 낮아졌고 나머지 5축의 표준화 RMSE는 22.04% 높아졌다. `phase04-dynamics-reload-v2`에서 Validation 437개 중 그리퍼는 331개, 팔 5축은 42개 에피소드에서 MLP가 앞섰다. 이 사후 분석으로 Test 모델을 변경하지 않는다.
- **LSTM은 1스텝 후보로 유지한다.** Test 1스텝은 0.006798로 가장 낮았으나 30스텝은 0.044658이고 GPU p95가 0.7696ms였다. 1초 예측 목적에서 MLP를 대체하지 않는다.
- **현 Transformer 구성은 1초 주 모델로 기각한다.** Validation에서 H=0이 H=8보다 좋았고 선택 모델 Test 30스텝은 0.048562였다. CPU 재로드 시 RMSE 최대 차이가 1.233×10⁻⁵로 기준을 초과했다. 동일 장치 재현과 여러 스텝 손실을 검증한 뒤 재검토한다.
- **실기 적용은 추가 검증 필요.** 미래 기록 명령을 공급한 결과다. 여러 시드, 물리 단위별 허용 오차, 다른 작업 및 폐루프 검증이 필요하다.

[상세 보고서](reports/phase04_dynamics_model.md) · [GPU 지표](results/phase04-dynamics-gpu-v2/dynamics_gpu_summary.json) · [CPU 재현 및 민감도](results/phase04-dynamics-reload-v2/reload_summary.json)

## 2026-12-14 · Phase 5a · 두 카메라와 관절의 대응

**채택.** `phase05-video-alignment-v1`에서 에피소드별 시작 오프셋과 표시 시각을 이용한 인덱스를 채택한다. Kaggle CPU에서 296.82초 동안 3개 AV1 스트림을 검사했다. 43개 에피소드의 28,974개 관절 시점 모두에서 서로 중복되지 않는 상단·손목 영상 쌍이 확인됐다. 각 카메라와 관절 간 최대 차이는 0.001780ms로 반 프레임인 16.67ms보다 작았다. 손목 파일에 매칭 대상보다 1,148장이 더 있어 파일 전체를 순번으로 짝짓지 않는다. 원본 파일 또는 분할이 변경되면 다시 검사한다. 센서의 실제 동시 촬영과 노출 지연은 측정하지 않았다.

[영상 보고서](reports/phase05_computer_vision.md) · [정합성 지표](results/phase05-video-alignment-v1/video_alignment.json) · [그래프](figures/phase05/video_alignment.png)

## 2026-12-14 · Phase 5b · 영상 특징의 비교 기준

**손목과 양쪽 Ridge를 초기 기준선으로 채택한다.** `phase05-visual-baselines-v1`은 5Hz로 추출한 Train 34개, Validation 5개 에피소드에서 같은 시점의 그리퍼 관측값을 추정했다. Validation RMSE는 평균 기준선 9.5823, 상단 7.9582, 손목 5.8154, 양쪽 5.6372였다. 양쪽 입력은 평균 대비 41.17% 낮았으나 손목 단독 대비 감소량은 0.1782(3.06%)였다. Train과 Validation의 격차는 손목 1.2196, 양쪽 1.5895였다. CPU p50은 각각 0.3137ms, 0.3277ms로 디코딩과 영상 특징 계산이 빠진 수치다.

두 카메라의 필요성은 **추가 검증 필요**다. 동일 CNN의 뷰별 비교와 독립적인 장면·물체, 센서부터 모델까지의 비용을 확인한다. 이 지표는 그리퍼의 현재 상태에 관한 것으로 물체 인식과 파지 성공을 직접 평가하지 않는다. 5개 구성의 신경망 검사는 CPU에서 출력 형상만 확인한 단계다.

[상세 보고서](reports/phase05_computer_vision.md) · [CPU 지표](results/phase05-visual-baselines-v1/visual_baselines.json) · [그래프](figures/phase05/visual_baselines.png)

## 2026-12-14 · Phase 5c · 검증 오차와 카메라 선택

**양쪽과 손목 CNN을 초기 그리퍼 관측 후보로 조건부 채택한다.** `phase05-visual-features-v3`은 같은 Train 3,895쌍, Validation 500쌍에서 동일 뷰의 Ridge보다 각각 RMSE를 51.24%, 52.72% 줄였다. 프레임 기준 양쪽 2.748810과 손목 2.749406의 차이는 0.000597이다. 에피소드 평균은 손목 2.287이 양쪽 2.430보다 낮다. GPU p95는 양쪽 1.402ms, 손목 1.447ms였다. 손목 단독은 카메라 입력이 하나 줄지만 전체 시스템 비용은 미측정이다.

`phase05-validation-check-v1`에서 양쪽 모델의 25개 큰 잔차가 제곱오차의 67.29%를 차지했다. 197프레임 에피소드를 집계에서 빼면 손목이 앞선다. 5개 에피소드와 한 시드만으로 두 카메라의 필요성을 확정하지 않는다. 제어 정책과 물체 검출에 대한 결론도 유보한다. 현 상단 CNN·ResNet·ViT 구성은 주 모델로 기각한다. ViT는 CPU 재현 기준도 통과하지 못했다.

**후반 과적합은 추가 검증 필요.** 양쪽 CNN의 5→9 Epoch 온라인 Train은 2.188→1.641, Validation은 2.749→3.350이다. 3~5회와 7~9회 평균은 각각 3.353, 3.319다. 최저점과 끝점의 차이에 조기 종료의 영향이 있으므로 5d에서 고정 구간과 여러 시드로 재확인한다. Test는 계속 보류한다.

[보고서](reports/phase05_computer_vision.md) · [원본 곡선](figures/phase05/visual_learning.png) · [민감도 진단](figures/phase05/validation_episodes.png)

## 2026-12-14 · Phase 5d · Test 전 선택 고정

`phase05-visual-stability-v2`에서 **양쪽 CNN + 회귀층 Dropout 0.2를 그리퍼 관측 추정용으로 조건부 채택**한다. 10~12 Epoch 전체 프레임 Validation RMSE의 시드 평균이 2.9849로 기본 양쪽의 3.4842보다 14.33% 낮았다. 에피소드 평균도 2.6604에서 2.3563으로 감소했다. 시드 44의 개선은 0.0014여서 세 시드 모두에서 큰 이득이 관측되지는 않았다. 학습률 0.0003은 인접 Epoch 변동을 42.75% 줄였지만 후반 오차가 5.45% 증가해 현재 예산의 주 후보로 기각한다.

Test는 43·44·45 순서로 Dropout 9·12·9 Epoch, 기본 양쪽 5·11·8 Epoch와 손목 4·11·9 Epoch를 평가한다. 각 실행에서 최저 Validation 체크포인트를 쓴다. 5Hz 규칙을 그대로 적용하고 3개 시드의 Test RMSE 산술평균을 주 지표로 삼는다. 같은 Test에서 시드나 모델을 다시 고르지 않는다. 작업은 단일 지시의 그리퍼 관측 추정에 한정된다.

[지표](results/phase05-visual-stability-v2/stability.json) · [학습 곡선](figures/phase05/stability.png) · [선택 고정 코드](research/phase05_gripper_test.py)

## 2026-12-14 · Phase 5d · 고정 후보의 Test 결과로 적용 범위 재검토

**Dropout 일반화 효과는 추가 검증 필요.** 위의 Test 전 조건부 채택은 5개 검증 에피소드에서 관측한 효과로 한정한다. `phase05-visual-stability-v2`의 양쪽 기본·손목 모두 3개 시드 중 43에서만 후반 Train 감소와 Validation 증가가 동반됐다. 기본 CNN은 인접 Epoch 24구간 중 21구간에서 E4의 검증 MSE 기여분 변화가 가장 컸다. 여러 시드에 공통된 지속적 과적합으로 판정할 근거가 약하다.

`phase05-gripper-test-v1`에서 고정한 9개 가중치의 Validation RMSE를 0.000001 이내로 복구했다. 4개 독립 Test 에피소드의 452개 영상 쌍에서 시드 평균 RMSE는 기본 1.64695, 손목 1.80898, 주 후보 Dropout 1.73189였다. 기본 대비 Dropout의 14.33% 후반 Validation 개선은 최종 Test에서 5.16% 악화로 바뀌었다. 손목은 학습 시간이 기본 25.87초보다 짧은 10.36초였으나 Test 오차는 9.84% 컸다. 세 조건 모두 T4의 순전파 p95가 2ms 이내였고 전체 제어 시간은 측정하지 않았다.

기본 CNN을 계속 비교 기준으로 사용한다. Test 순위로 채택 모델을 바꾸지 않는다. 새 물체와 장면의 독립 에피소드에서 동일 시드 비교를 반복해야 한다. 과제는 한 가지 작업에서 그리퍼 관측을 읽는 것으로 제한했다.

[상세 해석](reports/phase05_computer_vision.md) · [고정 평가](results/phase05-gripper-test-v1/gripper_test.json) · [시드별 결과](figures/phase05/gripper_test.png)

## 2026-12-14 · Phase 5e · 검출과 추적 후보의 사용 범위

**YOLO11n-seg와 동일 범주 IoU 연결은 라벨 검토 후보 생성에 조건부 채택한다.** `phase05-vision-samples-v1`의 Train 34개 에피소드 중 첫 에피소드에서만 `phase05-yolo-interface-v1`을 실행했다. 사전학습 가중치를 동결하고 원본 640×480의 상단·손목 19장씩에서 상자와 마스크 274쌍의 형태를 확인했다. 선택 근거는 정답이 부족한 상황에서 동일 모델로 상자·범주·마스크를 함께 조사할 수 있고, 작은 표본에서 빈 검출과 실제 마스크의 처리가 확인됐다는 점이다.

신뢰도 0.25에서 상단 대표 5장과 손목 대표 5장 중 후보가 있는 장수는 각각 5장과 3장이었다. 0.50으로 올리면 각각 5장과 1장이다. 상단의 ID 3개는 15프레임 동안 유지됐고 손목의 12개는 최장 4프레임이었다. CPU predict p95는 각각 278.51ms, 245.23ms다. 배경의 안정적 오검출과 손목의 빠른 시야 변화가 모두 가능하다. 독립 라벨과 추적 정답이 없어 파지 대상과 일치하는지는 확인할 수 없다.

**정책 입력과 실제 파지 위치로 활용하려면 추가 검증이 필요하다.** `phase05-yolo-tracking-v1`에는 같은 조건으로 전체 Train 표본을 확인할 코드를 저장했다. 카메라별 추론 속도와 후보 분포를 확인하고, 검출 결과를 보지 않은 검토자가 라벨링한 별도 표본에서 탐지·분할 성능을 평가해야 한다. 좌표 변환에는 추가로 카메라와 로봇 사이의 보정이 필요하다.

[검사 코드](research/phase05_yolo_tracking.py) · [CPU 지표](results/phase05-yolo-interface-v1/interface.json) · [범위와 검증 조건](reports/phase05_computer_vision.md)

## 2026-12-14 · Phase 5e·5f · 상단 카메라의 긴 추적을 해석하는 범위

**탐색용 후보 생성만 조건부 채택한다.** 위의 첫 에피소드 판단을 `phase05-yolo-tracking-v2`와 `phase05-track-audit-v1`에서 34개 Train 에피소드로 넓혔다. 같은 신뢰도 0.25와 IoU 0.30에서 ID가 다음 프레임까지 연결되는 비율의 클립 평균은 상단 93.73%, 손목 71.41%였다. 34쌍 중 31쌍에서 상단이 높았다. 단일 이미지 predict p95는 상단 T4 24.09ms, 손목 T4 18.68ms다. 두 장치의 사용은 확인했다.

상단에서 15프레임 동안 유지된 ID 115개 중 87개는 중심의 최대 반경이 5픽셀 이내였다. 고정 배경과 정지 물체의 비중을 알 수 없으므로 이 결과로 카메라를 고르거나 검출을 파지 정답으로 사용할 수 없다. 보정 파일과 독립 정답이 확보되면 검출·분할·추적 정확도와 로봇 좌표 오차를 평가한다. Phase 6은 검증한 시점의 상태와 명령을 사용하며 두 영상과 동결 특징의 가치만 따로 확인한다.

[카메라별 결과](results/phase05-yolo-tracking-v2/candidates.json) · [마스크 복원 및 추적](results/phase05-track-audit-v1/track_audit.json) · [분석](reports/phase05_computer_vision.md)

## 2026-12-14 · Phase 6a · 관절 상태 이력을 선형 기준에 포함

**Ridge H8을 동일 작업의 오프라인 명령 모방 기준으로 조건부 채택한다.** `phase06-bc-baselines-v1`의 동일한 Train 3,827개와 Validation 490개 시점에서 자세 유지와 이력 0·1·4·8개를 비교했다. 현재 상태만 쓰면 RMSE 0.162064로 자세 유지 0.164702와 가까웠다. 직전 상태를 추가하면 0.080267, H4는 0.073709, H8은 0.072217이었다. H0 대비 H8은 55.44%, H4 대비 2.02% 감소했다. H4의 적합은 8.13ms, H8은 19.90ms이며 단일 predict p95는 각각 0.105ms와 0.110ms다. H4도 8개 이력을 확보하기 어려운 조건에서 비교할 가치가 있다.

`phase06-bc-check-v1`에서 저장한 선형 가중치 4개로 검증 RMSE가 그대로 재현됐다. H8의 표준화 제곱오차 중 73.13%가 그리퍼에 남았다. 이력과 영상의 추가 효과를 확인할 때 전체, 팔 5축, 그리퍼의 오차와 시드별 안정성 및 비용을 따로 본다. 5개 검증 에피소드와 단일 지시에 한정되며 Task Success와 실기 성능은 미확인이다. `phase06-bc-gpu-v1`의 7개 신경망은 입력 형상만 점검했다. 3시드 비교와 최종 평가 전이므로 **추가 검증 필요**다.

[Phase 6 보고서](reports/phase06_behavior_cloning.md) · [이력 비교](results/phase06-bc-baselines-v1/bc_baselines.json) · [재현 및 형상](results/phase06-bc-check-v1/bc_check.json)

## 2026-12-14 · Phase 6b · 최종 평가 전 후보 고정

[GPU v2 원본](results/phase06-bc-gpu-v2/bc_gpu.json)과 [곡선](figures/phase06/bc_learning.png)을 검증했다. 시드별 최소 Validation RMSE의 산술평균이 가장 낮은 **H8 + CNN을 명령 모방 주 후보로 조건부 채택**한다. 이력 MLP 대비 0.067790→0.065586으로 3.25% 개선했다. 그리퍼는 5.32% 개선했으나 팔은 1.08% 악화했고, 순전파 p95는 0.757→2.443ms였다. 시드 43은 영상 추가 시 전체 오차도 증가했다. 이력 없는 영상 모델의 대조군은 해당 범주 최저 RMSE인 소형 ResNet으로 고정한다.

Test에서는 시드 43·44·45 순으로 history_cnn 12·16·16, history 20·8·13, state 9·19·11, resnet 12·14·13 Epoch를 사용한다. 자세 유지와 Ridge H0·H8도 같은 5Hz 공통 시점에서 평가한다. 후보별 주 지표는 각 시드의 Test 명령 표준화 RMSE를 산술평균한 값이다. 원래 의문인 영상 추가 효과는 history_cnn과 history의 차이로 본다. 에피소드 평균, MAE, 팔·그리퍼와 원 단위 관절 오차를 보조 지표로 둔다. 재로드 시 Validation RMSE 편차 0.0001 미만을 요구한다. Test 순위로 후보·시드·설정을 다시 고르지 않는다. Phase 5에서 그리퍼 관측을 평가한 같은 4개 에피소드이므로 별개의 새 장면으로 해석하지 않는다.

## 2026-12-14 · Phase 6c · Test 후 적용 범위

**H8 + CNN을 단일 지시의 오프라인 명령 모방에 조건부 채택한다.** 위의 고정 후보를 바꾸지 않았다. [phase06-bc-test-v1](results/phase06-bc-test-v1/bc_test.json)에서 14개 재현 검사를 통과했다. Test 4개 에피소드 444시점에서 H8 MLP 대비 0.070412→0.067031(4.80% 감소), H8 Ridge 대비 10.20% 감소했다. 네 에피소드의 시드 평균이 모두 개선됐다. 반면 시드 43은 악화했다. 그리퍼가 7.10% 개선됐고 팔은 1.77% 악화했다. 단일 추론 p95는 H8 MLP 0.757ms, 주 후보 2.443ms로 약 3.23배다. 팔 단독과 연산 비용 비교를 위해 두 H8 기준을 남긴다.

실기 적용 전에는 독립적인 장면과 닫힌 루프 평가가 필요하다. Phase 7에서는 5Hz 입력 간 30Hz 명령의 누락을 보완하는 효과와 시야별 정보를 조사한다. [상세 분석](reports/phase06_behavior_cloning.md) · [관절별 결과](figures/phase06/bc_test.png)

## 2026-12-14 · Phase 7a · 5Hz 관측 사이에 보낼 30Hz 명령

[phase07-chunks-v1](results/phase07-chunks-v1/chunks.json)에서 6개 시점별 Ridge 예측을 **선형 기준으로 채택**한다. 한 명령을 6회 반복한 Validation 표준화 RMSE 0.164594에 비해 0.140812로 14.45% 감소했다. K8, K16의 과거·현재 예측을 같은 비중으로 섞으면 각각 0.154087, 0.215353으로 증가했다. 이 선형 모델의 균등 평균은 기각하고, 학습 구조가 다른 ACT에서는 같은 체크포인트에 대해 두 방식을 비교한다. Test와 실제 제어는 미검증이다. [시차별 그래프](figures/phase07/chunks.png)

## 2026-12-14 · Phase 9 · 전체 Train 학습 시점

사용자 지시에 따라 Phase 6~8은 소규모 영상 초기 검증으로 유지한다. [Phase 9 규칙](AGENTS.md)과 [설계](DESIGN.md)에 9a 데이터 확대, 9b 전체 Train 재학습, 9c MuJoCo 작업 성공률 비교를 명시했다. 현재 34개 영상 Train 에피소드에서 고른 3,827시점으로는 다른 작업이나 장면에 대한 일반화를 판단하기 어렵다. 전체 학습 때는 30Hz의 모델별 유효 시점을 모두 쓰며 사용률을 확인한다. 영상 없는 관절 시연은 관절 전용 모델에 활용한다. 대규모 학습과 MuJoCo 정책 평가는 아직 수행하지 않았다.

## 2026-12-15 · Phase 7b · ACT의 비교 조건과 후보 선택

**경량 ACT는 추가 검증 필요.** [phase07-act-check-v1](results/phase07-act-check-v1/act_check.json)에서 8개 구성의 형상, 패딩 제외, 정답 없는 추론을 확인했다. CPU 13.34초, 구성별 205,206~331,750개 파라미터다. [phase07-act-gpu-v1](https://www.kaggle.com/code/geekdele/so101-phase07-act-gpu/versions/1)은 코드만 저장했다. 학습 성능과 GPU 비용은 미측정이다.

각 구성·시드에서 시간 평균을 적용하기 전 Validation 6시점 RMSE가 가장 낮은 가중치를 고정한다. 같은 가중치로 시간 평균의 효과를 측정하고, 시드 43·44·45의 RMSE 산술평균이 가장 낮은 조합을 주 후보로 삼는다. K=1은 반복 대조군이다. [7a 선형 기준](results/phase07-chunks-v1/chunks.json) 0.140812와 같은 명령에서 비교한다. Phase 6의 단일 시점 점수와 직접 순위를 매기지 않는다.

Test 전에 재현성, 시드·에피소드별 편차, 그리퍼와 팔 오차, 학습 비용, 추론 p95를 검토해 후보와 대조군을 고정한다. 동작 성공률과 실제 30Hz 적합성은 Phase 9에서 별도로 판단한다. [수식과 비교 설계](reports/phase07_act.md)

## 2026-12-15 · Phase 7b · Test 전 후보와 대조군 고정

[phase07-act-gpu-v2](results/phase07-act-gpu-v2/act_gpu.json)와 [학습 곡선](figures/phase07/act_learning.png)에서 24개 실행을 검증했다. **CVAE를 제거한 두 시야 H8·K=8, 시간 평균 미적용을 주 후보로 조건부 채택한다.** 세 시드 평균 Validation RMSE가 0.140272로 최저였다. CVAE 사용 시 0.161551이었다. 시점별 Ridge 0.140812보다 0.38% 낮지만 팔은 0.087808에서 0.094856으로 악화하고 그리퍼는 0.283578에서 0.270305로 개선됐다. 검증 시연 5개 중 3개에서만 선형 기준보다 좋았다. 후보의 단일 추론 p95는 4.239ms, 시드당 평균 학습·검증 시간은 32.55초였다.

시드 43·44·45 순서로 no_cvae 14·14·12, k8 14·13·8, k1 14·6·14, state 6·8·8 epoch를 고정한다. Phase 6 H8 + CNN 12·16·16의 명령을 6회 반복하는 대조군, H8 Ridge 반복·시점별 예측도 포함한다. Test를 열기 전 CPU의 Validation RMSE 재현 편차가 각각 0.0001 미만이어야 한다. 동일한 4개 Test 시연의 6시점 표준화 RMSE를 시드별로 계산해 산술평균한다. 팔·그리퍼와 시연별 오차를 함께 보고 Test 결과로 모델과 가중치를 다시 선택하지 않는다.

## 2026-12-15 · Phase 7c · 관측 사이의 여섯 명령을 예측하는 모델

**CVAE를 제거한 H8·양쪽 영상 K=8 ACT를 오프라인 비교용으로 조건부 채택한다.** [phase07-act-test-v1](results/phase07-act-test-v1/act_test.json)에서 17개 재현 검사 후 Test 444개 관측·2,655개 명령을 평가했다. 후보의 표준화 RMSE 0.134659는 시점별 Ridge 0.137253 대비 1.89%, BC H8 + CNN 반복 0.146825 대비 8.29% 감소했다. [시연별 비교](figures/phase07/act_test.png)에서 Ridge 대비 4개 중 3개가 개선됐고 그리퍼는 5.36% 개선했지만 팔 5축은 6.51% 악화했다. Ridge도 유지한다. 30Hz로 매번 관측하는 BC, 독립 장면, 폐루프 성공률과 전체 지연을 확인한 후 재검토한다. [보고서](reports/phase07_act.md)

## 2026-12-15 · Phase 8a·8b · 생성 모델의 평가 기준 고정

**Diffusion Policy는 추가 검증 필요.** [phase08-diffusion-check-v1](results/phase08-diffusion-check-v1/diffusion_check.json)에서 잡음 역산 최대 오차 4.47×10⁻⁷, 패딩 변경 시 손실 차이 0, 6·12개 명령 적용 범위의 일치를 확인했다. Kaggle CPU 11.02초다. [phase08-diffusion-gpu-v1](https://www.kaggle.com/code/geekdele/so101-phase08-diffusion-gpu/versions/1)은 코드만 저장했다.

[7b](results/phase07-act-gpu-v2/act_gpu.json)의 ACT 0.140272, 시점별 Ridge 0.140812와 같은 명령에서 비교한다. [8b 설계](reports/phase08_diffusion_policy.md)에 따라 복원 8회, 실행 길이 6으로 고정하고 초기 잡음 803·804·805로 각각 채점한 Validation RMSE 평균으로 가중치를 선택한다. 학습 시드 43·44·45의 평균으로 후보를 정한다. 복원 횟수를 바꾼 경우와 12개 실행은 비용·민감도 확인용이다. 예측 분산, 시드 안정성, 팔과 그리퍼별 오차 및 지연을 검토해 최종 평가 범위를 정한다.

## 2026-12-15 · Phase 8b · 활성함수를 비교할 기준 모델

**관절 이력 H8·K=8인 history를 확산 모델 내부 비교에 조건부 채택한다.** [phase08-diffusion-gpu-v2](results/phase08-diffusion-gpu-v2/diffusion_gpu.json)에서 사전 고정한 8회 복원·6개 명령의 Validation RMSE는 history 0.205266, rgb8 0.207172, rgb16 0.257839, current_rgb 0.284377이었다. history의 p95는 17.583ms, 최대 할당량은 1,246MiB였다. rgb8과의 차이 0.001906은 history의 학습 시드 표준편차 0.006194보다 작다. 영상이 불필요하다고 일반화하지 않는다.

ACT 0.140272 대비 명령 RMSE가 46.33% 높아 현 설정으로 ACT를 대체하는 안은 기각한다. 4회 복원은 0.199095와 p95 8.724ms로 개선됐지만 복원 횟수까지 동시에 바꾸지 않는다. [곡선](figures/phase08/diffusion_learning.png)에서 잡음 MSE와 명령 RMSE의 추이가 달랐다. 8c에서는 SiLU 기준의 시드 43·44·45별 7·14·10 epoch를 고정한다. 추가 최적화와 후보 선정에는 Validation만 사용하며 이미 평가한 Test로 튜닝하지 않는다.

## 2026-12-15 · Phase 8c · 잔차 블록 활성함수 비교 기준 고정

[phase08-activation-check-v1](results/phase08-activation-check-v1/activation_check.json)의 CPU 14.12초 검사에서 SiLU 선택 가중치 3개의 Validation 잡음별 RMSE 9개를 최대 편차 2.06×10⁻⁹ 미만으로 재현했다. 초기 모델 4개의 시드별 가중치 지문과 199,558개 모수 수가 같았다. 초기 ReLU에서 국소 도함수가 거의 0인 비율은 블록별 약 49.54~49.95%였으나 첫 블록의 입력 기울기 RMS는 2.457×10⁻⁵였다. 이 초기 검사만으로 기울기 소실이나 성능 우열을 판정할 수 없다.

**SiLU를 재사용 기준으로 채택하고 대안 세 가지는 추가 검증 필요로 둔다.** [phase08-activation-gpu-v1](https://www.kaggle.com/code/geekdele/so101-phase08-activation-gpu/versions/1)은 코드만 저장했다. 같은 시드와 잡음에서 네 잔차 블록의 함수만 바꾸고 세 학습 시드 평균 Validation RMSE로 후보를 정한다. 시드별 차이, 팔·그리퍼, MAE, 비용과 기울기를 함께 검토한다. 기존 가중치의 추론 지연은 같은 세션에서 다시 측정한다. 새 최적화는 기존 Test와 분리한다. [실험 설계와 한계](reports/phase08_activation.md)

## 2026-12-15 · Phase 8c · GELU를 후속 최적화에 조건부 채택

[phase08-activation-gpu-v2](results/phase08-activation-gpu-v2/activation_gpu.json)는 H8 관절 이력 모델에서 네 잔차 블록의 함수만 바꿨다. 같은 세 시드의 Validation 명령 RMSE 평균은 GELU 0.203784, Mish 0.204758, ReLU 0.205130, SiLU 0.205266이었다. **GELU는 8d 기준으로 조건부 채택한다.** SiLU보다 0.001483(0.72%) 낮았고 세 시드 모두에서 감소했다. MAE 1.38%, 팔 1.01%, 그리퍼 0.58% 개선과 달리 Shoulder Pan은 0.55% 악화했고 p95는 17.564→17.691ms로 늘었다. [학습 곡선](figures/phase08/activation_learning.png)의 최저 epoch와 종료 시점은 시드별로 네 함수에서 같았다.

Mish와 ReLU는 각각 세 시드 중 한 개에서만 개선해 주 후보로 선택하지 않았다. SiLU는 대조군으로 유지한다. 다섯 시연을 반복 사용했고 ACT 대비 오차가 여전히 45.28% 높아 정책 교체 근거는 부족하다. 미사용 시연과 실제 제어 비용을 확인한 후 재검토한다. [관절별 지표 및 기울기](reports/phase08_activation.md)

## 2026-12-15 · Phase 8d · 학습률을 먼저 고정하는 기준

**최적화 결과는 추가 검증 필요.** [phase08-optimization-check-v1](results/phase08-optimization-check-v1/optimization_check.json)에서 GELU 7·14·10 epoch의 잡음별 검증 RMSE를 최대 편차 4.61×10⁻⁹ 미만으로 재현했다. CPU 25.86초, 예제 벡터 갱신 수식 18개 차이는 0이었다. [phase08-optimization-gpu-v1](https://www.kaggle.com/code/geekdele/so101-phase08-optimization-gpu/versions/1)은 코드만 저장했다.

[8d 보고서](reports/phase08_optimization.md)의 1단계에서 AdamW 0.0005 결과를 재사용해 0.0001·0.001과 비교한다. 같은 세 학습 시드에서 세 잡음별 Validation RMSE를 평균하고 최소인 학습률을 고정한다. 2단계에서 같은 학습률로 Adam과 RMSprop을 비교한다. 각 시드의 차이, 초기 갱신 안정성, 팔·그리퍼 오차와 비용을 검토한다. AdamW에서 고른 값이 다른 방식의 최적 학습률이라는 보장은 없다. Test를 열지 않고 이후 손실 비교에 쓸 후보를 판단한다.

## 2026-12-17 · Phase 8d · 관절 확산 모델에 Adam 0.001 조건부 채택

[phase08-optimization-gpu-v2](results/phase08-optimization-gpu-v2/optimization_gpu.json) · [학습 곡선](figures/phase08/optimization_learning.png) · [비교 조건](reports/phase08_optimization.md)

8c의 GELU와 5개 검증 시연, 학습 시드 43·44·45와 잡음 803·804·805를 유지했다. AdamW 학습률 0.0005→0.001에서 6시점 Validation RMSE가 0.203784→0.200410으로 세 시드 모두 개선됐다. 0.0001은 0.223628로 현재 예산에서 기각한다. 0.001의 Adam은 0.199891, RMSprop은 0.204252다. Adam은 같은 학습률의 AdamW보다 평균 0.26% 낮고 그리퍼 오차가 줄었으나 팔은 악화했고 한 시드에서는 순위가 바뀌었다. 평균 학습 9.53초, 추론 p95 17.57ms다. AdamW 기준을 유지하며 관절 확산의 전체 학습에만 Adam을 조건부 채택한다. 영상 모델은 8b의 설정을 유지한다. 8e·8f는 사용자 지시에 따라 전체 학습 이후에 검토한다.

## 2026-12-17 · Phase 9a·9b · 30Hz 전체 학습, H8 기준선 채택

[phase09-full-joint-v1](results/phase09-full-joint-v1/full_joint.json) · [phase09-full-video-v1](results/phase09-full-video-v1/full_video.json) · [phase09-full-check-v1](results/phase09-full-check-v1/full_check.json) · [실행 조건과 제약](reports/phase09_mujoco.md)

**H8을 기준선으로 채택한다.** 관절 Train 1,974,306개 전체에 적합하고 Validation 250,168개에서 현재 상태만 쓰는 Ridge 0.157631 대비 H8 0.084735로 46.24% 개선했다. 178개 검증 작업 ID별로도 H8이 우세했다. H8 fit 2.20초, 전처리 후 단일 입력 p95 0.136ms였다. 영상 대응 관절 23,289개에서는 0.160044→0.069816으로 56.38% 줄었다. 현재 자세에서 어떤 방향으로 이동 중인지 이력이 보완한다는 가설과 부합한다. 지시 이해와 파지 성공 여부는 아직 검증하지 않았다.

**신경망은 추가 검증 필요.** 복원한 6개 가중치의 첫 명령 RMSE 최대 편차는 1.653×10⁻⁶ 미만이었다. [phase09-full-gpu-v1](https://www.kaggle.com/code/geekdele/so101-phase09-full-gpu/versions/1)은 코드만 저장했다. 한 시드로 관절 전체와 영상 전체를 각각 사용한다. 첫 자세 반복과 미래 마스크로 양쪽 끝을 살리고 매 epoch 중복·누락을 검사한다. 초기 모델도 같은 30Hz Validation 시점에서 평가하고 작업별·그리퍼 오차와 지연을 함께 본다. 영상은 같은 34개 시연이고 검증 작업 82개 ID가 관절 Train에 없다. 추가 장면, 독립 Test와 MuJoCo 성공률을 확보하면 채택 근거를 재검토한다.

## 2026-12-17 · Phase 9b · BC의 첫 명령 예측 성능과 후기 과적합

[phase09-full-gpu-v3 지표](results/phase09-full-gpu-v3/rendered_metrics.json) · [6개 학습 곡선](figures/phase09/full_learning.png) · [비교 조건과 산출물 한계](reports/phase09_mujoco.md)

**관절 BC 14 epoch와 영상 BC 8 epoch를 30Hz 첫 명령 오차 비교용으로 조건부 채택한다.** 관절에서는 BC 0.062411, ACT 0.083931, Diffusion 0.099329였고 영상에서는 각각 0.057646, 0.063243, 0.092996이었다. 영상 BC의 p95는 1.978ms, 영상 ACT 4.878ms, 영상 Diffusion 18.499ms였다. 영상 BC의 8→12 epoch에서 Train RMSE는 11.10% 감소하고 Validation은 4회 연속 증가해 3.70% 악화했다. 최저점 기준을 유지하고 12 epoch 최종 가중치 사용은 기각한다. 관절 BC는 마지막이 최저였다. 기존 모델과 같은 시점에서 두 BC가 각각 27.46%, 11.65% 개선했다.

영상 Diffusion의 마지막 격차 −0.000099는 일반화 우위의 근거로 부족하다. 영상 BC의 최저 검증 오차가 38.01% 낮았고, 시드 한 개, 영상 검증 5개와 첫 명령 채점만 확인했다. 시퀀스 품질과 작업 성공률에서의 우열은 추가 검증이 필요하다. [phase09-artifacts-v1](results/phase09-artifacts-v1/artifacts.json)에서 세션 종료 뒤 해당 가중치가 마운트되지 않았다. 검증 결과와 배포 가능한 가중치 확보 상태를 구분한다. Test와 폐루프 평가 전 체크포인트 복원 및 점수 재현이 필요하다.

## 2026-12-17 · Phase 9b · 영상 Diffusion만 학습 기간 비교

**기간 연장 효과는 추가 검증 필요.** [phase09-diffusion-epochs-v1](https://www.kaggle.com/code/geekdele/so101-phase09-diffusion-epochs/versions/1)은 비공개 코드 저장본이다. 영상은 11→14 epoch에 검증 오차가 0.096466에서 0.092996까지 더 낮아졌고 관절은 7→11 epoch에 Train·Validation이 함께 악화했다. 이번 비교는 영상만 수행한다. 기존 14 epoch 합계 204.3초를 기준으로 약 438초의 학습 구간을 예상한다. 실제 시간과 성능은 미측정이다.

[실험 코드](research/phase09_diffusion_epochs.py)는 기존 분할과 시드 43, 학습률과 모델을 유지해 같은 실행에서 14와 30의 고정 시점을 비교한다. 주 지표는 803 잡음의 30Hz 검증 RMSE다. 14와 30 이내 최저점의 차이는 보조 지표로 사용한다. 잡음 804·805와 시연별 결과, 그리퍼 오차와 비용까지 확인한 후 기간을 결정한다. 기존 여섯 모델의 전체 재학습과 별도 손실·구조 탐색은 하지 않는다.

## 2026-12-17 · Phase 9b · 영상 Diffusion 연장과 복원

**영상 Diffusion의 학습 상한 30 epoch와 29 epoch 체크포인트를 조건부 채택한다.** 앞의 기간 비교 보류 판단을 [phase09-diffusion-epochs-v2](results/phase09-diffusion-epochs-v2/epochs.json)와 [phase09-diffusion-replay-v1](results/phase09-diffusion-replay-v1/diffusion_replay.json)로 갱신했다. [학습 곡선](figures/phase09/epochs.png) · [시점별 오차](reports/phase09_mujoco.md#8-영상-diffusion의-학습-기간-비교)

학습 시드 43의 같은 실행에서 잡음 803의 고정 14→30 epoch 검증 RMSE가 0.092990에서 0.079625로 14.37% 감소했다. 3개 잡음과 5개 시연의 모든 조합에서 개선됐으므로 학습 기간을 늘린 근거가 있다. 두 T4에서 총 학습 구간은 406.43초였다. 29 epoch는 0.078030으로 최저였고 CPU에서 다시 읽어 검증한 8개 예측 시점 모두 14·30보다 낮았다. 30에서 잡음 MSE가 더 줄어도 첫 명령 오차는 2.04% 악화했다. 이번 비교에서는 29를 고정하고 추가 연장을 보류한다.

**첫 명령 예측의 우선 후보는 여전히 전체 영상 BC다.** 초기 9b의 8 epoch BC가 0.057646으로 29 epoch Diffusion보다 26.12% 낮았고 p95도 1.98ms 대 20.34ms였다. BC 후반의 과적합 징후는 최저점 저장과 조기 종료를 지지한다. 시드와 시연이 제한됐고, 실제 파지 성공률이나 폐루프 안정성에서 순위가 달라질 수 있다. 동일 장면의 MuJoCo 결과로 재검토한다.

## 2026-12-17 · Phase 9b · BC와 Diffusion 혼합

**초기 BC에서 혼합 효과 확인, 전체 영상 정책 채택은 추가 검증 필요.** [phase09-hybrid-pilot-v1](results/phase09-hybrid-pilot-v1/hybrid_pilot.json) · [곡선과 수식](reports/phase09_hybrid.md) · [phase09-bc-hybrid-v1](https://www.kaggle.com/code/geekdele/so101-phase09-bc-hybrid/versions/1)

Kaggle CPU 76.46초의 예비 비교는 저장된 5Hz 학습 BC와 30Hz Diffusion을 같은 2,982개 검증 시점에서 평가했다. 두 잔차를 같은 단위로 복원해 혼합한 결과 70 대 30이 803에서 0.062437로 초기 BC보다 0.002812 낮았다. 세 잡음 평균도 3.79% 개선됐고 한 시연씩 제외해도 같은 비율이 선택됐다. 그리퍼는 5.77% 개선됐지만 손목 회전은 1.61% 악화했다. 시연 5개를 모델 선택에 반복 사용했고, 기존 전체 BC보다 오차가 8.31% 높았다.

기존 전체 BC 가중치가 없어 영상 BC만 다시 학습한다. Diffusion은 재사용한다. 전체 BC의 단독 성능을 재현한 뒤 같은 비율 후보와 양쪽 단독 정책을 함께 비교한다. 비율을 미리 70 대 30으로 고정하지 않는다. 두 모델을 실행하는 비용, 잡음·시연별 개선, 관절별 손실과 30Hz 제어 여유를 확인하고, 폐루프 검증 전까지 최종 정책 선정을 보류한다.

## 2026-12-17 · Phase 9b · 30Hz 영상 BC와 혼합의 역할 분리

[phase09-bc-hybrid-v2](results/phase09-bc-hybrid-v2/hybrid.json) · [phase09-hybrid-replay-v1](results/phase09-hybrid-replay-v1/hybrid_replay.json) · [학습 곡선](figures/phase09/hybrid.png) · [변화량 그래프](figures/phase09/hybrid_replay.png) · [상세 보고서](reports/phase09_hybrid.md)

**BC 8 epoch를 30Hz 제어 검증의 첫 후보로 조건부 채택한다.** 전체 영상 Train 34개 시연의 모든 시점을 두 T4에서 144.02초간 학습했다. 시드 43에서 검증 8→12 epoch에 Train RMSE가 11.07% 감소하는 동안 Validation RMSE가 4회 연속 증가해 총 3.64% 악화했다. 12 epoch 사용을 기각한다. 8 epoch와 이번 최저점으로 각각 저장한 두 모델은 복원 후 텐서가 일치했다.

**첫 명령 오차 비교에는 BC 80%와 Diffusion 20%를 조건부 채택한다.** 앞선 5Hz BC 혼합 예비 실험에서 보류한 판단을 갱신했다. 전체 BC와 고정한 29 epoch Diffusion을 혼합하니 같은 검증 2,982시점에서 잡음 803 기준 0.057666→0.056731로 1.62% 개선됐다. 세 잡음 평균도 1.47% 개선됐으나 한 시연은 세 잡음에서 모두 악화했다. 기존 70 대 30은 이번 주 지표에서 0.057347이었다. [정책 구성](results/phase09-bc-hybrid-v2/policy.json)의 80 대 20을 유지한다.

**실시간 제어에서 혼합 정책으로 BC를 교체하려면 추가 검증이 필요하다.** 같은 조건에서 추론 p95가 1.76→20.70ms로 늘었다. 2,977개 연속 쌍의 변화량 오차도 세 잡음 평균 1.02% 증가했다. 이는 실기 진동을 측정한 결과가 아니다. 한 학습 시드와 검증 다섯 시연만 사용했다. 동일 장면 MuJoCo의 파지·배치 성공률과 충돌률, 카메라부터 명령 전달까지의 30Hz 지연을 확인한 뒤 재검토한다.

## 2026-12-17 · Phase 9c · 영상 정책의 폐루프 검증

[상세 조건 및 판정](reports/phase09_simulation.md) · [phase09-roll-bc-v1](results/phase09-roll-bc-v1/bc.json) · [phase09-roll-diffusion-v1](results/phase09-roll-diffusion-v1/diffusion.json) · [phase09-onset-v1](results/phase09-onset-v1/onset.json)

**현 상태의 실기 적용은 네 정책 모두 기각한다.** 9b의 BC와 80 대 20 혼합은 오프라인 비교 기준으로만 유지한다. 원통형 통과 같은 초기 배치 5개에서 48초씩 실행한 결과 BC·Diffusion·혼합·초기 ACT 각각 파지 0/20, 작업 0/5였다. Kaggle CPU에서 관측 포함 시드별 최악 p95는 36.40~45.89ms였다. 초기 ACT는 5Hz 학습본이다. 정답 위치를 쓰는 사각 통 IK의 3/5는 별개다.

**관절 범위 확대만으로 해결한다는 가설은 기각한다.** BC 3초 진단에서 모의 명령 제한이 363/450에서 0으로 줄었으나 팔 변화 RMS는 6.921°에서 6.904°에 그쳤다. 과거 변위를 0으로 입력하면 0.517°로 감소했다. H8 이력과 구동 응답의 상호작용은 추가 검증이 필요하다. 실물과 모의 응답을 대조하고 미사용 배치에서 파지·안착·충돌·지연이 개선될 때 재검토한다.

## 2026-12-17 · Phase 9c · 최초 실패의 재현 기록

[20개 실행과 시간·오차](reports/phase09_telemetry.md) · [집계](results/phase09_telemetry/analysis.json)

**MCAP과 CSV 병행을 채택한다.** MCAP은 자세·접촉·영상의 공통 시각과 ROS 메시지 형식을 보존한다. CSV는 재생 구간을 바로 분석할 수 있다. 추가 기록 비용은 정책별 313~418초였다. 기록 시 원래 명령을 사용해 28,800시점의 제어를 보존했다. 재계산한 센서는 실기 측정과 구분한다. 다른 시뮬레이터나 보정값으로 이동하면 기존 기록과 복원 오차를 다시 대조한다.

## 2026-12-17 · Phase 9c · 초기 증폭과 그리퍼 제어

- **첫 명령만 줄이는 해결책은 기각한다.** [phase09-pulse-v1](results/phase09-pulse-v1/pulse.csv)의 네 정책 × 다섯 배치에서 첫 목표 절반은 두 번째 목표를 37.63% 줄였다. 동일한 2차 관측에서 팔 이력만 절반으로 바꿔도 33.64% 감소했다. 첫 명령을 0으로 해도 20/20회가 0.133초 안에 학습 최고 속도를 넘었다. 로컬 CPU 11.79초. 이력 제거는 진단에만 채택한다. 3초 대조 95.89초에서 ACT의 native 초과가 17.3%에서 56.2%로 늘었다.
- **팔 지연 3과 kv 4배는 시연 응답 비교에 조건부 채택한다.** [phase09-match-v1](results/phase09-match-v1/match.json)에서 5축의 시차 4프레임과 33ms 이동량을 근사했다. 지연 2 결합은 속도·가속도 오차가 더 작아 추가 검증이 필요하다. [F의 48초 평가](results/phase09-ablation-f-v1/F.json)는 CPU 279.39초, 손 충돌 561 → 43프레임, 가속도 RMS 28.81 → 38.81rad/s², 파지 0/20이었다. 작업 정책이나 실기 제어 설정으로 채택하지 않는다.
- **그리퍼 힘 제한 2배 적용은 기각한다.** [F](results/phase09-pulse-v1/F.json)와 [J](results/phase09-pulse-v1/J.json)의 같은 로컬 조건에서 무부하 시차 개선과 달리 접근 중 닫힘이 5/5회 빨라졌다. 손 충돌과 파지 결과도 개선되지 않았다. 미사용 배치에서 물체 접근 시점의 개구 폭과 같은 물체 양측 하중 유지, 실제 파지·안착, 충돌 감소가 함께 확인될 때 재검토한다.

[상세 해석과 재현 조건](reports/phase09_response.md) · 20개 조합은 장면을 공유하고, 실기 지연 및 실제 패드 간격은 미확정이다. 영상과 작업 목표에 대한 민감도를 먼저 확인한다. 재학습과 강화학습 단계 진입은 보류한다.

## 2026-12-17 · Phase 9c · BC에서 팔 명령 지연 3프레임 기각

[phase09-spectrum-v1](results/phase09-spectrum-v1/spectrum.json) · [phase09-delay-mask-v1](results/phase09-delay-mask-v1/) · [검증과 한계](reports/phase09_spectrum.md)

- **현재 BC 폐루프에서 G와 F를 기각한다.** 직전 결정의 F 조건부 채택 범위는 고정 시연의 응답 비교로 유지한다. 8 epoch BC와 동일 5배치, 각 48초에서 3프레임 지연만 추가하면 5Hz 이상 비중은 A 1.52% → G 83.02%, 감쇠를 4배로 고정해도 C 1.58% → F 77.55%였다. F는 G보다 가속도 RMS가 28.7% 작았지만 두 조건 모두 약 6Hz 진동과 파지 0/20이 남았다. E도 파지 0/20이었다.
- **팔 이력 제거는 진단 용도로만 채택한다.** Kaggle CPU 20회 총 188.40초. 첫 10초에서 팔 변위를 0으로 두면 F의 6Hz 부근 속도 RMS가 99.6% 줄었지만 G는 11.9% 줄고 5/5배치에서 6Hz가 남았다. 이력만으로 모든 진동을 설명할 수 없다. 팔 지연 0~3을 같은 감쇠와 그리퍼 조건에서 분리하고 미사용 배치의 진동·충돌·파지·안착을 함께 개선할 때 재검토한다. 실기 지연은 미확정이다.

## 2026-12-17 · Phase 9c · 하한 진입 전에도 팔 이력 제거는 진단에 한정

[phase09-prelimit-v1](results/phase09-prelimit-v1/prelimit.json) · [상세 보고서](reports/phase09_prelimit.md). 이전 결정을 유지한다. **진단에는 채택하고 정책 적용은 기각한다.** 같은 BC 8 epoch의 5개 시드에서 하한에 가까워지기 전에도 가속도 RMS가 A 90.3%, C 91.1% 줄었다. 팔 이력을 지우면 10초 중 어깨 하한 부근 체류가 각각 78.8%, 70.9%여서 작업 수행을 위한 개선이라고 판단할 수 없다. 저장 기록의 Kaggle CPU 분석은 15.97초였다. 공통 시각이 짧고 새 파지 평가는 없다. 미사용 배치에서 하한 체류를 늘리지 않고 접근·파지·안착을 개선하면 재검토한다.

## 2026-12-17 · Phase 9c · 관절 입력 고정과 단일 큐브 접근

- **관절 입력 고정은 진단에만 채택한다.** [wrist-probe v1과 wrist-input v1](reports/phase09_wrist.md)에서 동일한 BC 8 epoch, A·C 각 5배치의 4초 결과를 비교했다. 팔꿈치 입력을 고정하면 어깨 하한 진입은 10/10에서 0/10으로 줄지만 6/10회 팔꿈치가 하한 근처로 갔다. 손목 하강 없이도 어깨 하한 진입 3/10이었다. 두 실행 합계 CPU 195.92초다. 실제 관측을 유지한 정책에서 다른 축의 한계 접근과 작업 결과까지 검증할 때 다시 평가한다.
- **색상 검출과 k-NN은 고정 장면 단일 큐브 접근에 조건부 채택한다.** [hover v1·v2](reports/phase09_hover.md)의 첫 30회는 당시 판정으로 0회 성공했다. v2의 새 배치에서 30/30 정지, 최종 수평 평균 오차 2.56mm, 높이 평균 절대오차 1.05mm였다. 150장면 CPU 68.30초였다. 다른 물체만 있는 10회를 보류로 분류했고 정지한 한 종류, 한 시작 자세만 확인했다. 기존 학습 정책의 성과로 합산하지 않는다. 영상 재확인과 부분 가림, 미사용 색상·조명·배치에서의 동작을 확인한 뒤 범위를 넓힌다.

## 2026-12-18 · Phase 9d~9g · 검출과 접근을 별도로 판정

[상세 보고서](reports/phase09_perception.md) · [기능별 현황](GAP_ANALYSIS.md) · [phase09-perception-v1](results/phase09-perception-v1/)

- **단독 RGB 기준선 유지.** [09f58d4](reports/phase09_hover.md)와 동일한 시드 6000~6029에서 RGB 30/30, YOLO+검사 29/30이다. 함께 움직인 29개에서 평균 최종 수평 오차는 2.50→3.50mm로 커졌다. 6015의 0.567은 문턱 0.60 미만이었다. 같은 Test에 맞춰 문턱을 낮추지 않는다.
- **YOLO 검출은 조건부 채택, 기본 허가와 대표색 v1은 기각.** grid-yolo v1의 두 클래스 mAP50:95는 RGB 0.273, YOLO 0.716이었다. 검출 p95는 1.71→3.90ms, CPU 학습·검증·저장 35.94초였다. localization v2의 같은 위험 장면 150장에서 기본 허가 6건, 대표색 4건, ExtraTrees 0건이 잘못 허용됐다. 정상은 각각 90·57·87/90이다. 색상 확인의 이득은 이 합성 분포에 한정한다.
- **고정 통 동반 정적 접근에 YOLO+ExtraTrees 조건부 채택.** localization v2에서 허용한 장면의 위치 오차 p95는 큐브 5.48mm, 통 5.63mm였다. detect-reach v1에서 통 동반 30/30, 총 CPU 71.20초였다. 목표는 열린 집게의 정지까지다. 실제 깊이·이동 중 재인식·운반은 추가 검증 필요다. 카메라·조명 변화, 유사색과 가림의 새 표본에서 오허가, 정상 보류와 TCP 오차를 함께 재검토한다.
## 2026-12-18 · Phase 9d~9g · phase09-multi-v1

[이전 큐브·통 판단](reports/phase09_perception.md) · [새 비교와 수식](reports/phase09_multi.md) · [버전·산출물](reports/phase09_multi_files.md)

1. **등록 형상 구분에는 깊이 마스크와 ExtraTrees를 조건부 채택한다.** 색과 위치를 무작위화한 [204장 Test](results/phase09-multi-v1/regions_summary.csv)에서 macro F1 1.000, p95 15.36ms로 RGB .888, HSV .903보다 높았다. 같은 올바른 검출 671개의 [수평 RMSE](results/phase09-multi-v1/locations.csv)는 작업대 평면 7.764mm에서 깊이 1.184mm로 줄었다. 정확한 보정, 빈 작업대, 잘 떨어진 물체가 필요하다. [새 형상만](results/phase09-multi-v1/focus.csv) 36/48, 부분 가림 9/34, 미등록 6/48 오인이므로 임의 생활용품·실기에 확대하지 않는다.
2. **이번 다중 클래스 RGB 격자 두 모델의 접근 사용을 기각한다.** [동일 Test](results/phase09-multi-v1/grid_summary.csv)의 F1은 경량 .094와 전이 .123이다. 전이 비용은 72.30초와 p95 15.70ms, 경량은 68.52초와 6.94ms다. 전이로 평균 F1이 상대 30.4% 증가했어도 [과거 영상의 큐브](results/phase09-multi-v1/grid_per_class.csv)가 기존 165/180에서 둘 다 0/180으로 하락했다. 기존 전용 모델은 보존한다. 작은 양성 표본·점수 분포와 분류부를 독립 Validation으로 재검증해야 한다.
3. **점수만으로 출발하는 방식을 기각한다.** [260개 요청](results/phase09-multi-v1/choices_by_class.csv)에서 깊이 점수만 쓰면 위험 대조 134건 중 미지 2건, 가림 14건을 잘못 허용했다. 마스크·높이·점수 검사를 묶어 0건으로 줄였고 정상 102개 중 2개를 추가 보류했다. 3회 관측과 정면 확인은 정적 시험에서 추가 이득이 없었다. 통합 시험에서 쓴 보수적 구성을 유지하되 4회 관측 p95 245.72ms라 30Hz 재인식 채택은 보류한다.
4. **다중 객체 접근은 정지한 큐브 조건만 조건부 채택한다.** [단독](results/phase09-multi-v1/reaches.csv)에서 17종 중 큐브 29/30과 케이스 9/10이 기준을 통과했다. 복수 9/10과 7/10, [큐브 ID 지정](results/phase09-multi-v1/by_id.csv) 10/10이다. [정지 대조](results/phase09-multi-v1/idle.csv)에서 복수 실패 4건의 주변 물체 이동이 재현돼도 기존 점수는 바꾸지 않는다. 다음 비교는 안정화 이전과 이후의 이동, 높은 물체의 경로 거부, 다른 생활용품의 독립 형상이다. 실물 파지 가능성, 동적 추적과 언어 지정은 추가 검증이 필요하다.
## 2026-12-18 · Phase 9g · phase09-stability-v1

[이전 기준](reports/phase09_multi.md) · [후속 수식·관측·한계](reports/phase09_stability.md) · [검증 범위](GAP_ANALYSIS.md)

- **접지 설정 조건부 채택.** [첫 검증](results/phase09-stability-v1/stability.csv)에서 구름 마찰만 늘려도 펜의 하강이 11.94mm 남았다. [다중 접촉과 구름 저항](results/phase09-stability-v1/support.csv)은 새 Test에서 초기 2mm 기준 0/40→40/40이다. 시간상수까지 변경할 필요는 입증되지 않았다. 펜과 튜브 강체의 시뮬레이션에 한정한다. 다른 접촉과 실물 회전 저항의 정합은 추가 검증이 필요하다.
- **상단 목표와 기울기 조건부 채택.** [기존 거부 37건](results/phase09-stability-v1/clearance.csv)에서 수치 IK는 원 목표의 FK 오차가 작지만 계산 중앙값 9.61ms와 통과 4건이었다. k-NN은 3.83ms, 표 준비 42.48초였다. 병·컵은 [상단 목표](results/phase09-stability-v1/stable_summary.csv)로 분리했다. 컵 19/20, 병 13/20이었다. [병 후속](results/phase09-stability-v1/pitch.csv)에서 기울기만 바꾼 k-NN은 12/20→18/20이었다. 컵 0.16rad, 병 0.44rad에서 열린 집게 상단 정지에 한해 채택한다. 기존 중심 목표나 파지로 확대하지 않는다.
- **펜의 통합 통과는 보류한다.** 16/20이고 [가림 보류 4회](results/phase09-stability-v1/pen_visibility.csv)에서 실제 가시 픽셀 감소는 없었다. 기존 거부를 무효화하지 않는다. 별도 시점 확인과 경로 검증을 거쳐야 한다.
- **색 렌더 생략 조건부 채택.** [출력과 비용](results/phase09-stability-v1/observe_cost.json)에서 102쌍 모두 동일하고 p95 237.48→96.72ms다. 정지 깊이 경로에 한정한다. RGB·융합·시각 서보에는 해당하지 않는다. 기존 경량 격자와 동결 특징부의 실패를 YOLO 전체 미세조정에 일반화하지 않는다.

## 2026-12-18 · Phase 9h · phase09-servo-v1

[설계와 제한](reports/phase09_servo.md) · [대응 시드](results/phase09-servo-v1/servo_pairs.csv) · [주기와 시간](results/phase09-servo-v1/servo_summary.csv)

- **현재 자세 기준 깊이와 정면 보완을 조건부 채택한다.** 이동한 팔을 HOME 빈 영상과 비교했을 때 수락은 0/192였다. 자세를 반영하면 26/192였다. 새 장면 6~24번째 관측에 두 시점을 적용해 171/189를 확인했다. 같은 종류의 두 물체는 25/42로 추가 검증이 필요하다.
- **중간 정지 B를 단독 큐브의 제한된 보정에 조건부 채택한다.** 고정 A와 정지 B는 새 정적 시드에서 모두 19/20이다. 초기 오차·외부 이동 18쌍의 5mm 성공이 3→18이고 12mm 이동의 최종 오차 중앙값도 12.24→2.99mm다. 촬영부터 수정 경로 채택 p95는 255.50ms다. 위치가 관측 뒤 다시 바뀌는 상황은 별도 시험한다. 전체 54/68에서 가림 9건의 정지는 실패로 보존했다.
- **주기 보정 C와 비동기 보정 D는 추가 검증 필요, D의 실시간 적용은 기각한다.** 5Hz와 10Hz의 검증 정밀도가 같아 시간 슬롯 누락이 22개로 29개보다 적은 5Hz로 고정했다. 독립 Test에서 C/D 모두 정적 18/20, 외부 이동 4/6이었다. 마지막 정면 형상 거절 뒤 재확인 시간이 부족했다. D는 인식 p95 51.74ms, 수정 경로 채택 280.98ms, 267개 시간 슬롯을 놓쳤다. 안전 검사와 관측의 시간 분리, 재확인 여유를 새 장면에서 검증한다. 실물이나 파지로 확장하지 않는다.

## 2026-12-18 · Phase 9h 후속 · phase09-pregrasp-v1

[저장 버전·증거·파일 색인](reports/phase09_pregrasp_files.md) · [물체별 진입 판단](CAPABILITY_MATRIX.md). 이전 9h A~D와 9g 정적 기록은 보존한다. 아래 판정은 열린 상단 정지까지의 합성 환경에 적용한다.

|영역과 상태|비교 근거와 비용|재검토 조건|
|---|---|---|
|A · 시점 변경 조건부 채택|[기존 2픽셀 경계](results/phase09-pregrasp-v1/glasses.csv)가 안경 4회 거부, 실제 완전 노출 2회도 포함. [Y +290mm](results/phase09-pregrasp-v1/recheck.csv)에서 1/5→5/5, 두 번째 시점 검사 약 120~136ms.|실제 카메라 설치와 새 형상, 교체 후 동일성 검증. 안전 여유 유지|
|B · Depth 기준선 유지, 조정 YOLO 단독 허가 기각|[새 배치 F1](reports/phase09_generalize.md) 전이형 .110→.249, 미지 오인 3→21/24. Depth도 미지 7/24. [영역 분류](reports/phase09_transformer.md)에서 ViT 결합으로 미지 6→1/48, 새 형상 151→141/164, 분류 p95 Depth 6.48·ViT 0.72ms.|더 높은 Depth 문턱과 보류율을 맞춘 대조 및 독립 실물 라벨 확보. 결합은 추가 검증 필요|
|C · 상단 기하 후보 조건부 채택|[회전 결과](reports/phase09_prepose.md) 큐브 외접 사각형 각도 평균 0.05°, PCA 21.05°, 계산 포함 평균 80ms. 펜은 두 방식 약 0.08°. 동결된 손목 방식과 목적이 다르다.|실제 접촉 단면과 손목 해 전환, 실물 패드 보정. 렌즈·손잡이 불확실 대상은 보류|
|D · 5차와 제한 우회 조건부 채택|[경로](reports/phase09_routes.md) 시험당 34/40 동률, jerk 피크 중앙값 86.59→46.32rad/s³, 속도 증대. 정적 우회 3/5, 예정된 도중 등장 1/5.|불시 장애물과 속도 연속성, 탐색 완전성 검증 필요|
|E · 정면 표면 단독 재식별 기각|[교체 시험](reports/phase09_watch.md) 동일 형상 다른 색 30시점에서 깊이만으로 교체를 놓쳤다. 색 결합 후 다른 대상으로의 연결 0건. 정지 벤치 10Hz 촬영 누락 2건.|같은 외관 교체 및 이동 중 독립 시한 검증. 30Hz 실시간 보장 없음|
|E · Temporal Transformer 추가 검증 필요|[신규 16시드](results/phase09-pregrasp-v1/temporal.csv), 300ms에서 등속 3.528mm, Transformer 3.438mm, 결합 3.209mm. 방향 6.777°·4.428°·5.179°. 단독 p95 0.329ms.|단독이 방향, 결합이 XY에서 유리했다. 실제 가림과 폐루프 복구를 검증하기 전 예측으로 접근하지 않는다.|
|F · 비활성 물체 격리 채택, 큐브 정적 접근 조건부 채택|[대조](reports/phase09_integration.md) 재현군 0→17/21. 새 고정 6/21, 피드백 13/21, 후자 p95 최종 잔차 21.57mm, 판정·경로 p95 184ms. 오접근과 접촉 0건.|새 정적 큐브 단독 3/3·통 동반 3/3만 9i 연구 후보. 5mm 초과·시간 제한·방향 반복 전환 해소 필요. 지금은 중단|

Transformer를 시각·시계열 모듈로 제안할 수 있지만 어느 방법도 좌표 변환, FK/IK 유효성 확인, 충돌 검사 및 안전 정지를 대체하지 않는다. 검증된 모듈 제거는 정확도·비용·설명 가능성·안전·복구의 통제 비교를 새 결정으로 남길 때만 검토한다.

## 2026-12-18 · Phase 9i · phase09-contact-v1

[가설과 조건](reports/phase09_contact.md) · [검증 v5](results/phase09-contact-v1/v5_contact.csv) · [독립 Test v6](results/phase09-contact-v1/summary.csv) · [개별 배치](results/phase09-contact-v1/contact.csv)

|후보와 상태|실험적 근거|범위 및 재검토 조건|
|---|---|---|
|고정 팔 폐쇄 기각|정답 좌표 Oracle 15번, 최초 영상 15번, 정면 재확인과 완만한 폐쇄 각 14번에서 양쪽 접촉 후에도 모두 2mm 초과 이동|9c의 다른 좌표 보정·인양 기록을 보존한다. 이번 하강 목표에서 폐쇄 전후 팔을 고정하는 방식을 제외한다.|
|팔 중점 보상 조건부 채택|동일한 단계 폐쇄를 쓴 gentle→centered의 14쌍 모두 이동 감소, 중앙값 6.067→0.882mm. 힘은 4.443→4.564N. 같은 모의 6.27초|정적 28mm 큐브에서만 확인했다. 다른 축·물체 폭과 실제 비대칭을 측정한 뒤 다시 비교한다.|
|폭 적응 폐쇄 조건부 채택|v5에서 선택한 adaptive는 v6 14/16 통과. opening과 비교한 최대 힘 중앙값 4.565→2.980N, 14쌍 모두 감소. CPU 경과 중앙값 2.26초. 적응형 최대 이동은 1.926mm|같은 크기의 큐브이므로 크기별 적응성은 미검증이다. 최소 파지력과 인양 유지 여부를 알기 전에는 힘이 낮은 방식을 안정적이라고 단정하지 않는다.|
|정면 재확인 조건부 유지|공통 14건 fixed→visual에서 하강 오차 중앙값 1.718→1.694mm, 축 오차 0.017→0.497°. 별도 1건에서 재확인 후 보류|식별과 안전 확인에 사용한다. 정확도 향상을 일반화하지 않는다. 연속 시각 피드백과 실시간성은 추가 검증 필요다.|
|양쪽 접촉 후보 판정 조건부 채택|폐쇄 100건·빈 대조 100건 구분. 같은 16배치를 반복해 독립성 제한|제어기에 상대 ID를 제공하지 않는다. 다른 물체에 양쪽이 각각 닿는 경우와 실물 힘 센서에서의 오판은 추가 검증 필요다. 9j는 미실행이다.|

## 2026-12-18 · Phase 9j · phase09-lift-v1

[9i 접촉 후보](reports/phase09_contact.md)를 그대로 두고 수직 인양과 지지면 분리 후의 상대 자세를 추가했다. [실험 조건과 영상](reports/phase09_lift_files.md) · [정량 근거](reports/phase09_lift.md)

|결정|같은 배치의 실측 근거|한계와 재검토 조건|
|---|---|---|
|관측 폭 B 및 마지막 폐쇄 목표 유지 조건부 채택, 명목 폭 A 보존|[신규 30쌍](results/phase09-lift-v1/paired.csv)에서 각각 상승 26·유지 24. B는 최대 힘 중앙값 4.768→3.307N, 전 단계 22→23. 허가 시 계산 시간 중앙값 4.361→4.345초|유지 동률, B의 상대 이동 p95는 0.186→0.307mm. 1건 차이로 우월성을 확정할 수 없다. 정적 단독 명목 큐브 한정|
|2초 5차 경로 유지, 속도 변경 추가 검증 필요|[4개 배치](results/phase09-lift-v1/stress_trials.csv)에서 2초 유지 4/4, 1.5·3초 각 2/4. 모두 상승했으나 초기 재접촉 발생|과도 접촉과 속도의 관계를 다른 상승 시작 조건에서 분리해야 한다. 5차 자체의 개선량은 비교하지 않았다.|
|법선력·개구만으로 조기 미끄러짐을 판별하는 방식 기각|μ 0.025에서 [2mm 초과 최초 관측 0.367초](figures/phase09/lift/friction.png), 일측 경보 0.473초. 네 번 모두 실패|기존 중단 경보는 유지한다. 독립 상대 변위·촉각·영상 검증 전 임의 힘 증폭이나 운반은 보류한다.|
|9k 진입은 명목 큐브의 경로 연구에 한해 조건부 가능|[9j 승인 후 상승 26/26, 유지 24/26](results/phase09-lift-v1/rates.csv), 오접근·충돌 0/30|이 결과에 수평 이동·운반·실기 실행 권한은 포함되지 않는다. 이번 작업은 9j에서 종료한다.|

## 2026-12-18 · 9k · phase09-path-v1

[실험 보고서](reports/phase09_path.md) · [버전·파일](reports/phase09_path_files.md)

- **조건부 채택**. E는 동일 30 Hz 목표를 20개 물리 구간에 보간한다. [신규 단독 30건](results/phase09-path-v1/static_test.csv)에서 재접촉 2→0, 전체 18→20이다. 두 배치 차이이며 하중을 높이지 않았다. 실제 모터 보간은 별도 검증한다.
- **조건부 채택**. 빈 통 무장애 시 B 경유는 [복제 사전 검증](results/phase09-path-v1/paths.csv) 25/25, 전체 24/30이다. 계획 중앙값 210 ms, 경계 잔여 중앙값 10.01 mm다. A는 153 ms로 빠르지만 23건을 거부했다. C는 262 ms로 비용은 늘고 추가 통과가 없어 기본 방식으로 기각한다. D는 196 ms, 잔여 중앙값 1.57 mm이며 B 거부 18건 중 5건을 복구해 추가 검증 대상으로 둔다. 실제 위험 허가 0/101은 명목 사전 검증 표본의 결과다.
- **추가 검증 필요**. 광선 검사로 [가림 오허가](results/phase09-path-v1/boundary.csv)가 49/136에서 2/136으로 감소했다. 1픽셀도 실패로 유지한다. 마찰 저하 시 약 107 ms 경보 지연, 통의 미관측 영역, 사각 통 장애물, 목표 위치 도달 중 재관측과 실제 하중 검증 전에는 일반 운반에 채택하지 않는다. 9l은 비가림·무장애의 제한된 연구만 조건부로 가능하다.

## 2026-12-18 · 9l / phase09-place-v1 · 정적 큐브

- **조건부 채택**. 무장애 빈 통에서 B 높이 경유, 깊이와 모의 바닥 하중 확인, 완만한 고정 팔 개방을 시뮬레이션 기준선으로 둔다. [동일 네 배치](results/phase09-place-v1/validate.csv)에서 4/4, 고정 하강 0/4, 빠른 개방 3/4, 팔 보정 2/4, RRT-Connect 경로 3/4였다. 느린 개방은 0.7초 길고 밀림 중앙값도 0.249→0.261mm로 늘었다. 완주 수를 우선했다. C의 작은 밀림은 통과한 두 배치에 한정한다.
- **자동 반복·9m 진입 보류**. [독립 시험](results/phase09-place-v1/test.csv)에서 19/30, 9i 포함 17/30이다. 경로 승인 24건 모두 운반했지만 후퇴 중 [왼쪽 패드 재접촉](results/phase09-place-v1/stop_contacts.csv) 5건이 남았다. 통과 팔의 충돌만 세면 놓친다. 도착 후 관측 p95 130ms이고 5시점이 필요했다. 피치와 패드 간극을 따로 바꾼 검증과 새 독립 배치의 비의도적 접촉 0건을 재검토 조건으로 둔다.
- **영상 단독 지지 판단 기각**. [보완 결과](results/phase09-place-v1/surface.csv)에서 3mm 이상 공중 간격은 모두 거부했으나 0.5·1.5mm는 32/32 오인했다. 상부 깊이는 추가 검증 후보로만 둔다. 실물에서는 하중계와 관측 시점의 대체·보정이 필요하다. [근거](reports/phase09_place.md)

## 2026-12-18 · 9l 후속 · 분리 후 상승과 판정 보류

[phase09-place-stability-v1](reports/phase09_place_stability.md) · [짝 대조](results/phase09-place-stability-v1/paired.csv) · [센서](results/phase09-place-stability-v1/heldout_confusion.csv)

- **조건부 채택**. 개방 B와 기존 안전 기준을 유지하고, 3mm 수평 분리 D 뒤 상승한다. 정적 큐브와 빈 원형·사각 통에서 공통 개방 17건의 재접촉 4→0, 공통 성공의 물리 시간 +0.7초다. 자세 고정 B는 IK 실패로 기각한다. 2단 C와 관측 기반 E도 독립 분기를 통과했지만 C는 명시적 수평 여유가 없고 E는 항상 4mm였다. 간격 검사는 무경보 오거부 19/43과 후퇴 계산 p95 4.794초 때문에 일반 경로 및 실시간 적용에 추가 검증이 필요하다.
- **조건부 채택**. 불확실한 단독 후보의 두 시점 확인과 고정 목표 IK 다중 초기값으로 각각 6·7건을 복구했다. 전체 13/30→30/30, 엄격 12/30→27/30이다. 선행 폐쇄 밀림은 미해결이다.
- **성공 확인용으로만 조건부 채택**. 시간 안정성과 상면 높이 일치로 독립 거짓 성공 0/80, 정상 확인 16/48이다. 정상 보류를 실패 확정으로 쓰지 않는다. 전단 신호의 저마찰 선별과 미끄러짐 감지는 분리한다. 교정·잡음·가림·다른 규격과 동적 실패 대조 전 자동 반복 운용을 보류한다. 기존 9l의 진입 보류를 제한된 9m 안전 정지 연구에 한해 조건부 가능으로 수정한다. 이번에 9m은 실행하지 않았다.

## 2026-12-18 · phase09-fsm-v1 · 단일 큐브와 HOME

[9l 후속 기준](reports/phase09_place_stability.md) · [연구 보고서](reports/phase09_fsm.md) · [결과 색인](reports/phase09_fsm_files.md)

- **조건부 채택**. 27상태 FSM과 별도 명령 감시를 사용한다. 동일 시드 [회귀](results/phase09-fsm-v1/comparison.csv)에서 자세·속도와 명령이 30/30 일치했다. 순차 대비 벽시계 중앙값은 2.878초 증가했다. 복구 사유와 실행 명령을 추적할 수 있어 단일 작업에는 이 비용을 허용한다. 하위 작업 재사용이 늘어나면 계층 FSM과 Behavior Tree를 다시 비교한다.
- **조건부 채택**. 상태별 한 번의 관측·계획 재요청을 허용한다. [새 배치](results/phase09-fsm-v1/rates.csv)에서 첫 시도 24/30, 복구 포함 29/30, 엄격 28/30이다. [단일 오류](results/phase09-fsm-v1/fault.csv) 40건에서 복구 가능군 13/14, 차단군 정지 26/26이었다. 정지를 완료로 합산하지 않는다. 근거 없는 재개방·재파지와 충돌 직후 HOME은 기각한다.
- **조건부 채택**. 안착·분리 후 5차 경유 복귀는 [실제 29/29](results/phase09-fsm-v1/test_home.csv) 정지했다. [RRT-Connect](results/phase09-fsm-v1/test_plans.csv)는 계획 길이 중앙값 3.067초로 경유 3.333초보다 짧았으나 두 방식 모두 승인돼 RRT 복귀 실동작은 추가 검증이 필요하다. 예측 최소 여유는 두 방식 모두 3.077mm다.
- **추가 검증 필요**. [후퇴 검사](results/phase09-fsm-v1/cost.csv) 중앙값 4.180초. 개발 5건의 패드 단일 경계에서 계층 검사로 7.04→2.10ms였지만 전체 판정 동등성이 입증될 때까지 기존 검사를 유지한다. 조기 미끄러짐과 실기 제동도 미해결이다.
- **현 구성의 자동 반복 기각**. [복수 후보](results/phase09-fsm-v1/tracks.csv)에서 두 트랙과 접근 계획이 한 조건에서만 5/6이었다. 기존 물체와 간섭이 없는 3D 배치와 안정 하중의 출처를 인증한 뒤 재검토한다. 9n의 비교 범위는 정적 큐브 한 개, 빈 통 한 개와 검증된 모의 센서로 한정한다.

## 2026-12-18 · 9n 실물 학습 정책의 합성 환경 전이와 후퇴 비교

- **조건부 채택**. [phase09-compare-v1](reports/phase09_compare.md)의 정적 큐브 및 빈 통 30배치에서 9m은 첫 성공 25건, 제한 재관측으로 5건을 더해 엄격·복귀 30/30이다. 이전 29/30과는 배치가 달라 개선율을 계산하지 않는다. 추가 깊이·하중·접촉 센서를 쓸 수 있는 이 범위에서만 전문가로 유지한다.
- **현 체크포인트의 직접 대체 기각**. [동결 평가](results/phase09-compare-v1/frozen_test.csv)에서 BC·ACT·Diffusion 각 기본과 감시 0/30이다. [중단 원인](results/phase09-compare-v1/stops.csv) 중 접촉 경보는 90건에서 30건으로 66.7% 줄었다. Diffusion 자기 접촉은 각 30건으로 같아 기존 경로 검사를 유지한다. 기본의 전체 처리 중앙값 62.90~68.82ms는 제어 간격을 넘는다. 3개 모델의 구조적 한계와 현재 가중치의 전이 실패를 구별한다.
- **후퇴 대체 추가 검증 필요**. [324시점 오프라인](results/phase09-compare-v1/shadow_metrics.csv)에서 6축 RMSE는 현재각 0.171°, ACT 1.409°, Diffusion 1.464°, BC 1.850°다. 기존 경로 계산·안전 검사 중앙값 4.196초와 촬영·추론만 한 값은 직접 비교할 수 없다. 같은 시작 자세에서 안전 검사·재접촉·완료·총비용까지 검증해야 재검토한다.
- **별도 합성 학습 조건부 채택**. 과거 네 시연은 형식 확인 전용으로 둔다. [엄격 성공 ID와 공통 검증 지문](results/phase09-compare-v1/splits.json)을 고정하고 50·100개에서 시작한다. 규모 효과를 가정하지 않는다. Validation과 비공개 실행 비용을 확인한 뒤 더 큰 집합의 수집 여부를 결정한다. 사용자 GPU 실행과 새 폐루프 시험이 남았다.

## 2026-12-18 · 9n 합성 시연 50·100개와 9o 진입 순서

[phase09-scale-v1 상세 보고](reports/phase09_scale.md) · [실행 해시](results/phase09-scale-v1/runs.json) · [조건별 집계](results/phase09-scale-v1/summary.csv)

- **조건부 채택**은 단일 정적 큐브, 비어 있는 원형·사각 통, 제한된 위치와 모의 추가 센서를 쓰는 고전 FSM이다. 신규 배치에서 29/30이 안착·복귀했다. 사각 통 한 건은 인식 보류다. 9n 첫 비교의 30/30과 시드가 다르다.
- **단독 교체 기각.** 같은 13개 Validation에서 BC·ACT·Diffusion의 오차가 50개 대비 100개에서 12.4·37.4·31.9% 줄었다. 그러나 유지·보간, 추가 감시 유무 모두 각 30건 중 양쪽 접촉 0건이다. 360회에서 감시를 추가하면 접촉·과부하 종료는 238→48건으로 줄지만 성공률은 그대로다. 나머지 단계의 실패 원인을 개별 평가한 결과로 볼 수 없다.
- **추가 검증 필요.** 후퇴 전문가 입력에서 BC 두 규모와 ACT 100은 [명령 변화율](results/phase09-scale-v1/scale_shadow.csv)을 3/3 통과했다. 108회 영상과 추론이 중앙값 3.18~3.41초이고 별도 안전 검사가 필요하다. 동일한 후퇴 시작 상태에서 재관측, 경로 검사와 실제 후퇴를 모두 검증하기 전 시간 절감과 대체를 인정하지 않는다. 500개 이상 학습은 이탈 시점·복구 시연·동일 갱신 수 대조와 자원 비용 점검 후 재검토한다.
- **연구 순서 채택.** [Phase 9o](reports/phase09_randomized.md)를 9n 뒤와 강화학습 전에 둔다. 9c 원형 통 다섯 배치의 기준점 대비 이동량은 큐브 29.7~373.4mm, 통 42.3~415.0mm다. 단일 큐브 성적을 이 범위나 여러 물체에 적용하지 않는다. 수동 검토, 위치 변화, 선택·형상, 점유·반복 순서로 검증한다. 안전 근거를 확보하기 전에는 다중 물체 연속 구동과 최종 배치 평가를 보류한다.

## 2026-12-18 · Phase 9p · 학습 정책의 제어권을 구간과 축으로 제한

- **채택**. 기존 고전 FSM과 독립 감시를 기본으로 유지한다. [동결 상태 진단](reports/phase09_act_probe.md)과 [인계 기록](results/phase09-act-probe-v1/handoff.csv)에서 하강부터 또는 폐쇄 직전부터 6축을 넘긴 36건의 완료가 0건이다. [운반 단독](results/phase09-goal-v1/transfer.csv)도 각 0/6이다. 해당 직접 인계는 **기각**한다. 9n의 낮은 단일 명령 오차만으로 제어를 대체하지 않는다.
- **조건부 채택**. [폐쇄축 비교](results/phase09-goal-v1/jaw_test.csv)에서 ACT 100은 12/12 완료, FSM 12/12, BC 100은 7/12다. ACT는 추가 센서와 기존 5축 명령·검사를 유지하는 제한된 비교 후보로 둔다. 완료 시간 중앙값 33.42초는 FSM 29.96초보다 길었다. 고전 제어를 삭제할 이점이 없다.
- **추가 검증 필요**. [목표 BC](reports/phase09_goal.md)의 하강·폐쇄 구간 명령 오차는 이력만 사용한 개발 실험보다 70.3% 감소했다. 새 12배치에서 접촉·인양 준비는 11건에서 12건으로 바뀌었으나 폐쇄 품질 10건은 같았다. 고전 제어를 연결한 전체 완료는 7/12로 같은 조건 FSM 12/12에 미달했다. 저렴한 추론 비용만으로 채택하지 않는다.
- [잔차](results/phase09-goal-v1/residual.csv)는 개발 6쌍의 접촉력 중앙값을 34.8% 낮췄다. 같은 폭과 재질 범위에서 폐쇄까지만 확인했다. 후속에는 지지·분리와 복구, 인계 경계의 물체 자세와 추가 센서 의존도를 먼저 검증한다. 증거가 확보되기 전 GPU 확대, Phase 10과 실기 제어는 보류한다.

사후 [통 모양 교차](results/phase09-goal-v1/shape.csv)에서 12쌍의 완료 여부가 모두 유지됐다. 최초 사각 통 실패 5건은 원형에서도 같은 사유로 정지했다. 통 형태별 임계값 변경은 기각한다. 지지 미확인 4건과 후퇴 몸체 간격 부족 1건을 별도로 조사한다.

## 2026-12-18 · 9p 후속 · 폐쇄 시작 시점의 이력

- **추가 검증 필요**. [phase09-goal-contact-v1](reports/phase09_goal_contact.md)의 동일 12배치에서 두 구간 연속 Goal BC는 완료 7건, 엄격 6건이다. 한 구간만 맡기면 각각 완료 12건이다. 폐쇄 직전 48개 변위만 기존 Train 평균으로 바꾸면 완료·엄격 모두 12건이다. 최대 밀림은 줄었지만 중앙값이 0.601→0.970mm로 증가했다. 이력 고정은 추가 학습 비용이 없으며 지연 차이는 미측정이다. 하중 기준과 상대 자세 감시를 유지한다. 새 배치와 이탈 상황에서 재검증 전에는 FSM을 기본으로 둔다.
- **범위 확대 보류**. [ACT 100 폐쇄축](results/phase09-goal-contact-v1/size_trials.csv)의 30mm 접촉은 진입 후 3/5, 고전 제어는 5/5다. 20·35mm는 진입하지 못했다. 초기 개구 의존 및 인양 결과를 분리 검증할 때까지 기존 28mm 비교 범위를 유지한다.

## 2026-12-18 · 9p 제어 분담 재생

**채택**. [9p 전용 뷰어](reports/phase09_goal_viewer.md)에서 7개 방식과 14개 종료 자세를 검증했다. 기본값은 시드 2963000의 FSM + ACT 집게 제어다. 재생과 실시간 추론의 혼동을 막기 위해 9n 단독 정책 재생기를 보존하고 바로가기를 분리한다. 압축 좌표와 감시값은 약 0.75MiB이며 세부 적분 명령은 Kaggle에 둔다. 실시간 성능과 정책 채택 판단은 기존 연구를 따른다.

## 2026-12-19 · phase09-range-v1 · 위치 일반화와 하위 정책

| 판단 | 근거 | 적용과 재검토 |
|---|---|---|
| 고전 FSM 기존 단일 큐브 범위 조건부 채택 | [9o](reports/phase09_range.md) A 29/30, B 10/30, C·D 각각 1/30. B~D 78건 실패 중 58건이 초기 장면 | 위치 일반화 주장은 기각한다. 별도 배치로 안전한 추가 관측, 탐색 예산과 통 내부 여유를 분리 검증 |
| 기존 다섯 장면 추가 검증 필요 | [53](reports/phase09_range_legacy.md)은 물리 안착 후 30초 제한. 3a 전체 완료 0/5, 3b 명령 0 | 물리 안착과 복귀 완료를 분리한다. 미확인 장애물이 남으면 계속 출발 보류 |
| ACT 100 폐쇄축만 기존 범위 조건부 채택 | [9p A](reports/phase09_range_hybrid.md) 28/30, FSM 29/30. 완료 시 전체 계산 중앙값 28.364초와 26.136초. B 양쪽 접촉 3/4 | ACT 우위나 운반 위임 근거가 없다. 새 방향에서 접촉·인양을 다시 비교 |
| Goal BC 폐쇄 이력 교체 기존 범위 조건부 채택 | [대조](results/phase09-range-v1/discordance.csv) A 24→29/30, 5개 개선·0개 악화, 양측 p=0.0625. 완료 시 계산 중앙값 26.622→25.690초 | 완료 표본이 달라 지연 단축 근거로 쓰지 않는다. B 폐쇄 진입 0개. 범위 이탈 입력과 실제 복구에 필요한 이력을 분리해 재검증 |
| Phase 10 진입 보류 | [기능별 한계](GAP_ANALYSIS.md)와 [다중 작업 조건](reports/phase09_randomized.md). 9p B 네 정책 모두 0/30 | 안전한 시점 선택과 경로 검증을 우선한다. 새 개발군에서 보완한 뒤 확인할 때까지 예약 배치와 기존 결과를 보존 |

## 2026-12-19 · 9q-a~c · 시야를 바꾸는 재관측 후보

- [phase09-active-v1](reports/phase09_active.md)에서 252개 장면, 6개 조건, 명령 0개를 비교했다. 기존 90개에서 사후로 찾은 |Y| 125mm 규칙은 신규 89/90, 경계 36/48 일치로 제어 규칙 채택을 기각한다. 로봇을 양쪽 렌더링에서 숨기면 신규 HOME 실패 42개 모두 회복됐다. 가림의 시각적 효과에 한해 원인 근거로 채택한다.
- [쌍별 집계](results/phase09-active-v1/paired.csv)에서 카메라 Y −170/+170mm는 신규 48/34건으로 HOME 48건 대비 순증이 없다. 베이스 −1.4rad는 40건을 새로 얻고 14건을 잃었다. 처음부터 일괄 회전하는 대신 HOME 실패 후 보조 자세를 찾는 방안을 조건부 채택한다. 같은 자세의 재촬영은 실패 42건에서 개선 0건이다. 최대 두 번 더 관측하는 비용과 안전한 이동 가능성은 미측정이다. 안전 경로와 미관측 영역 처리, 음성 대조를 독립 검증하기 전에는 FSM에 연결하지 않는다.

## 2026-12-19 · 9r-a · 학습 출처와 제어 위임 범위

- [phase09-source-audit-v1](reports/phase09_source_audit.md)에서 실물 ACT와 합성 ACT의 지문을 대조했다. 9p의 두 실행은 합성 ACT와 일치한다. [과거 3개 장면의 후퇴](results/phase09-source-audit-v1/withdrawal_summary.csv)에서 실물 전용 BC·ACT·Diffusion의 6축 RMSE는 1.8502°·1.4092°·1.4643°, 합성 100개는 0.0115°·0.0279°·0.0224°였다. 324개 시점으로 실제 성공률을 추정하지 않는다.
- 추가 검증 필요. 실물 사전학습의 가치를 동결 모델의 직접 적용만으로 기각하지 않는다. 합성 Train 수를 맞춰 새 초기화·미세조정·혼합 학습을 대조하고, 같은 구간을 맡긴 조건을 별도 집계한다. 시연 절감량과 사전학습 비용, 실제 완료·엄격 완료를 함께 검증할 때까지 현행 제어기를 유지한다.
- [신규 CPU 동결 검증](results/phase09-source-audit-v1/scores.csv)에서 11,053시점의 자세 유지 0.5485°보다 합성 학습본 세 개의 다음 명령 오차는 작았고 실물 세 개의 오차는 컸다. 572개 폐쇄 시점의 실물·합성 ACT는 모두 닫는 방향을 냈지만 RMSE는 1.9400°와 0.0557°였다. 각 모델 배치 예측 시간 합계 48.70~57.56초, 현행 제어기 교체 근거는 부족하다. 출처·단위 검사는 채택하고 실물 전이 후의 효과 판정은 보류한다.

## 2026-12-19 · 9q-c~e, 9r-b

- **실제 회전 조건부 채택**. [phase09-sight-v1](reports/phase09_sight_active.md)의 넓은 90개 중 B의 초기 미확인 32개에서 −1.4 rad 회전이 승인된 4개를 모두 다시 찾았다. 편도 1.57초, 나머지 28개 미승인이다. +방향 실행 기회와 비용 선택기의 독립 검증이 부족하다.
- **다중 시점 상시 사용 기각**. [C의 통 확인](reports/phase09_sight_multi.md)은 58→67/90이지만 최초 관측 비용 중앙값이 75.93→237.68 ms로 늘고 완료는 13→9/90이었다. D는 실제 회전 수를 줄이지 못했다. 확인된 상단 관측의 유지, 하위 작업별 시점 선택을 재검토한다.
- **분리축 검사 조건부 채택, 전체 E 교체 기각**. [D와 E의 전환](results/phase09-sight-v1/pairs.csv)에서 접근 22→35/90, 완료 9→12/90이다. [개발 시점의 확장 RRT](reports/phase09_sight_motion.md)는 64와 192 모두 5/8 승인, 중앙 비용 166→195 ms다. 넓은 A 13/90과 좁은 A 28/30을 유지한다. E는 좁은 13/30에 그쳐 회귀 원인 해결과 별도 신규 검증이 필요하다.
- **직접 집게 위임 기각, 사전학습 효용 추가 검증 필요**. [phase09-domain-probe-v1](reports/phase09_domain_probe.md)에서 합성 Validation의 실물 ACT와 합성 ACT 폐쇄 F1은 0.1006과 0.8862였다. CPU 일괄 추론 비용은 정상 합성 입력당 3.65~4.46 ms였다. 동일 예산·보정·부재 및 개방 포함 검증에서 미세조정과 초기 학습을 대조하기 전에는 시연 절감 효과를 판정하지 않는다.

- **장애물 표현 재검증 채택**. [v5](results/phase09-sight-v1/dev5_plans.csv)에서 새 개발 배치 12개를 인양한 뒤 장애물 추정용 카메라만 바꾸면 상단 12/12에서 Y −170 mm 0/12로 경유 계획 승인이 달라졌다. 초기 예상 여유 중앙값은 +31.67→−46.19 mm였다. 파지 큐브와 외부 장애물의 중복은 가설로 남기며 임의 영역 삭제는 기각한다.

## 2026-12-19 · 9q-e 후속·9q-f·9q-g · phase09-payload-v1

- [세 시점의 중복 분리](reports/phase09_payload_filter.md)를 정적 단일 큐브 진단에 **조건부 채택**한다. 선택 시점만 분리한 방식은 위험 통과 38/108로 기각했다. 세 시점 잔여 검사는 위험 통과 0/108, 보이는 외부 점 삭제 0/7,877이었다. 실제 주변 장애물 사이로 이동하는 검증은 남아 있다.
- [동일 배치 120개](reports/phase09_payload.md)에서 D는 통합 전 B보다 15건을 얻고 1건을 잃었다. 추가 검사 중앙값 81.2 ms다. 기존 A는 41/120, D는 40/120이고 A와 비교해 잃은 성공도 3개라 기본 A를 유지한다. D는 **추가 검증 필요**다. 두 위치 동시 이동 0/30과 기존 3141017의 회귀부터 분리한다.
- [하강 사전 검사](reports/phase09_payload_motion.md)는 1.91초를 더 썼고 D의 성공 2건을 잃어 의무화는 **기각**한다. 위험 검사를 유지하며 추종 예측 오차와 다른 안착 위치를 검토한다.
- [잔차 BC](reports/phase09_payload_goal.md)는 독립 예측 0.00990°, 위임 후 유지 59/59로 **조건부 채택**하되 연구 비교군으로 제한한다. 전체 성공 E 38, F 32, G 37건이다. ACT가 접촉 승인 6건을 잃었고 G도 완료 개선 근거가 없다. 실물 전이와 강화학습 진입은 보류한다.

## 2026-12-19 · 병행 연구와 제어 권한

기준은 [3df8713](https://github.com/zbnerd/SO-101-learning/commit/3df8713)이다. 해당 실행의 중단 기록과 예약 시드를 보존했다. 사용자 승인으로 세 트랙을 병행하되 실패한 행동의 다음 단계는 독립적인 검증이 있을 때만 연결한다.

|실험과 근거|판단|근거와 재검토 조건|
|---|---|---|
|[9o fleet v1~4](reports/phase09_fleet.md) 물체별 상면·폐쇄축과 개방 후 간격|조건부 채택|상단 영상에서 큐브 방향 중앙 오차는 PCA 19.77°, 최소 면적 사각형 0.97°. 단독 HOME 3종 합계 51/90. 원통의 후퇴 여유를 키우려면 중심 오차, 반경 추정 및 목표 자세를 별도로 검증한다. 접촉 문턱과 충돌 여유는 유지한다.|
|[9o 두 물체](reports/phase09_fleet_sequence.md), 10e|추가 검증 필요|첫 과제 14/20, 조기 접촉 1회. 기존 하중의 절대 영점을 다시 설정하는 선택은 기각한다. 추가 하중 출처 및 퇴로가 확인되기 전에 순서 최적화로 넘어가지 않는다.|
|[9r adapt-pilot v1~2](reports/phase09_adapt.md) 실물 가중치 전이|조건부 채택|합성 시연 5개·48회 갱신으로 Diffusion의 무작위 초기화 0/6, 전체 미세조정 4/6, 실물 초기화와 혼합 5/6. 비교군이 모두 같은 여섯 장면이다. 학습량 확대는 [별도 사용자 실행](reports/phase09_adapt_efficiency.md)으로 분리한다.|
|[10a·b observation v1~2](reports/phase10_ppo.md) 재관측 선택|조건부 채택|4프로세스 3.23결정/s는 관측 과제 측정이다. 40개에서 PPO·가시성 규칙·밴딧 모두 25개 확인, 상단 고정 21개. 촬영과 이동의 비용이 다른 조건에서 재비교할 때까지 간단한 규칙을 유지한다.|
|[10b 보상](reports/phase10_reward.md)과 [커리큘럼](reports/phase10_curriculum.md)|추가 검증 필요|같은 1,152회 선택 조회에서 희소·최초 도달·잠재값 차분·난이도 순서의 검증 평균은 모두 59.72%. 의사결정이 1회라 장기 신용 할당 문제에는 결론을 낼 수 없다.|
|[10d·f residual v1](reports/phase10_residual_fault.md)과 [v2](reports/phase10_residual_verify.md)|v1 보류, v2 추가 비교만 조건부 채택|v1에서 저마찰 부하에 도달하지 못한 사례를 기록했다. 별도 표본에서 같은 가중치와 144개 학습 궤적을 확인했다. 1,073.37초 동안 v2 학습 재현과 독립 외란 대조를 수행했다. 양쪽 모두 정지 30/30, 복구 완료 11/15. 저마찰은 둘 다 0/4 유지. 정책의 추가 복구 이득과 안전한 재파지는 미확인이다.|
|[10d SAC v3](reports/phase10_residual_sac.md) · PPO와 같은 시작 및 보상|추가 검증 필요|SAC 72회 학습에서 120개 의사결정. 검증 6개에서 두 방법 모두 4개 완료. 진입한 4개 평균 최대 힘 2.104 N과 2.069 N. 잔차 SAC의 추가 완료 근거가 없어 확대하지 않았다.|
|[09-adapt-pilot v3·v4](reports/phase09_adapt_matched.md) · 실물 초기화의 합성 시연 규모|조건부 채택|5개 조건은 기존 궤적 지문 불일치를 보존하고 재현 후보로 구분했다. 같은 24개에서 5개 14건, 5개 혼합 18건, 17개 20건, 고전 방식 20건 완료. 5개로 대체하는 결정은 보류한다. 같은 계산량의 미학습 초기화와 추가 독립 비교가 필요하다.|
|[10c · 10-reference v2](reports/phase10_generalization.md) 규칙과 학습의 추가 관측|조건부 채택|공통 실패 73건에서 2건을 복구한 동작이 가시성 규칙으로도 동일했다. 기존 판단을 유지한 채 보조 시점의 일치 검사를 추가하는 방식을 우선한다. 동적 관측에서 학습에 고유한 이득을 다시 측정한다.|
|[09-adapt-pilot v5](reports/phase09_adapt_matched.md) · 초기화 반복|조건부 채택|무작위 초기화의 두 조건은 훈련 시드 3개 모두 개발 0/6이었다. 실물 가중치를 사용한 3개 조건은 4~5/6이었다. 개발 장면 6개를 공유한다. 시연 절감 여부는 [같은 학습량의 GPU 시험](reports/phase09_adapt_efficiency.md)과 독립 물리 평가에서 확인한다.|
|[10-observation v4](results/phase10-control-v1/midpoint.csv) · 잔차 PPO와 초기 출력 중심|추가 검증 필요|동일 검증 6개에서 고정 보정과 PPO 모두 4건 완료. 유지 4건의 최대 힘 평균은 2.045 N과 2.069 N이었다. 고정값 대비 분명한 이득이 생기는 외란을 확인하기 전에는 힘 감소를 학습의 고유 효과로 보지 않는다.|
|[10h](reports/phase10_reinforcement_learning.md) · 기존 FSM 교체 및 Phase 11|추가 검증 필요|K는 A와 비교해 신규 120개에서 5개를 살리고 4개를 잃었다. Strict는 둘 다 36/120, 전체 계산 시간 평균은 각각 14.54초와 9.49초다. Q의 추가 재확인만으로도 K와 같은 39건을 달성했다. 안착 전 링크 간섭과 복수 물체 출발 문제를 해결하고 더 강한 규칙 대조에서 학습 효과를 다시 검증한다.|

## 2026-12-19 · 9r-e GPU 시드 47

[adapt-check v1](reports/phase09_adapt_efficiency.md#gpu-확인-결과)의 두 초기화 모두 분산 처리와 저장 검증을 통과했다. 진행률의 완료 단위는 저장본을 다시 읽어 확인한 모델로 채택한다. 실물 가중치 전체 미세조정은 같은 17개 시연에서 무작위 초기화 대비 관절 RMSE 47.3% 감소, 모델별 52.43초와 53.13초였다. 한 시드에서 측정한 명령 오차이므로 실제 조작에 대한 채택은 추가 검증이 필요하다.

## 2026-12-19 · 9r-d/e · 실물 초기화의 적용 범위

[GPU 40개 조건, 개발 138회, 독립 240회](reports/phase09_adapt_grid.md) · [시드별 전환](results/phase09-adapt-v1/grid_test_pairs.csv) · [실행 지문](reports/phase09_adapt_grid_files.md)

- **조건부 채택**. 합성 시연 17개, 800회 갱신, 학습 시드 43, 집게 한 축에서 실물 가중치 전체 미세조정 Diffusion을 후속 비교 후보로 남긴다. 무작위 초기화 대비 신규 30개에서 인양 유지 17→25, 완료 14→20, Strict 13→19였다. 동일 배치 6개 개선, 0개 퇴행이다. 고전 기준 23개에는 미달했다. 평균 계산 시간은 19.41→24.53초로 늘었다. 완료까지 더 많은 단계를 수행하므로 모델 추론 지연만의 차이로 해석하지 않는다.
- **보류**. 두 BC의 6축 하강 또는 폐쇄는 개발 완료 0건이며 3302004에 충돌 경보 1건이 있었다. ACT 전이 모델은 신규 29회 집게 인계 중 14회에서 접촉 후 다시 열렸다. 마지막 접촉 유지 검사는 계속 적용한다.
- **추가 검증 필요**. [시연 절감량](results/phase09-adapt-v1/grid_efficiency.json)을 판정할 24/30 이상 후보가 없다. 미진입 조건은 미측정이다. 다음 비교에서는 같은 제어 권한과 예산에서 학습 시드를 반복하고 좌표를 맞춘 두 통의 하강 여유를 조사한다. 기존 10h 정책과 독립 평가를 유지한다.

## 2026-12-19 · 9r-f와 10i~l의 제어 권한

- **조건부 채택**. [10l](reports/phase10_hybrid.md)의 120개 같은 배치에서 기존 시연 17개 집게 모델의 실물 가중치 전이는 무작위 초기화보다 8개가 새로 성공하고 1개를 잃었다. 심사 목표는 E를 능가하는 것이었으나 E는 40/120, 전이는 29/120이었다. 새 시연과 학습 시드별 검증 전에는 명령 축을 늘리지 않는다.
- **추가 검증 필요**. [9r-f](reports/phase09_extend.md)의 DDIM 4회는 8회보다 추론 시간이 약 28% 감소했으나 실제 물리 실행 검증이 없다. 제어에는 8회를 유지한다. 검증한 Train 성공 후보 14개 중 복구 4개는 정상 시연과 따로 보관한다. 영상·물리 원본 해시 재확인을 먼저 한다.
- **추가 검증 필요**. [10i](reports/phase10_jaw.md)의 전이 모델과 잔차 보정 두 방식이 모두 개발 5/6이었다. 학습 결정에 도달한 30개 시도의 보상은 모두 9.315554였다. 정책을 구분할 신호가 없으므로 실제 감지 가능한 접촉 시점과 회복 가능한 실패를 포함한 개발군에서 재검토한다.
- **기각**. [10k](reports/phase10_routes.md)의 보수적인 분리 평면과 대체 안착 후보는 원래 정지했던 8개 배치에서 새 성공이 없었다. 정밀 거리 계산에서 0이 나왔다는 사실만으로 접촉을 확정하지 않는다. 실제 충돌 검사와 통 여유를 유지한다.
- **기각**. [10j 선택기를 10l에 적용](results/phase10-hybrid-v1/decisions.csv)하면 선택 62회, 완료 39/120으로 E보다 한 건 적다. E가 못 하던 작업을 새로 완료한 사례는 없다. `3643003`에서 BC를 선택한 뒤 접촉이 없어 정지했다. 성능 차이가 입증됐다는 뜻은 아니다. E를 교체하기 위한 개선 근거가 부족하다. 전이 모델을 실제로 선택하는 개발군 없이 잔차와 결합한 정책을 승인하지 않는다.

## 2026-12-20 · 9r-g 오프라인 입력 재사용

**조건부 채택**. [동일한 저장 시점 기준](reports/phase09_vault.md)으로 온라인 입력 12블록은 초당 233.44프레임, [오프라인 v2](results/phase09-vault-v1/offline.json) 192블록은 1,034.35프레임을 기록했다. 55.25 GB와 전처리 비용을 들인 캐시를 동일한 입력의 후속 학습에 재사용한다. 구간 차이가 있어 처리량 개선의 원인별 기여도는 미확정이다. 영상 해상도나 정합 규칙을 바꾸면 재검증한다. 가중치의 제어 적용은 새 독립 평가 후 판단한다.

## 2026-12-20 · 9r-g 오프라인 BC·ACT 연속 실행

**조건부 채택**. 개별 GPU 노트북 대신 [v1](reports/phase09_pair.md) 한 번의 실행으로 두 모델을 순서대로 학습하도록 사용자 요청을 반영했다. 모델별로 두 장의 DDP, 학습 상태 분리, 블록별 두 세대 보관으로 ACT가 중단돼도 저장된 BC를 재사용한다. [Diffusion의 측정치](results/phase09-vault-v1/offline.json) 1,034.35 frame/s를 두 번의 전체 처리량에 적용하면 약 79.5분이다. 실제 처리 시간과 제어 성능은 미측정이다. 각 4,367개 시연의 1에폭 저장과 신규 독립 평가를 확인한 뒤 추가 학습 여부를 사용자와 결정한다.

## 2026-12-20 · 9r-g 실물 1에폭 기준선 동결

**채택** 범위는 사전학습 기준선이다. [BC·ACT 저장본](reports/phase09_pair.md)은 각각 1,308.2 및 1,249.7 frame/s를 기록했고 두 모델 합계는 64분 18초였다. 훈련 손실은 축과 시간창별 목적이 달라 모델 간 성능 지표에서 제외한다. 4,367개 모두 학습에 포함돼 실물의 기존 검증 분할로 일반화 성능을 추정하지 않는다. 추가 학습은 새 MuJoCo 결과를 보고 사용자가 결정한다.

### 2026-12-20 · 9r-g 개발 평가의 제어 범위

[phase09-pair-v1 개발 114건](reports/phase09_pair_eval.md)에서 실물 4,367개 BC·ACT는 6번씩 12 N 초과로 정지해 **기각**했다. 세 모델의 하강 및 직접 제어는 모두 명령 변화율에서 보류했다. 2/6을 완료한 신규 Diffusion은 **조건부 채택**으로 집게만 독립 평가한다. 같은 배치 FSM과 기존 실물 Diffusion은 6/6이다. 이 단계에서는 신규 모델의 우위를 확인하지 못했다. [평가군](results/phase09-pair-v1/freeze.json)은 신규 결과를 보기 전에 고정했다.

### 2026-12-20 · 9r-g 독립 평가 판정

[1,000회 물리 기록](reports/phase09_pair_eval.md)에 근거해 실물 4,367개 Diffusion의 기존 34개 모델 대체를 **기각**한다. 일반 완료 36→13건, 엄격 완료 10→13건이다. 기존 모델의 과적합은 미확인이다. 고전 FSM이 34/120 엄격 완료했다. 개별 제어 권한과 종료 기준을 보존한다.

## 2026-12-20 · 9r-i~m · 집게를 닫는 시점의 정보와 제어 권한

실험 `phase09-reflex-v1`의 [측정값](reports/phase09_reflex.md), [물리 비교](reports/phase09_reflex_physics.md), [후보 순위](results/phase09-reflex-v1/freeze.json)를 사용한다. 기존 9r-g 개발 결과를 재현한 뒤 단일 요소와 조합의 개발 성적만으로 독립 평가 후보를 정했다. 선택 결과가 독립 성적과 달라도 바꾸지 않는다.

- **조건부 채택**. 600 Hz에서 한쪽 패드가 0.15 N 이상인 첫 신호를 기억해 다음 30 Hz 집게 명령에 반영한다. 신규 BC·ACT 과부하 12건 중 6건은 양쪽 신호 이후 대응할 명령 시점이 없었다. 단순 유지나 양측 신호만으로는 늦을 수 있다. 12 N·3 N 초과 정지와 모든 경로 검사는 유지한다.
- **조건부 채택**. BC는 A3와 D4 조합, ACT는 A3, Diffusion은 C7로 한정해 독립 평가한다. 각 후보는 신규 개발에서 6/12 완료했다. BC의 350/350회 목표 수정, ACT의 엄격 완료 2/12, Diffusion의 시간 결합에 따른 목표 변화는 각각 따로 평가한다.
- **기각**. 같은 첫 잡음을 재사용하는 B4와 C7을 조합한 조건은 0/12, 행동 후보를 네 개 생성한 B7은 0/6이며 CPU 평균 추론 시간도 57.1 ms였다. D10은 제어권이 고전 명령 위주라 학습 모델 단독 성과로 선정하지 않았다.
- **추가 검증 필요**. 모의 감쇠를 키워 과부하를 줄이면 양쪽 접촉까지 사라질 수 있다. 실측 모터·패드 계수와 접촉력 없이 공식 환경을 바꿀 근거가 없다. 시뮬레이터 안에서 확인된 효과와 실물 적용 판단을 분리한다.
- **독립 평가 후 판단**. 120개에서 FSM 완료 42, Strict 37을 기준선으로 유지한다. [대응 비교](results/phase09-reflex-v1/paired.csv)에서 BC·ACT·Diffusion의 전체 성공 획득/손실은 1/6, 1/9, 0/4다. 좁은 범위의 C7은 완료 30/30으로 조건부 채택하되 Strict 24/30, 추론·보정만 33.3 ms 초과 95/2,650회라 실시간 적용은 보류한다. BC의 집게 보정 100%와 ACT 완료 34건 중 27건의 과도한 밀림을 고려해 FSM을 대체하지 않는다. 67개 폐쇄 전 실패를 우선 조사한다. 추가 에폭·미세조정은 사용자 판단을 기다린다.

### 2026-12-20 · 9s-a~c · 기존 승인 문턱 유지

[근거](reports/phase09_gates_perception.md). 고립 픽셀만 제거해 최종 실패에서 회복된 배치는 0/23이다. 물체 개수 검사 제거는 장애물 4건을 허용해 기각한다. 5×5 인접 영역을 없애면 최초 승인 57→68이지만 미확인 영역이 남아 실제 적용하지 않는다. 기존 깊이 모델의 3종 F1 0.955, 검출 11.4 ms를 기준으로 둔다. 동결 격자 두 모델의 큐브 검출 0/120, 범용 마스크와 깊이 조합의 26/120으로 인해 기존 센서를 유지한다. 전용 마스크와 가림별 독립 검증이 추가되면 재검토한다.

### 2026-12-20 · 9s-d~l과 9t · 실패가 다음 단계로 이동했는지 검사

- [phase09-gates-v1](reports/phase09_gates.md)에서 H의 카메라 설정 검사를 **조건부 채택**한다. 정상 개발 16건의 기존 결과를 유지했고 교정 오류 위험 4건을 차단했다. F 통합으로 승인 62→68, 인양 유지 50→66에 도달했지만 완료는 같은 42건, 평균 벽시계는 11.38→12.96초였다. 기본 제어기 일괄 교체와 G의 추가 적용은 **기각**한다. G는 1건을 잃었고 별도 과부하가 1건 있었다.
- [원인 분리](reports/phase09_tamp.md)에서 IK 허용 오차 완화는 **기각**한다. 허용 범위를 유지한 채 목표 기울기 후보를 바꿔 과거 5건을 해결했다. T5는 기존 성공 3건을 유지했지만 추가 계산과 기존 장면 선택 편향이 있다. 다중 물체는 **추가 검증 필요**로 두고 물리적 해제와 재파지 능력 검증 전에는 계획을 실행하지 않는다.

### 2026-12-20 · 9u LG-a/b · 영상을 포함한 무손실 보관

[기록 비용](reports/phase09_expert.md)에서 사전 지정 10개 쌍은 명령과 종료가 일치했고 기록 활성화로 벽시계 합이 53.1% 증가했다. 비공개 출력의 Zstd+참조 저장을 **조건부 채택**한다. 진단 10건 기준 14.23% 감소했고 별도 세션에서 전체 60파일을 다시 확인했다. 렌더 일치가 24/30이라 원본을 상태 기반 재생으로 대체하는 방식은 **기각**한다. 통합 전에는 실제 재배치·재파지의 발생량, 카메라 호출 빈도, 원격 블록 비용을 다시 측정한다.

### 2026-12-20 · 9t-f · 중간 행동 후보의 범위

[phase09-gates-v1/holdout](reports/phase09_tamp.md)에서 센서 C 52/110 → D·E·F 각 56/110이다. 추가 4개가 모두 같은 배치이고 손실은 0개다. F의 817개 노드 대비 D는 410개였다. 계획 탐색을 단계적으로 확장하는 개발 가설은 **조건부 채택**한다. L2·L3의 센서 0과 Oracle 10, L5·L7의 양쪽 0을 별도 문제로 분리한다. 안전한 물리 실행 근거가 없는 재배치와 재파지를 기본 경로에 추가하는 결정은 보류한다.

### 2026-12-20 · 9t 기울기 단독 대응 비교

[tilts v1과 chain v2](reports/phase09_tamp.md)에서 접근·인양 기울기 대안을 개발 기준선으로 **조건부 채택**한다. 과거 진단 3→8/10을 재현했고 T5와 일반 완료가 모두 일치했다. T5는 엄격 완료 +1건과 불필요한 인양 2건 예방, 평균 벽시계 36.58→54.12초다. 모든 장면의 일괄 사전 계획 채택은 보류한다. 다음 개발에서 종점의 타당성을 먼저 확인하고 추가 위험과 독립 완주·계산 비용을 다시 비교한다.

### 2026-12-20 · 9v·9w 동결 비교군

[development v1](reports/phase09_pitch.md)의 신규 8개에서 C 2개·평균 13.95초, E 3개·25.12초, F 3개·22.74초, G와 H 각각 3개였다. 3802 진단군에서 C 6/6, P와 L 각각 1/6이었다. 사전 지정한 A·C·G·H의 교호작용 비교에 두 각도만 조정하는 C를 유지한다. E·F는 사전 검사 비용 비교를 위해 보존한다. 물리 98회에서 위험 0건과 52개 대조에서 위험 승인 0건을 근거로 독립 평가 진입만 조건부 채택했다. H는 9s H와 구별한다. 기본 정책 교체는 독립 결과를 본 뒤 검토한다.

### 2026-12-21 · 9v·9w 독립 결과와 9x 진입

- [9v·9w 960회](reports/phase09_pitch.md)에서 자동 C와 고정 B의 완료·Strict가 각각 46·40으로 동일했다. A 대비 C는 +1/−0, E는 +4/−1, F는 +3/−0이었다. E의 평균 경과 시간은 31.35초로 A의 16.90초보다 길었다. **기본 FSM 유지, 추가 검증 필요**. E의 Strict 향상은 다중 비교 보정 전이고 일반 완료 차이는 유의하지 않았다.
- [9w O7](reports/phase09_pitch_perception.md)과 [9x 형상 대조](reports/phase09_pitch_fusion.md)에서 관측 외접원은 56→82개 계획을 찾았으나 대응한 210개 중 202개에서 수평 경계가 일부 누락됐다. **실행 적용 기각**. 센서 추정과 실제 물체 외곽을 함께 확인할 추가 자료가 필요하다.
- [9x 동결](results/phase09-fusion-v1/freeze.json)에서 신규 I~L은 검증 12개 중 각각 6개를 완료했고 회귀 22개에서 J는 I보다 2개 더 완료했다. 사전 위험 판정이 0인 9개 조건만 신규 평가에 **조건부 채택**했다. 다중 물체 A~K는 계획 진단으로 한정한다.

### 2026-12-21 · 9x 형상 선택과 9y 출발 거부

- **기각**. [x-multi v1의 간격 대조](results/phase09-fusion-v1/x-multi/boundary.csv)에서 관측 볼록 껍질은 잘못된 승인 14/263, 외접원은 경계 미포함 202/210이었다. 기존 여유를 유지하고 미관측 영역을 포함하는 형상과 일치 검증이 확보될 때 재검토한다.
- **기각**. [기존 23개 출발 거부](reports/phase09_ygates.md)에서 고립 픽셀 하나를 제거해 통과한 경우는 0개다. 전체 허용 문턱을 낮추는 방법은 채택하지 않는다. **추가 검증 필요**. 9y-b~k에서는 가림 보호와 실제 거리, 인식 복구와 최종 작업 완료를 구분한다. 기본 제어기를 유지한다.

### 2026-12-21 · 9x 120배치의 재관측과 T5

**추가 검증 필요, 기본 FSM 유지.** [x-final-a~c](reports/phase09_pitch_fusion.md) 1,080회에서 A → J 완료는 49 → 50건, Strict 47 → 50건이었다. 완료 차이의 95% 대응 구간 −1.67~3.33%p, 계획 평균 0.25 → 17.56초다. I → J의 추가 인양 1건은 운반에서 멈췄고, K와 L에서 완료 전환이 없었다. 통 무작위화 0/30과 4061005의 시간 회귀를 별도 개발군에서 해소하고 독립적으로 재확인할 때 검토한다.

### 2026-12-21 · 9y 재관측 첫 자세의 위험

**기각**. [시작 거부 자세 43개](results/phase09-redesign-v1/y-dev/clearance_summary.json) 중 14개 실제 침투, 7개 8 mm 이내라서 거부 조건 일괄 완화는 제외한다. 나머지 22개에서 초기 간격이 확인됐지만 관측 외곽을 유지한 방향성 링크만으로 8 mm를 입증한 경우는 0개다. 통의 보이지 않는 면을 포함한 관측 경계와 회전 경로를 모두 검증한 뒤 재검토한다.

### 2026-12-21 · 9y-k 단일 큐브의 인식 재설계

[phase09-redesign-v1의 독립 840회](reports/phase09_pitch_redesign.md)에서 A 완료 45/120, Strict 43/120, B~G 각각 두 지표 모두 53/120이었다. A 대비 G의 완료 회복 8·손실 0, 대응 차이 +6.67%p, 탐색적 McNemar p=0.0078125다. B 대비 G는 완료 전환이 없었고 대상 확인 1건을 잃었다. G의 계산 경과 평균은 41.72초로 B 39.98초, A 20.13초보다 길었다. 실제 시뮬레이션의 공식 30초 제한은 유지했다.

**기존 FSM 유지**. 9x J를 B로 비교하는 연구용 구성은 **조건부 채택**한다. C~G의 기본 적용은 **기각**한다. 두 위치를 바꾸면 모두 0/30이고, 추가 관측 뒤 재계획 후보 150개가 모두 거부됐다. 8개 배치에서 초기 어깨와 통의 원시 음수 간격을 확인했으며 전체 56회 모두 명령을 발행하지 않았다. 실제 명령 이후 기록한 충돌은 0건이었다. 전체 회전 경로의 안전과 안착·운반 후보의 추가 유효성이 별도 개발군에서 확인될 때 재검토한다. [승인 근거](results/phase09-redesign-v1/scene_evidence.csv) · [대응 분석](results/phase09-redesign-v1/effects.csv) · [감사](results/phase09-redesign-v1/verification.json)

## 2026-12-21 · Phase 9 종료와 10.1~10.4 · phase10-rpl-v1

- **채택**. [동일 배치의 9y 독립 결과](reports/phase09_close.md)를 고정했다. A 45/120, B와 G 각 53/120이며 B→G 추가 성공은 0이다. 기존 FSM 기본값과 B·G 원본을 보존한다. 추가 번호 없이 9y에서 마감하고 [Robot Policy Learning](reports/phase10_rpl.md)을 시작한다. 기존 10a~10l의 기록은 독립 보존한다.
- **조건부 채택**. 기존 검출기의 큐브 0/120에서 점수와 위치 기준을 함께 넘긴 37개 상자가 공으로 분류됐다. 전용 YOLO 분할을 첫 실험으로 선정했다. 신규 상단 검사 144뷰에서 통 검출 139건과 clear 102건의 차이가 있어 마스크와 공간 승인을 따로 검증한다. CPU 분류·통 검사 평균 27.10 ms다. 다중 시점 중앙값은 XY 오차 감소 근거만 있어 실행에 채택하지 않는다.
- **추가 검증 필요**. [기존 재계획 60쌍](results/phase10-rpl-v1/prior_pairs.csv)에서 선택 0이다. 771,740개 적분 스텝을 대조하고 Strict 시연 40건의 경로 묶음을 구성했다. 전이 및 무작위 초기화 6개 구성을 비교한다. 검증 전문가가 7장면으로 제한돼 있다. GPU 결과와 안전 검증을 확보한 뒤 신규 배치의 완료·Strict·실패 전환 및 연산비로 재검토한다. 학습 전에는 제어기 교체를 보류한다.

## 2026-12-21 · 실물 사전학습, 시뮬레이션 적응, 실물 재검증

- **채택**. Phase 10의 목표를 실물 배포 가능성으로 정한다. 기존 9y와 예비 RL, 합성 6종 및 운반 학습 기록은 유지한다. [전이 실험](reports/phase10_sim2real.md)에서 시뮬레이션과 실물 인식, 폐루프, 실기를 각각 평가한다. A~G의 우열은 미정이다.
- **조건부 채택**. [real-labels v1](results/phase10-rpl-v1/real-labels/quality.json)의 1,668/170장으로 상단 시점 통 하나의 탐색 실험만 허용한다. 실물 외곽은 약한 라벨이며 미검수다. [coverage v1](results/phase10-rpl-v1/coverage/coverage.csv)의 유효 1,969,217장을 전량 사용했다고 해석하지 않는다. 검수 표본·누락·음성군과 계산량을 확인한 뒤 전체 캐시 학습을 설계한다.
- **추가 검증 필요**. [domain v2](results/phase10-rpl-v1/domain/domain.json)의 밝기 5~95백분위에 들어온 장면은 기본 0/16, 시각 변형 3/16, 복합 변형 4/16이다. 이 수치만으로 무작위화의 전이 효과나 최적 범위를 정하지 않는다. [sim2real v1](results/phase10-rpl-v1/sim2real/run.json)은 3,168스텝 계획이며 GPU 시간과 효과는 저장 후 측정한다. G의 추가 계산량과 반복 실물 노출을 함께 비교한다.

## 2026-12-21 · Phase 10.2 · 혼합 학습 기준선

- **조건부 채택**. [sim2real v2](reports/phase10_sim2real_v2.md)의 E를 두 영상 환경을 함께 평가하는 다음 분할 실험의 비교 기준으로 둔다. 846회 갱신한 C·D·E 중 E가 실물 근사 윤곽 61/64, 합성 적중 120/120과 부재 오검출 0/120을 함께 기록했다. [B 대비](results/phase10-rpl-v1/sim2real-v2/paired.csv) 모의 119쌍 추가, 실물 1장 손실이다. D의 실물 63/64와 E의 차이는 작고 보정 p=1이다.
- **추가 검증 필요**. 검수 전 라벨, 서로 다른 마스크 면적 범위, 부재 실물 표본 부족과 단일 학습 시드가 남는다. 3개 고신뢰 불일치를 우선 검수하고 양쪽 환경의 윤곽 정의를 통일한 뒤 신규 시점·가림·음성·폐루프를 재검증한다. 학습 성적을 실행 승인에 쓰지 않는다. 기존 FSM과 안전 감독기를 유지한다.

### 2026-12-21 · Phase 10.2~10.4 실물 전수 순회

- **조건부 채택**. [census](results/phase10-rpl-v1/census/census.json)의 615.56초 전수 조사와 [consensus](results/phase10-rpl-v1/consensus/quality.json)의 85.01초 검증으로 상단 1개 클래스의 실물 약한 라벨 실험을 허용한다. E 단독 59/62에서 E·D 합의 57/59로 채택분의 근사 윤곽 적중은 약 1.4%p 올랐고 적중 수는 2개 줄었다. 손목 연속성 0/192와 독립 정답 부족으로 손목 YOLO 및 실행 승인은 보류한다. 전수 라벨 분포·독립 검수·위험 오승인 결과로 재검토한다.
- **추가 검증 필요**. [command-bank](results/phase10-rpl-v1/command-bank/commands.json)에서 3종의 초기화·인코더·전체 전이 로드 9조건이 호환됐다. 과거 전체 가중치는 Test에 노출되어 신규 실물 분할 비교에서는 무작위 초기화 4종을 사용한다. 운반 후보 304,287창의 성공은 미확인이다. GPU 비용은 [시나리오](results/phase10-rpl-v1/full-scale/estimates.csv)이며 학습 성능과 기존 FSM 교체는 [평가 절차](reports/phase10_full.md)를 거쳐 판단한다.

### 2026-12-21 · Phase 10.2 Full-Real v2 재개

[근거](reports/phase10_resume.md)와 [검사 결과](results/phase10-rpl-v1/resume-audit/audit.json)에 따라 Step 16,200을 **조건부 채택**한다. 16,000·16,200의 파라미터와 AdamW 상태는 모두 유한하다. 화면의 Step 16,325와 마지막 저장 차이는 125스텝이다. 재개 시 기존 LR을 유지하고 AMP 스케일 16,384를 초기값 64로 낮춘다. 배치를 버리거나 경사 이상을 무시하지 않는다. 양쪽 GPU에서 실패를 동기화하고 동일 배치 FP32 재시도를 한 차례만 허용한다. 기존 133.9장/초 대비 비용과 안정성은 재개 후 평가한다. 라벨 확정, 학습 성능 및 기본 제어기 변경은 추가 검증 필요다.

### 2026-12-22 · Phase 10.2 · Full-Continue v2와 시각 전이

[학습·개발 비교](reports/phase10_finish.md)와 [대응표](results/phase10-rpl-v1/full-shift/pairs.csv)를 근거로 실물 전수 1 Epoch의 복구 및 저장 방식을 **채택**한다. 동일 배치 FP32 재시도 3회 후 74,160스텝을 완료했다. Full은 실물 근사 63/64이지만 MuJoCo 기본과 무작위화에서 각각 적중 0/240, 오경보 240/240과 210/240이어서 단독 제어 적용을 **기각**한다. B·E·Full CPU 추론과 채점은 각각 1,024장에 82.70·80.96·83.95초였다. 혼합 E는 240·225건 적중과 오경보 0·0건으로 비교 기준에 **조건부 채택**한다. 실물 부재 정답, 같은 예산의 혼합 비율 비교와 독립 안전 대조가 필요하다. 64장 근사 정답만으로 실기 전이를 판정하지 않는다.

### 2026-12-22 · Phase 10.2·10.3 · 혼합 선별과 첫 명령 검증

[Mix-Screen v2](reports/phase10_screen.md)에서 125스텝씩 26조건, 시드 803으로 비교했다. 공통 초기화 실물 50%에서 시각 무작위화로 무작위 환경 적중 15→229/240, 오경보 3→4/240이었다. 시각 무작위화를 후속 비교에 **조건부 채택**한다. [E 대비 R25](results/phase10-rpl-v1/mix-screen-v2/paired_vs_E.csv)는 +13·−5, 부재 오경보 4건, 검토 패널 −2건이다. E 대체는 **추가 검증 필요**다. 시드 804·805에서 대조군 포함 8조건을 확인하고 실물 오경보를 별도 검수한다. 시드가 달라도 개발 영상 재사용은 독립 평가로 세지 않는다.

[Actions-Guard v2](results/phase10-rpl-v1/actions-guard-v2/errors.csv)에서 지시 조건부 BC 0.80029와 일반 BC 0.80263의 차이는 0.29%다. 이전 전문가 명령 반복 0.40838은 입력 정보가 다르다. [표본 진단](results/phase10-rpl-v1/actions-horizon/horizon.json)의 8시점 평균은 ACT 1.0884, Diffusion 1.6938이다. ACT의 연속 예측과 BC의 첫 명령은 후속 비교에 유지한다. 실제 운반 채택은 **추가 검증 필요**다. 약 52분의 첫 실물 학습·검증 비용과 명령 이력 조건 차이를 고려하여 이전 명령 입력 및 새 물리 검증 전에는 기본 FSM을 유지한다.

## 2026-12-22 · Phase 10.2 · 통 검출 합의와 단일 모델

[반복 결과](reports/phase10_repeat.md)와 [새 장면 대응표](results/phase10-rpl-v1/mix-vote/comparison.csv)를 근거로 공통 초기화, 실물 25%와 시각 무작위화 조건을 후속 대조에 **조건부 채택**한다. 동일 예산에서 반복한 8조건 중 무작위화 장면 평균 적중이 가장 높았다. 실물 검토 영상에서 우선순위는 확정되지 않았다.

세 모델 합의는 **추가 검증 필요**다. 신규 통 포함 장면 120개에서 파일럿 E의 적중 115개를 유지하고 4개를 회복했다. 대응 검정 p=0.125다. 부재 오경보는 두 방식 모두 0/120이며 검출 합의가 한 번의 유효한 단독 검출까지 거부했다. Kaggle CPU 배치 채점 비용은 영상당 E 74ms, 합산 약 239ms였다. 정적 인식 비교에만 사용한다. 검수 실물 양성·음성, 단일 모델 부재 학습 대조와 제어 지연 검증 전에는 기존 기준선 및 FSM을 유지한다.

## 2026-12-22 · Phase 10.2 · 부재 표본 교체와 전체 혼합

[Mix-Negative v2](reports/phase10_whole.md)에서 합성 양성 150장 교체를 **기각**한다. 시드 803~805의 [고정 검증 비교](results/phase10-rpl-v1/mix-negative-v2/scores.csv)에서 평균 적중률은 기존 98.61%, 무작위 89.72%, 높은 점수 순 94.17%였다. 오경보율은 1.81%, 1.53%, 13.33%였다. 조건별 125스텝, CPU 검토 및 채점 544장당 36~49초였다. 정규화 통계만으로 805의 악화를 설명하지 못했다. 다른 교체 비율이나 검수된 실물 음성 확보 시 재검토한다.

[Whole-Mix v1](results/phase10-rpl-v1/whole-mix/run.json)은 규모 확대 실험에 **조건부 채택**한다. 앞선 반복에서 무작위화 적중률이 가장 높은 공통 초기화, 실물 25% 조건을 적용한다. 실물 한 번에 합성 세 번으로 실물 적격 1,186,545장 전체를 사용한다. 합성 기본 장면 2,000개 반복과 배치 확대에 따른 일반화 한계가 있다. 127.29장/초 가정 시 약 10시간 38분이며 사용자 실행 후 검증 전까지 제어기는 변경하지 않는다.

## 2026-12-22 · 10.2 Whole-Mix 수동 백업 복구

원본 v2·v3 출력 목록이 비어 있어 사용자가 보존한 두 슬롯을 [CPU에서 검사](results/phase10-rpl-v1/whole-backup-check/backup.json)했다. 모델과 AdamW 상태 290개, 설정, 스케줄러, 두 순위 난수 상태 형식을 검증했다. 이전 45,200은 보조본으로 보존하고 최신 45,400에서 재개하는 구성을 **조건부 채택**한다. 같은 설정의 남은 분량은 258.5장/초 가정 시 약 127분이다. 재개 후 GPU 진행 위치와 최종 검증은 미확인이다. [실행 및 근거](reports/phase10_whole.md).

## 2026-12-22 · 10.2 Whole Resume v2 검증

[전체 혼합 결과](reports/phase10_whole_results.md)와 [대응표](results/phase10-rpl-v1/whole-resume-v2/paired.csv)에 따라 Whole을 후속 목적지 인식 비교에 **조건부 채택**한다. 무작위화 영상에서 파일럿 E 대비 225→240/240, 기본 영상에서 240→232/240, 실물 근사 윤곽은 61→62/64였다. CPU 8장 배치 추론 및 채점은 장당 평균 70.35ms였다. 기존 제어기는 보존한다. 낮은 신뢰도에 기인한 기본 영상 미검출 8건과 높은 신뢰도의 무작위화 오경보 1건이 함께 발생했다. 점수 기준 일괄 완화를 기각하고 신규 시드와 검수된 실제 부재 장면 및 기하 검증을 다음 조건으로 둔다.

## 2026-12-22 · Phase 10.2 후속 · 동결 분할기의 폐루프 채택 판단

**기각** · [phase10-loop-v1](reports/phase10_loop.md)의 실험 단위는 120개 대응 장면이다. [완료 전환](results/phase10-loop-v1/analysis/contrasts.csv)에서 Whole-Mix를 필수 테두리 제안으로 쓰면 고전 FSM은 49→35회(신규 0, 손실 14, p=0.000122), 9y G는 50→38회(신규 1, 손실 13, p=0.001831)였다. 유일한 추가 성공에서 기준 제어기도 같은 순위·자세의 경로를 찾았으나 벽시계 60초 감시로 멈췄다. 첫 Depth 관측에서 허가됐던 15건이 마스크 적용 후 추가로 거부됐다. CPU 추론 885회 중 33.3 ms 이내는 0회다.

기존 FSM을 유지한다. [기존 결정](reports/phase10_whole_results.md)의 정지 분할 연구 후보는 보존한다. 후속으로는 신규 개발 장면에서 분할을 물체 연결에만 쓰고 보정된 전체 Depth로 림을 재구성하는 방법을 먼저 시험한다. 가림·실제 점유·출발 안전 기준을 모두 유지하고 새 배치의 대응 손익 및 지연을 검증하기 전에는 실행에 적용하지 않는다. 추가 Epoch 학습과 실기 배포는 보류한다.

### 2026-12-22 · Phase 10 관측과 5×5 비교의 중간 판단

- [phase10-affordance-v1](reports/phase10_affordance.md)에서 로지스틱 회귀의 첫 선택은 Validation 63/100, 정적 3회는 66/100, 최근 응답을 반영한 3회는 65/100이다. 이력 기반 선택의 추가 이익은 확인되지 않았다. 독립 평가까지 추가 검증 필요.
- [phase10-k5-v1](reports/phase10_k5_repro.md)은 사후 발견한 테두리 손실의 원인을 분리하려고 3×3을 5×5로 변경했다. 31/32 검사와 안전 조건은 고정했다. 실행 120/360회 검증 시점에 기본 정책은 유지하고 독립군 확인 전 채택을 보류한다.

### 2026-12-22 · Phase 10.2 ICROS 5×5 폐루프 완료 판단

[phase10-k5-v1](reports/phase10_k5.md)에서 깊이·Whole 3×3·5×5를 비교했다. 기존 완료는 49·35·48/120, 신규 깊이와 5×5는 같은 45/120, Strict도 같은 41/120이다. 전체 신규 작업의 합산 제어기 계산 시간은 깊이 2,133.61초, 5×5 2,187.87초였다. 5×5를 경계 누락 진단 방법으로 조건부 채택한다. 기본 깊이 FSM 교체는 기각한다. 신규 완료 이득이 없었고 3×3 변경 효과의 독립 재현 및 복수 물체 안전성은 미검증이다. 새 위험 대조군과 깊이·두 커널의 직접 비교가 필요하다.

### 2026-12-22 · Phase 10.5·10.6 독립 관측 평가 판단

[phase10-affordance-v1](reports/phase10_affordance.md)의 동결 평가 120장면에서 확장 후보의 첫 선택은 규칙 67건에서 학습 80건으로 증가했다. 최근 응답 기반 순서 변경은 정적 재시도와 각 83건으로 같았다. 기존 9y G 72건 대비 이력 정책은 +13, −2였으나 양쪽 랜덤에서는 9→8이었다. 온라인 평균 889.2 ms다. 학습 순위는 정지 관측 연구에 조건부 채택한다. 이력 모델의 추가 효과는 추가 검증 필요다. 기본 제어기 변경과 팔 이동 연결은 보류한다. 새 가림 대조군과 작업 완료·안전 지표를 함께 확인한 뒤 재검토한다.

### 2026-12-22 · 10.7·10.8 출발과 경로를 분리

[zo-probe](reports/phase10_spatial.md)에서 기존 456개 중 시작 거부 416개와 이동 중 거부 11개를 분리해 재현한다. 같은 출발 검사에서 막혔다면 후보를 늘리는 효과가 제한된다. 다중 시점과 규격별 상한은 검사만 대조한다. 기존 기본 정책은 유지한다. 신규 실행 채택은 위험 대조·비용·신규 독립 장면 검증까지 보류한다.

### 2026-12-22 · 공간 지도와 실행 승인 분리

[zo-probe](reports/phase10_spatial.md) 16장면의 네 격자 표현 모두 실제 점유 셀을 자유로 오판했다. 단독 승인 방식은 기각한다. 규격 구간과 다중 시점 조합은 과거 개발 후보 29→137/456 통과, 18.4→81.5 ms로 비용이 늘었다. 형상 누락과 전 구간 안전 대조 및 독립 실행 전까지 승인 방식 교체를 보류한다.

### 2026-12-24 · 10.7/8 검증 모델과 실행 권한

[zo-fit·zo-encoder](reports/phase10_spatial.md) 검증 800제안에서 경로 승인 예측 AUC는 기하 0.932, GraphSAGE 0.923, PointNet 계열 0.951이었다. 동결 실물 Diffusion 인코더는 실제 이동한 160제안의 확인 예측에서 0.899였다. 모델은 제안 및 탐색 순위 비교에만 조건부 채택한다. 격자 모델은 검증 100장면에서 실제 점유 셀의 평균 1.386%를 자유로 오판했고 85.27 ms가 걸려 단독 승인 방식은 기각한다. [독립 평가](research/phase10_zone_freeze.py)에서 사전 지정한 A/B/C/I 중 음성 대조와 개발 조건을 통과한 정책만 검증한다. 기본 FSM은 유지한다.

### 2026-12-24 · 10.8-A 두 시드의 후보 다양성

[사용자 저장 v2 검증](results/phase10-spatial-v1/zo-verify/snapshots.csv)에서 16개 상태 파일과 두 rank를 확인했다. 검증 62장면의 성공 종점 77건에서 K=32일 때 조건부 회귀는 고유 후보 2개, 평균 최근접 RMSE 약 0.050 rad다. CVAE는 32개와 0.052 rad다. [대조표](results/phase10-spatial-v1/analysis/ddp_candidates.csv)의 거리만으로 후보 유효성과 이동 승인을 판단하는 방법은 기각한다. 기존 CPU 비교군을 유지하고 같은 초기 상태의 안전 검사 결과를 별도로 본다.

## 2026-12-26 · Phase 10.9 · 새 경로 생성 모델 학습 보류

[phase10-multipath-v1](reports/phase10_multipath.md)에서 위쪽 경유점은 4/6 Strict로 후보 상한과 같았다. 직접 대비 +3·손실 0이다. [장면당 계획 시간](results/phase10-multipath-v1/methods.csv)은 상단 1.46초, 규칙 4.44초, RRT 1.48초, k-means 3.67초였다. 위쪽 경유점을 이 지그의 조건부 기준선으로 채택한다. 10.8-B에서 유지 명령 반영 오차 .000936 rad가 동결 잔차 .002029보다 낮았다. 7건의 사후 형상 분석은 안전 완화 근거로 쓰지 않는다. 독립 개발 배치에서 고전적 선택보다 실제 완료 상한이 높아질 때 방향 조건부 회귀와 Diffusion을 재검토한다.

## 2026-12-26 · Phase 10.9 후속 · 등록 원통과 직행 복귀의 조건부 채택

[phase10-recovery-v1](reports/phase10_recovery.md)의 관측 중심 검사와 기존 외곽 여유를 유지하고 [복귀 시간](results/phase10-recovery-v1/timing.csv)을 비교했다. 경유점 우선 3/7, 직행 4/7, 직행과 중복 정지 제거 5/7이다. 운반 가능 장면 5건에서 추가 완료 여지가 남지 않았다. 두 거부는 [관측 외곽 거리 상한](results/phase10-recovery-v1/witness.csv)도 음수라 실행을 보류한다. 승인 범위는 해당 시뮬레이션 회귀다. 최단 잔여 시간 2프레임과 좁은 여유 때문에 전체 FSM 반영, 새 신경망 학습 및 실기 적용을 보류한다.

## 2026-12-26 · Phase 10.9 후속 · 기존 파지·운반 정책 유지

[파지 축·운반 자세 검증](reports/phase10_posture.md)에서 거부 2건의 12조건별 예측 324개 모두 어깨 보호 영역에 걸렸다. HOME 허용 범위의 가장 유리한 잔여 여유 상한도 각각 −7.211, −0.274 mm였다. 새 12건의 세 조건 합집합은 8건으로 기존 방식과 같고 축 고정·상승은 기존 복구에서 1~2건을 잃었다. 파지 방향이나 높이의 일괄 변경을 채택하지 않는다. 기존 감독기·HOME·시간 제한과 통 외곽 여유를 유지한다. 어깨 검산은 사후 진단에 한정하고 학습과 실기는 보류한다.

## 2026-12-26 · Phase 10.9 후속 · 파지 계획 전에 HOME 가능성 검사

[첫 유효 관측 검증](reports/phase10_first.md)에서 같은 통 관측과 첫 관절 각도를 고정하면 파지 방향과 운반 높이는 어깨 판정을 바꿀 수 없음을 확인했다. 실패를 결정하는 식의 입력을 먼저 확인하도록 [연구 지침](AGENTS.md)에 기록했다. 인증된 원형 통의 HOME 구간 여유 상한이 0 이하면 배치 불가로 조기 거부하고 전체 분모에 남긴다. 4851022는 중심 오차 0.371 mm에 민감했다. 신규 미확인 41건 모두 어깨 근접 영역에 몰려 여유 축소 근거가 부족하다. 관측 시점 검증을 우선하고 학습과 복귀 시간 변경은 보류한다.

## 2026-12-26 · Phase 10.9 후속 · 통과 블록 동시 관측

[두 시점 확인](reports/phase10_views.md)을 MuJoCo 진단용으로 조건부 채택한다. 기존 관측 거부 2건을 복구하고 기존 성공 13건을 유지했다. 신규 무작위군의 완료는 2/12로 같고, 가림군에서만 한 건 늘었다. 기본 정책과 여유값은 유지한다. 5971010·5973066에서 바닥 관측 범위를 바꿀 수 있는 시점부터 확인한다. 학습과 실기 적용은 보류한다.

## 2026-12-26 · Phase 10.9 후속 · 안착 전 경사 관측

[바닥 추가 관측](reports/phase10_floor.md)을 MuJoCo 진단용으로 조건부 채택한다. 4.5 mm를 넘었던 11건에서 모두 90° 방향을 채택해 안착·복귀했다. 기존 성공 18건과 신규 기준선 성공 3건의 궤적이 같았다. 새 성공 8건 중 7건이 +Y 선별군이고 모든 방향에서 모순을 검사했으므로 일반 배치의 개선 폭과 카메라 한 대의 안전성은 미확정이다. 감독기와 기본 정책을 유지하고 학습과 실기는 보류한다.

## 2026-12-26 · Phase 10.9 후속 · 추가 90° 한 대로 축소 보류

[한 대 실험](reports/phase10_solo.md)에서 빈 통 완료와 궤적은 87쌍 모두 일치했다. 그러나 기본 5시점에서 가려진 200개 배치 중 오승인은 기존 8방향 6건, 한 대 105건이었다. 추가 관측이 실제로 필요했던 17자세 모두에서 한 대로 줄이면 거부 근거가 사라지는 사례가 있었다. 8방향을 비교 기준으로 유지한다. 두 방식이 함께 놓친 54건은 추가 관측 전에 승인됐다. 4.5 mm와 독립 감독기를 유지하고 승인 전 시점별 돌출 검사와 재시도 증거 보존을 별도로 검증한다. 신경망 학습과 실기 적용은 보류한다.

## 2026-12-26 · Phase 10.9 후속 · 하강 승인 전 8방향 검사를 후속 비교에 사용

[하강 전 검사](reports/phase10_precheck.md)는 기존 규격의 오승인 73건을 모두 거부했고 빈 통 49건의 승인을 유지했다. 첫 증거만 유지했을 때는 72건을 놓쳤다. 추가 확인과 첫 증거 보존을 함께 사용하되 두 조건의 효과를 중복 집계하지 않는다. 2×2×4 mm 상자 19건을 놓쳤고 새로 촬영한 26건의 검사 시간 중앙값은 326.2 ms다. 기본 정책과 4.5 mm를 유지한다. 실기 적용과 학습은 보류한다.

## 2026-12-26 · Phase 10.9 후속 · 경사 8시점 고해상도 검사를 후속 비교에 유지

[광선 분석](reports/phase10_rays.md)에서 기존 오승인 19건은 잡음 전에도 3 mm 초과점이 2개 미만이었다. 같은 해상도 재촬영은 1건만 걸렀고 512×384 추가 검사는 19건을 모두 걸렀다. 4.5 mm, 3 mm 초과, 2개 이상 거부 기준을 유지한다. 신규 폐루프에서 추가 검사 시간 중앙값은 렌더러 준비와 해제를 포함해 679.5 ms였다. 시뮬레이션 기준으로 사용하고 기본 제어 설정과 실기 적용은 보류한다. 원래 시점과 광선 밀도를 유지하면서 렌더링 비용을 줄이는 방법을 검증한다.

## 2026-12-26 · Phase 10.9 후속 · 통 주변만 읽는 검사를 시뮬레이션에 조건부 채택

[phase10-roi-v1](results/phase10-roi-v1/README.md)에서 8방향 512×384 투영과 4.5 mm 기준을 유지했다. 미리 준비한 렌더러로 67자세를 교차 측정한 결과 전체 화면 대비 자세별 시간 절감률 중앙값은 36.7%였다. 필요한 깊이와 점 좌표가 일치했고 신규 작업 24쌍의 궤적이 같아 [관심 영역 읽기](reports/phase10_roi.md)를 후속 모의실험에 사용한다. 전체 화면 기준선은 보존한다. 영역만 다시 그리면 더 빠르지만 44장에 깊이 차이가 0.05 mm를 넘은 픽셀이 있어 채택을 보류한다. 렌더러나 카메라 보정이 바뀌면 영역의 누락 여부와 판정을 다시 대조한다. 실기 제어 지연과 움직이는 장애물은 별도 검증이 필요하다.

## 2026-12-26 · Phase 10.9 후속 · 단일 블록의 정면 깊이 기반 재관측을 조건부 채택

[phase10-glimpse-v1](results/phase10-glimpse-v1/README.md)에서 기존 ROI 검사와 관측 보완을 비교했다. 14 mm 보조 카메라의 보정 호출을 수정한 뒤 기존군 Strict 9→10/24, 신규군 12→12/24, 추가 가림군 0→3/8이었다. 센서 대조 건수는 신규군 219→255, 관측 회전은 기존과 추가 가림군에서 합계 12회였다. 기존 감독기와 안착 전 4.5 mm 검사를 유지했다. [보고서](reports/phase10_glimpse.md)의 보정된 가상 카메라·단일 블록·등록 통 조건에서만 후속 비교에 사용한다. 두 블록 중 하나를 놓친 2건은 기존 방식에서도 재현했다. 전경 거리로 추가 거부하면 음성 대조의 목표 선택이 2→0/30건으로 줄었으나 명령 전송 전까지만 확인했다. 복수 물체·가림 간격을 바꾼 새 평가와 추가 검사 포함 폐루프 검증 전까지 일반 적용을 보류한다.

### 2026-12-26 · Phase 10.9 · 첫 관측과 파지 계획 전의 전경 검사 조건부 채택

[phase10-twin-v1](results/phase10-twin-v1/README.md)에서 이전 관측 보완, HOME에서만 거부, 최종 자세 추정에서도 거부하는 세 조건을 대조했다. [두 블록 154개 배치](results/phase10-twin-v1/strata.csv)의 잘못된 계획 허용은 6 → 2 → 0건이었다. 첫 검사만으로는 관측 회전과 정지 재확인에서 각 한 건이 남았다. 추가 검사까지 포함해도 둘을 내부 후보로 선택했지만 둘 다 계획 전에 막았다. [단일 블록 80쌍](results/phase10-twin-v1/tasks.csv)의 엄격한 성공 33건과 궤적을 보존했다. 최종 검사의 CPU 시간 중앙값은 1.91 ms였다.

등록 블록 한 개와 원형 통을 다루는 후속 MuJoCo 실험에 한해 두 검사를 함께 사용한다. 정답 개체 구분이 없는 두 블록 장면에서 조작하지 않는다. 오류가 발생한 기준 배치는 3개다. 두 센서의 동시 가림·깊이 오차와 실기 지연은 검증되지 않았다. [회전 전 거리 거부](reports/phase10_twin.md)는 예상 절감이 실제로 재현되고 단일 블록 손실이 없을 때 재검토한다.

### 2026-12-27 · Phase 10.9 · 관측 지름에 의한 조기 거부 조건부 채택

[등록 블록 실험](reports/phase10_span.md)에서 정지한 HOME의 전경 지름이 48 mm를 넘으면 기존 24 mm 검사에 맞는 중심이 없다. 통과 어깨를 확인한 뒤 이 경우를 먼저 거부한다. [예상했던 회전 13회](results/phase10-span-v1/time.csv)를 모두 없앴고 단일 블록 성공 손실은 없었다. 시야가 확인된 MuJoCo 연구에 한정한다. 지름으로 새 동작을 허용하지 않으며 기존 최종 검사와 기본 제어기는 보존한다.

[두 카메라가 같은 블록을 놓친 대조](results/phase10-span-v1/conditions.csv)에서 두 방식이 같은 11건을 놓쳤다. 정면 카메라 앞 차폐를 감지해 일괄 정지하는 규칙은 가림 진단으로 보존한다. 차폐가 있는 정상 배치까지 멈추므로 작업 정책으로 채택하지 않는다. 시야 불명 상태의 조작은 보류하고 반대쪽 고정 카메라가 가림 영역을 실제로 관측할 수 있는지 먼저 검증한다. 학습과 실기는 보류한다.

### 2026-12-27 · 10.9 · 차폐된 정면 영상의 측면 확인을 조건부 채택

[Cross 실험](reports/phase10_cross.md)에서 기존 방식은 동일한 두 블록의 계획 오승인이 25/116건이었다. 정면 차폐를 확인하고 일괄 정지하면 0건이지만 단일 블록도 128건 모두 계획 전에 거부했다. 측면으로 빈 공간을 확인하면 오승인 0건을 유지하면서 같은 고정판에서 단일 블록 62건이 계획에 진입했고 38건이 엄격하게 완료됐다. 허용 범위는 28 mm 블록과 등록된 원형 통, 검증한 캘리브레이션과 가림판을 사용하는 MuJoCo 진단이다. 기본 제어기와 4.5 mm 등 안전 조건을 유지한다.

[검사 시간](results/phase10-cross-v1/latency.csv)은 단일 블록에서 중앙값 119.8 ms로 정지 상태에 한정한다. 90°를 추가해야 했던 단일 블록 세 건에서 실제 성공이 없었다. 두 번째 카메라의 상시 설치는 추가 검증이 필요하다. [누락된 성공](results/phase10-cross-v1/changes.csv) 중 고정판 Span만 계획 직전에 도달한 네 장면을 우선 진단하고, 270°만으로 부족하면 거부하는 조건을 별도 장면에서 비교한다. 일괄 정지와 두 대의 조건부 촬영을 같은 분모로 유지한다.

### 2026-12-28 · 10.9 · [경로 학습과 측면 카메라 비교](reports/phase10_route.md)

**고정 상단을 지그의 운반 기준선으로 조건부 채택한다.** 사용자 지시에 따라 [경로 학습 보류](reports/phase10_multipath.md)를 이번 비교에서 해제했다. [phase10-route-v1](results/phase10-route-v1/metrics.csv)의 같은 12조건에서 고정 상단이 9건으로 단일 회귀보다 1건 많았다. 규칙·RRT-Connect·k-means·방향 회귀·Diffusion도 같은 9건을 끝냈다. 모든 후보의 사후 상한도 9건이었다. 기준선에는 기존 안전 검사를 모두 적용하며 거부 시 정지한다.

**완료율 향상을 목적으로 Diffusion 32개를 쓰는 안은 기각한다.** 첫 경로부터 9건을 끝냈다. [검증 오차](results/phase10-route-v1/rmse.csv)는 0.33566 → 0.03533 rad로 줄었지만 평균 계획 시간은 0.60 → 19.33초였다. 고정 상단은 0.94초였다. 단일 회귀의 과적합, 출발 4개와 물리 시험 시드 1개의 제약이 있다. 단순 경로에서 실패하고 다른 안전 경로에서 안착과 HOME을 모두 달성하는 새 사례가 있을 때 재검토한다. 10.14와 실물은 미검증이다.

**[270° 단독](results/phase10-mono-v1/totals.csv)은 고정 가림판의 정지 선별에만 조건부 채택한다.** 두 블록에서 양쪽 모두 오승인 0/168건이었다. 한 대를 쓰면 촬영 수가 30.5% 줄고 90° 보완으로 새로 성공한 사례가 없었다. 접근 계획 시간 초과 1건을 포함한 엄격한 성공은 45 → 44/152건이다. 동일 성능을 보장하지 않으며 가려진 영역은 정지한다. 미등록 형상이나 센서 조건에는 적용하지 않는다. 기존 두 대 방식과 별도의 안착 전 8방향 바닥 검사를 유지한다.

## 2026-12-28 · Phase 10.9 · 양쪽 무작위 60건의 기준선과 정답 인식

[phase10-paired-v1](reports/phase10_paired.md)에서 **현재 10.9를 개발 기준선으로 채택**한다. 10.2 A와 같은 60장면에서 엄격한 완료가 0→15건으로 +25.0%p다. 정답 인식은 25건으로 11건 획득, 1건 상실이다. 이 중 기존 전면 재관측도 통과한 성공은 23건이다. [누적 실행 시간](results/phase10-paired-v1/totals.csv)은 각각 203.4, 1,816.4, 2,644.2초로 도달 단계가 다르다.

[정답 정보](results/phase10-paired-v1/information.csv)는 진단에만 쓴다. 실제 카메라로 얻을 수 없는 정보와 재관측 거부 대체가 포함되어 제어용 채택은 기각한다. 관측·재관측 14건에서 10건을 끝냈으므로 인식 개선에 근거가 생겼다. 센서로 재현할 수 있는 효과는 **추가 검증 필요**다. 사각지대 10건의 HOME 불가와 접근 거부 11건은 인식으로 복구하지 못했다. 학습이나 안전 여유 변경은 시행하지 않았다. 새 시드에서 검증하기 전까지 이 수치는 개발군에만 적용한다.

## 2026-12-28 · Phase 10.9 · 122 mm는 시뮬레이션 비교에 한정

[측정한 오차](results/phase10-clearance-v1/quantiles.csv)를 반영한 어깨 기준에서 개발 5건과 새 시드 2건이 추가로 완료됐다. [새 시드](results/phase10-clearance-v1/contrasts.csv)의 개선 폭은 +3.33%p이며 통계적 불확실성이 크다. 두 방식에 공통으로 하강 중 충돌 1건이 남아 전체 무충돌 조건을 충족하지 못했다. 후보는 연구용으로 보존하고 **기본 거리 131 mm와 접촉 감독을 유지**한다. 장비별 보정·백래시·하중·추종 오차를 측정하기 전 실물에 적용하지 않는다.

[관측 실패 14건](results/phase10-clearance-v1/visibility.csv) 중 8건은 같은 화면에서 두 물체를 올바르게 식별한 적이 있다. 단일 프레임 분류, 관측 간 일치와 안전 검사를 별개로 평가한다. 이 비교에서 신경망을 학습하지 않았다. 새로 사용한 시드는 이후 개발이나 학습에 재사용하지 않는다. [상세 판정](reports/phase10_clearance.md)

## 2026-12-28 · Phase 10.9 · MuJoCo 기본값 채택과 관측 학습 보류

[phase10-observation-audit-v1](reports/phase10_observation_audit.md)에서 사용자 지시에 따라 초기 접촉 재추첨과 어깨 122 mm를 새 무작위 원형 통 시뮬레이션에 **채택**한다. 앞선 연구용 한정 결정을 이 범위에서 갱신한다. 초기 접촉 11/120→0/120, 추가 검사 12회였다. 기존 유효 집단의 완료율은 개발 +8.77%p, 6211 +3.85%p였다. 실물의 여유와 과거 실행 묶음은 유지하고 추가 여유 튜닝을 종료한다.

시점 간 4 mm와 주변 5×5 조건은 유지한다. 21장면의 다중 시점 차이는 최대 2.47 mm였고, 6161012에서는 초기 가림이 기준 위치를 왜곡했다. 3×3은 경고를 9프레임 줄였지만 장애물 누락과 완료율이 검증되지 않았다. 두 상단 위치 이상에서 두 물체를 식별하고도 관측이 거부된 사례는 1건이다. 단순 위치 합의 규칙보다 학습이 유리한지 판단할 근거가 부족해 모델 선택과 학습을 보류한다. 6211을 진단 사례로 전환하고 6291·6292를 미사용 최종 구간으로 지정한다.

## 2026-12-28 · Phase 10.9 · 조건부 채택 · 정지 상태의 추가 시점

[phase10-shade-v1](reports/phase10_shade.md)에서 수직, 경사 추가, 단일 통과 시 이웃 추가 순으로 23건에서 새로 두 시점을 확보한 수는 3, 5, 9건이다. 경사와 이웃 포함의 엄격한 완료는 각각 5, 8건이다. 신규 무작위는 8/30에서 9/30으로 늘었고 기존 8건을 모두 유지했다. 신규 이득 한 건은 이웃 시점까지 필요하지 않았다.

[추가 시점 모드](research/phase109_simshade.py)는 여러 고정 시점을 제공하는 정적 MuJoCo 실험에만 조건부 채택한다. 추가 관측을 요청한 기존 14건에서 CPU 누적 시간 중앙값이 2.30초다. 장비가 없는 환경과 실물에는 적용하지 않는다. 기준선 `sim`, 기존 감독, 인식기와 독립 평가 시드를 보존한다. 실제 센서 위치·동기화와 정지 중 장면 변화에 대한 증거가 있으면 배포 여부를 다시 판단한다.

## 2026-12-28 · Phase 10.10 관측 보조와 안전 승인

[phase10-perception-v1](reports/phase10_perception.md) · [수치](results/phase10-perception-v1/test_scores.csv) · [학습 비용](results/phase10-perception-v1/training.csv)

- **조건부 채택** · 원형 통 두 시점의 높이 표현 PointNet을 관측 분석용으로 둔다. 새 배치 1,600쌍에서 Brier는 기본 PointNet 0.2500, CNN 0.0923, 높이 추가 0.00170이었다. 시드당 학습 62.9~69.0초, 두 모델과 전처리 p95 3.10 ms다. 기본 PointNet은 이 예산에서 기각한다.
- **단독 승인 기각** · 안착 0.5 판정이 장애물 5건을 놓쳤다. 검증 기준에서도 2건을 놓치고 486건을 빈 바닥에서 거부했다. 미확인 거리와 돌출점 결합 검사는 각각 0건과 229건이었다. 어깨 CNN은 검증 기준에서 접촉 4개를 놓쳤고 간격 MAE 0.953 mm로 외곽선 0.184 mm보다 컸다. 시뮬레이션 122 mm, 4.5 mm와 실기 여유, 감독기를 그대로 유지한다.
- **추가 검증 필요** · 신규 양쪽 랜덤의 원형과 사각을 같은 비율로 배치해 안착과 HOME까지 대응 비교하기 전까지 작업 개선은 미판정이다. 누락과 비접촉 거부, 실제 충돌과 전체 완료를 따로 검토한다.

## 2026-12-28 · Phase 10.10 첫 시점 선택

[phase10-both-v1](reports/phase10_both.md) · [대응 손익](results/phase10-both-v1/changes.csv) · [시점별 비용](results/phase10-both-v1/trials.csv)

- **기각** · 앞서 보류한 작업 완료율을 양쪽 무작위 새 30장면에서 측정했다. 기존 9/30 대비 면적 및 신경망 방식이 각각 8/30이었다. 두 대안은 각각 1건 복구, 2건 손실이었다. 적격 8건에서 면적과 신경망의 선택이 같았고 선택 소요시간 p95는 각각 5.12 ms와 83.59 ms였다. 기존 재관측을 유지한다. 정적 장애물 분석용 PointNet의 조건부 채택과 동작 승인 기각은 유지한다.
- **추가 검증 필요** · 사각 통은 세 조건 모두 0/15이고 새 점수가 적용된 장면이 없다. 사각 통의 관측과 형상 인증을 분리해 검토하고, 같은 배치의 서로 다른 관측 행동에서 완료가 달라질 때 그 결과를 예측하는 방식만 새 시드에서 재검토한다. 전체 90회 충돌 0건은 실물 안전 인증에 쓰지 않는다.

## 2026-12-28 · Phase 10.10 · 실물 영상 명령과 재관측 각도

[phase10-action-v1](reports/phase10_action.md) · [대조표](results/phase10-action-v1/comparison.csv) · [내부 차분](results/phase10-action-v1/smoothness.csv)

- **조건부 채택** · 상단·손목 영상 조건부 회귀를 같은 지시의 오프라인 예측에 사용한다. 231시연 훈련 후 보류 18시연에서 MAE 4.616 → 4.410, 단일 모델 CPU p95 약 5 ms다. 다른 지시 21시연에서는 4.563 → 4.778로 악화해 일반화 주장은 기각한다.
- **기각** · 실물 1초 예측을 직접 보내는 방식은 두 위치 무작위 30장면 모두 가속도·가속도 변화율로 거부됐다. 안전 한계를 유지한다. 시간 보간을 포함한 경로 표현으로 출발과 실제 완료가 달라질 때 재검토한다.
- **추가 검증 필요** · 같은 장면의 기존 10.9, 사각 통 지원, 첫 재관측 각도 생성의 Strict는 5, 7, 8/30이다. 특징 계산과 신경망 선택 p95는 14.18 ms다. 6개 적격 장면에서 한 건을 보탰으나 두 후보의 사후 상한도 8건이다. 단순 중간 각도와의 차이가 분리되기 전까지 기본 제어를 유지한다.
