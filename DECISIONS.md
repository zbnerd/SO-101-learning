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
