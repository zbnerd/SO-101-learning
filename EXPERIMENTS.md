# 실험 기록

## 실데이터 연구

| 실행 | 조건 | 관측 결과 |
|---|---|---|
| `phase01-pca-v1` · `geekdele/so101-phase01-pca/1` | Kaggle CPU, GPU·인터넷 비활성, 실데이터 4,367 에피소드, 기존 v4 분할 시드 42, Train 전용 StandardScaler 및 PCA | 완료. 5개 주성분에서 Train 누적 설명 분산 98.4905%, Validation RMSE 0.123214, Test RMSE 0.121032. 기준선 Test 0.988525. 적합 0.450초, 실행 스크립트 13.043초, 최대 RSS 732.64 MiB. |
| `phase02-clustering-v1` · `geekdele/so101-phase02-clustering/1` | Kaggle CPU, 동일 분할과 입력 SHA-256, 에피소드당 3프레임, Train 10,479·Validation/Test 각 1,311 | 완료. Test Silhouette 자세 K-means 0.3121, 명령 MiniBatch K-means 0.3084. DBSCAN 다군집 설정은 Validation 할당률 90% 미달. 학습·평가 22.61초, 최대 RSS 587.96 MiB. |
| `phase03-autoencoder-v1` · `geekdele/so101-phase03-autoencoder/1` | T4 x2 요청, DDP 2프로세스, 동일 분할, 잠재 차원 2·3·4·5 | 초기 `QUEUED` 후 사용자가 대기 중 취소. Kaggle `CANCEL_ACKNOWLEDGED`, `Canceled by request.` 확인. 학습 및 결과 파일 생성 전 종료. 제출 전 GPU 잔여 29.59h. |
| `phase04-dynamics-cpu-v1` · `geekdele/so101-phase04-dynamics-cpu/1` | Kaggle CPU, 기존 분할 | 적합 호출 인수 오류(`KeyError: slice`)로 종료. |
| `phase04-dynamics-cpu-v2` · `geekdele/so101-phase04-dynamics-cpu/2` | Kaggle CPU, 동일 분할, 과거 명령 0·1·4·8프레임, 최대 30스텝 | 완료. H=8의 Test RMSE 1스텝 0.00764, 30스텝 0.04620. H=0의 Test 30스텝 0.06409. 선형 후보 적합 2.061초, 최대 RSS 997.20 MiB. |
| `phase03-autoencoder-v2` · `geekdele/so101-phase03-autoencoder/2` | 웹 Draft 학습 후 저장 | CLI 상태는 `COMPLETE`였으나 파일 목록이 비어 있었다. Draft에 남은 출력을 v3에 보존했다. |
| `phase03-autoencoder-v3` · `geekdele/so101-phase03-autoencoder/3` | 웹 Draft T4 x2, DDP, AdamW, 시드 42, 최대 배치 8,192, 잠재 차원 2–5. 2026-12-13 22:15 KST 출력 포함 Quick Save | 4차원 비선형 AE 선택. 각 Rank 3,388회 갱신, 파라미터 일치. Test RMSE 비선형 0.175755, 선형 0.313289, PCA 0.312704, 5차원 PCA 0.121032. 선택 모델 학습 11.01초, GPU별 최고 할당 89.79 MiB, p95 0.3309ms. |
| `phase04-dynamics-check-v1` · `geekdele/so101-phase04-dynamics-check/1` | 2026-12-14 Kaggle CPU, PyTorch 2.11.0+cpu. 기존 H=8 Ridge의 Validation 재현, 초기값인 신경망 3종 × 이력 2종의 30스텝 출력 검사 | 통과. 1스텝 및 롤아웃 1~30스텝 MAE·RMSE 62개 최대 절대 차이 5.95×10⁻⁹. 여섯 구성 모두 32개 시작점에서 유한한 [32, 6] 출력. 학습과 Test 평가는 수행하지 않았다. |
| `phase04-dynamics-gpu-v1` · `geekdele/so101-phase04-dynamics-gpu/1` | 2026-12-14 비공개 T4 x2 웹 Draft용 코드 저장. CLI에서 `--no-run` 적용 | 원격 12개 셀이 준비한 소스와 일치. 저장 중 RUNNING 후 COMPLETE, 변환 로그만 확인. 학습 출력 없음. 저장 전후 GPU 잔여 29.49시간. 신경망 성능 미측정. |
| `phase04-dynamics-gpu-v2` · `geekdele/so101-phase04-dynamics-gpu/2` | 2026-12-14 웹 Draft T4 x2, 시드 42, 3개 모델 × H=0·8, Validation 30스텝 RMSE 선택 | 각 Rank의 파라미터 일치. Test 30스텝 MLP H=8 0.039541, LSTM H=8 0.044658, Transformer H=0 0.048562. MLP가 Ridge H=8보다 14.41% 낮았다. 그래프 생성 전 122.58초, MLP H=8 학습 13.20초, GPU p95 0.4786ms. |
| `phase04-dynamics-reload-v1` · `geekdele/so101-phase04-dynamics-reload/1` | 2026-12-14 Kaggle CPU, 저장 가중치 Validation 30스텝별 대조 | Transformer H=0에서 최대 RMSE 편차 1.233×10⁻⁵가 허용치 10⁻⁵를 넘어 AssertionError로 중단. |
| `phase04-dynamics-reload-v2` · `geekdele/so101-phase04-dynamics-reload/2` | 같은 허용치, 개별 통과 여부와 추가 진단, 437개 Validation 에피소드 5,000회 대응 부트스트랩 | MLP·LSTM 재현 통과. Transformer는 CPU 배치 분할과 float64에서도 기준 초과. MLP가 Ridge보다 오차가 낮은 에피소드는 전체 256개, 팔 42개, 그리퍼 331개. |
| `phase05-video-alignment-v1` · `geekdele/so101-phase05-video-alignment/1` | 2026-12-14 Kaggle CPU, FFprobe 6.1.1, AV1 640×480 30Hz, PTS 허용 오차 16.67ms 미만 | 43개 에피소드에서 28,974개 영상 쌍 검증. Train 23,289, Validation 2,982, Test 2,703. 카메라와 관절 시각의 최대 오차 0.001780ms. 296.82초, Python 부모 최고 RSS 374.56 MiB. |
| `phase05-visual-baselines-v1` · `geekdele/so101-phase05-visual-baselines/1` | 2026-12-14 Kaggle CPU, 5Hz 두 카메라 RGB 96×128, Train 3,895개·Validation 500개, 16×16 평균 패치 및 Ridge α=100 | 그리퍼 상태의 Validation RMSE는 평균 9.5823, 상단 7.9582, 손목 5.8154, 양쪽 5.6372. 175.93초, Python 부모 최고 RSS 701.27 MiB. 신경망 5개 구성의 출력 형상과 유한성 검사 통과. Test 미사용. |
| `phase05-visual-features-v1` · `geekdele/so101-phase05-visual-features/1` | 2026-12-14 비공개 웹 T4 x2 노트북, CPU 기준선과 같은 5Hz 입력. CNN 3개 뷰 조건, 양쪽 소형 ResNet과 ViT. | CLI `--no-run`으로 코드 저장. 원격 소스 9셀과 입력 확인, 변환 로그만 존재. GPU 잔여 29.41시간. 신경망 학습 미실행. |
| `phase05-visual-features-v2` | 2026-12-14 웹 Draft 학습 후 Quick Save | COMPLETE였으나 파일 목록과 CLI 소스 셀 출력이 비었다. 웹 Draft 출력을 재사용했다. |
| `phase05-visual-features-v3` | 같은 Draft의 출력 포함 Quick Save. T4 x2, 시드 42, AdamW 0.001, 조기 종료 4회, 5개 구성, 총 62 Epoch | Validation RMSE 양쪽 CNN 2.748810(5 Epoch), 손목 CNN 2.749406(4 Epoch), 상단 CNN 6.733721, ResNet 2.920189, ViT 5.613113. 그래프 생성 전 72.23초. 두 Rank 파라미터 일치. 가중치 5개는 Kaggle에 보존. |
| `phase05-validation-check-v1` | Kaggle CPU, 고정 Validation 5개 에피소드, 체크포인트별 RMSE와 민감도 | CNN·ResNet 재현. ViT는 최대 허용치 0.0001을 넘는 0.000196 차이. 양쪽 CNN의 상위 오차 25프레임이 제곱오차의 67.29%. 가장 긴 에피소드 제외 시 손목이 우세. 13.95초. |
| `phase05-visual-stability-v1` | 과적합 검증, 3개 시드 × 4조건, 12 Epoch 고정 | 비공개 노트북을 실행 없이 저장했다. 9개 셀과 연결을 대조했다. GPU 지표 미생성. |
| `phase05-visual-stability-v2` | T4 x2 DDP, 4조건 × 3시드 × 12 Epoch. Train과 Validation 동일 가중치로 측정 | 두 Rank 각 372회 갱신/실행. 양쪽 기본과 손목은 각각 시드 43만 후반 검증 악화. 기본의 3시드 후반 RMSE 3.4842, 손목 3.4064, 낮은 학습률 3.6740, Dropout 2.9849. |
| `phase05-gripper-test-v1` | Kaggle CPU, 사전 고정한 세 조건과 시드 43·44·45, 5Hz, Test 4개 에피소드 452쌍 | 체크포인트 9개 재현 통과. Test 평균 RMSE 기본 1.64695, 손목 1.80898, Dropout 1.73189. Dropout 이득 미재현(+5.16% 오차). 그래프 전 199.20초. |
| `phase05-vision-samples-v1` | Kaggle CPU, Train 34개에서 카메라별 5시점과 15프레임 클립. 중심 중복 제거 | 원본 크기 PNG 1,292장 전부 디코딩 확인. 340장 검토 대상, 정답 없음. 192.73초. |
| `phase05-yolo-check-v1` | Kaggle CPU, 모델과 PyPI 패키지만 연결한 입출력 검사 | Ultralytics 8.3.228과 YOLO11n-seg v1 확인. 검정 입력의 빈 상자 [0,4]와 마스크 없음 처리 확인. |
| `phase05-yolo-interface-v1` | Kaggle CPU, 인터넷 끔, 첫 Train 에피소드에서 19장 × 2개 뷰. 18.54초 | 후보 274개의 상자·마스크 대응 확인. 신뢰도 0.25에서 상단 5/5장, 손목 3/5장에 후보. 5프레임 이상 유지 상단 3/3개, 손목 0/12개. 독립 정답 없음. |
| `phase05-yolo-tracking-v1` | 비공개 T4 x2 노트북. Train 34개에 대한 추론 코드 저장 | `--no-run`으로 저장. 회수한 11개 셀과 입력 연결 검증. 출력 없음. 2026-12-14 17시대 KST 주간 GPU 잔여 29.22시간. |
| `phase05-yolo-tracking-v2` | 웹 Draft T4 x2, 동결 YOLO11n-seg, 카메라별 Train 646장 | 40.48초. 상단·손목 마스크 각각 5,744·2,664개, 5프레임 이상 ID 167/301·62/295개. p95 24.09·18.68ms. |
| `phase05-track-audit-v1` | CPU에서 마스크 면적·중심과 ID 연속성, 보정 메타데이터 점검 | 8,408개 대조 통과. 34쌍의 클립 평균 연결률 상단 93.73%, 손목 71.41%. 보정값 미확보. 그래프 전 14.26초. |
| `phase06-bc-baselines-v1` | CPU, 5Hz 공통 Train 3,827개, Validation 490개, 30Hz 상태 이력, Ridge λ=1 | Val RMSE 유지 0.164702, H0 0.162064, H1 0.080267, H4 0.073709, H8 0.072217. H8 조건부 채택. 그래프 전 6.13초. Test 미사용. |
| `phase06-bc-check-v1` | CPU, 저장한 선형 모델 재현과 Train 4개 시점으로 신경망 7개 점검 | 재현 RMSE 차이 4개 모두 0. 명령 출력 [4,6], YOLO 특징 [4,2,256]. 11.42초. 신경망 학습 전. |
| `phase06-bc-gpu-v1` | 웹 실행용 비공개 T4 x2, 7개 구성 × 3시드 | 실행 없이 저장. 12개 셀과 입력 4개, 공식 모델 버전 확인. 출력과 학습 지표 없음. |
| `phase06-bc-gpu-v2` | 웹 Draft, 두 T4 DDP, 7조건 × 3시드, 353 Epoch | Rank당 10,590회 갱신과 선택 모수 일치 확인. Val RMSE H8 MLP 0.067790, H8 + CNN 0.065586. 그래프 전 437.27초. |
| `phase06-bc-test-v1` | CPU 재현과 사전 고정 후보 Test 4개 에피소드 444시점 | 최대 재현 편차 3.46×10⁻⁹ 미만. H8 + CNN 0.067031로 H8 MLP 대비 4.80% 감소. 그리퍼 7.10% 개선, 팔 1.77% 악화. 175.62초. |
| `phase07-chunks-v1` | Kaggle CPU, 5Hz 시점에서 30Hz 명령 6개씩 평가, H8 Ridge | 검증 명령 2,922개. 한 명령 반복 0.164594, 시점별 예측 0.140812, K8·K16 동일 가중치 평균 0.154087·0.215353. 5.00초. |
| `phase07-act-check-v1` | Kaggle CPU, PyTorch 2.11.0+cpu, Train 4개 관측의 유효 길이 16·16·6·1 | 8개 구성의 출력 [4,K,6]과 정답 없는 추론 재현을 확인했다. 패딩 변경 시 손실 차이 최대 0. 13.34초. 가중치 갱신 없음. |
| `phase07-act-gpu-v1` | 2026-12-15 비공개 웹 Draft용 T4 x2, 8개 구성 × 3시드 | CLI `--no-run`으로 저장. 다시 받은 18개 셀과 입력 4개를 대조했다. 출력 없음. 저장 직후 GPU 잔여량 27.59/30시간, 13:35 KST 재조회 시 27.53시간. 배치는 비활성이고 Draft 상태는 미확인이다. 차이를 ACT 학습 비용으로 집계하지 않았다. |
| `phase07-act-gpu-v2` | 웹 Draft, 두 T4 DDP, 8조건 × 3시드, 294 epoch | 작업자당 8,820회 갱신과 24개 가중치 일치 확인. Validation RMSE K=8 CVAE 0.161551, 제거 0.140272, Ridge 0.140812. 그래프 전 540.60초. |
| `phase07-act-test-v1` | Kaggle CPU, 17개 Validation 재현 검사 후 고정된 4개 Test 시연의 444개 관측 및 2,655개 명령 평가 | 최대 편차 0.000002143 미만. RMSE는 CVAE 제거 ACT 0.134659, Ridge 0.137253, H8 + CNN 반복 0.146825. 최대 RSS 4,044.10MiB, 그래프 전 256.33초. |
| `phase08-diffusion-check-v1` | Kaggle CPU, 4개 Train 관측, 네 가지 구성 및 4·8·16회 복원, 6·12개 명령 적용 범위 | 11.02초. 입력한 잡음으로 역산한 최대 오차 4.47×10⁻⁷, 패딩 변경에 의한 손실 차이 0, 유한 기울기와 22,881개 명령의 시각 일치. 파라미터 갱신 없음. |
| `phase08-diffusion-gpu-v1` | 2026-12-15 비공개 웹 Draft용 T4 x2, 4개 모델 × 3개 시드, 공통 잡음 시드 803·804·805 | CLI `--no-run`으로 저장. 18개 셀과 입력 5개를 원격 저장본과 대조했다. 학습 전이다. |
| `phase08-diffusion-gpu-v2` | 2026-12-15 웹 Draft T4 x2, 4조건 × 3시드, 125 epoch | 각 장치에서 3,750회 갱신, 두 작업자의 가중치 일치 확인. history 8회 복원 Validation RMSE 0.205266, p95 17.583ms. 4회는 0.199095와 8.724ms. 전체 그래프 전 341.61초. |
| `phase08-activation-check-v1` | Kaggle CPU, 시드 43·44·45의 4가지 초기화 대조, Train 128개 기울기 및 SiLU 기존 가중치 재현 | 199,558개 모수의 시드별 초기 지문 일치. Validation 잡음별 점수 9개 최대 재현 편차 2.06×10⁻⁹ 미만. 14.12초. 학습과 Test 미실행. |
| `phase08-activation-gpu-v1` | 8c 비공개 T4 x2 웹 Draft, 잔차 블록 네 곳에 ReLU·GELU·Mish 각 3시드, SiLU 기존 3건 재사용 | 실행 없이 저장. 20개 셀과 7개 입력을 대조했다. 저장 시점 출력 없음, GPU 잔여량 27.21/30시간. |
| `phase08-activation-gpu-v2` | 2026-12-15 웹 Draft T4 x2, ReLU·GELU·Mish 각 3시드, SiLU 3건 재사용 | 새 학습 117 epoch, 작업자별 3,510회 갱신. GELU Validation RMSE 0.203784로 SiLU 0.205266보다 0.72% 감소했다. GELU p95 17.691ms. 그래프 전 135.23초. |
| `phase08-optimization-check-v1` | Kaggle CPU, 8c GELU 3개 가중치와 잡음 3개, 학습률 3개와 옵티마이저 3개의 2회 갱신 대조 | 검증 RMSE 9개 최대 재현 편차 4.61×10⁻⁹ 미만. 예제 벡터의 18회 갱신 모두 float64 수식과 차이 0. 25.86초. 모델 학습과 Test 미실행. |
| `phase08-optimization-gpu-v1` | 비공개 T4 x2 웹 Draft용. AdamW 학습률을 먼저 선택하고 Adam·RMSprop과 비교 | 실행 없이 저장하고 21개 셀과 입력 9개를 확인했다. 기존 3건 재사용, 12건 신규 학습 예정. 저장 당시 출력 없음. GPU 잔여량 27.15/30시간. |
| `phase08-optimization-gpu-v2` | 12월 15일 T4 x2, GELU, AdamW 학습률 3개와 선택 학습률의 세 옵티마이저, 12개 신규·3개 재사용 | 12월 17일 회수. AdamW 0.001의 Validation RMSE 0.200410, Adam 0.199891, RMSprop 0.204252. 신규 153 epoch, 각 T4 4,590회 갱신. 그래프 전 172.55초. |
| `phase09-full-joint-v1` | 2026-12-17 Kaggle CPU, Train 3,493개·1,974,306개 전 시점, 30Hz | Validation 250,168개에서 Hold 0.164720, Ridge H0 0.157631, H8 0.084735. H8은 178개 검증 작업 ID 모두에서 H0보다 개선했다. 20.30초, RSS 3,302.15 MiB. |
| `phase09-full-video-v1` | 같은 날 Kaggle CPU, 양쪽 카메라 Train 23,289쌍과 Validation 2,982쌍 디코딩 및 관절 대조 | 영상 대응 시점의 관절 전용 Validation RMSE는 Hold 0.162510, Ridge H0 0.160044, H8 0.069816이었다. 204.25초, RSS 2,462.34 MiB. |
| `phase09-full-check-v1` | 같은 날 Kaggle CPU, 시드 43의 기존 6개 가중치, 과거 5Hz 검증 490시점, 경계 기울기 검사 | 45.37초. 첫 명령 RMSE 최대 편차 1.653×10⁻⁶ 미만, 기울기 유한. 가중치 갱신과 Test 없음. |
| `phase09-full-gpu-v1` | 같은 날 비공개 T4 x2 노트북, 시드 43, 관절·영상 각각 BC·ACT·Diffusion Policy | 실행 없이 저장했다. 22개 셀과 7개 입력을 확인했다. 저장 직전 잔여량 26.35/30시간. 학습 결과와 실제 GPU 활용은 출력 회수 후 판단한다. |
| `phase09-full-gpu-v2/v3` | 2026-12-17 웹 Draft T4 x2, 30Hz 관절·영상 각각 BC·ACT·Diffusion, 시드 43 | 두 버전의 결과 화면 해시가 같아 1회로 집계했다. 78 epoch, 모든 유효 Train 시점 방문. 관절 Validation RMSE 0.062411·0.083931·0.099329, 영상 0.057646·0.063243·0.092996. 기록된 epoch 시간 합 약 1,580.7초. |
| `phase09-artifacts-v1` | v3 저장본을 비공개 Kaggle CPU에 마운트해 예상 파일명 검사 | 입력 파일 5개 중 가중치 6개와 원본 JSON 2개, 원래 이름의 그래프가 없었다. 별도로 렌더링 HTML과 표시용 PNG에서 출력 표·곡선을 복구했다. 원본 가중치가 필요한 Test·MuJoCo는 보류했다. |
| `phase09-diffusion-epochs-v1` | 영상 Diffusion 한 모델, 고정 14·30 epoch와 구간별 최저점 비교, 검증 초기 잡음 803 및 보조 804·805 | 22개 셀과 입력 2개를 확인했다. 비공개 T4 x2 노트북을 실행 없이 저장했다. 저장 직전 CLI 잔여 40.22/45시간. 추가 실험은 미측정. |
| `phase09-diffusion-epochs-v2` | 2026-12-17 웹 Draft T4 ×2, 30Hz 영상 23,289시점 전부, 학습 시드 43, 잡음 803 및 804·805 | 14→30 epoch에서 0.092990→0.079625로 14.37% 개선. 최저점 29에서 0.078030, 세 잡음 평균 0.078553, p95 20.34ms. 각 5,460회 갱신, 406.43초, 각 2,491.39 MiB. Kaggle에 체크포인트 23개 보존. |
| `phase09-diffusion-replay-v1` | 같은 날 Kaggle CPU, 14·29·30 epoch 재로드와 시연 경계 내 미래 8시점 검증 | 65.18초. 첫 명령 GPU 대비 최대 RMSE 차이 3.19×10⁻⁹ 미만. 29가 8시점 모두 최저. 0→7프레임에서 0.078030→0.275738. |
| `phase09-hybrid-pilot-v1` | 같은 날 Kaggle CPU, 5Hz 학습 BC 12 epoch와 전체 영상 Diffusion 29 epoch 동결, Validation 5개 시연 2,982시점, 혼합 비율 9개 | 76.46초. BC 70%와 Diffusion 30%가 803에서 0.062437로 초기 BC 0.065249 대비 4.31% 개선. 세 잡음 평균 0.062776. 전체 30Hz BC의 과거 0.057646보다 높음. |
| `phase09-bc-hybrid-v1` | 같은 날 전체 영상 BC만 시드 43으로 재학습하고 고정 Diffusion 29와 비교할 비공개 T4 ×2 노트북 | 실행 없이 저장. 26개 셀과 입력 5개 대조. CLI 잔여 39.87/45시간. 전체 BC와의 혼합 성능과 지연은 미측정. |
| `phase09-bc-hybrid-v2` | 2026-12-17 웹 Draft T4 ×2, 30Hz 영상 34개 학습 시연과 5개 검증 시연, 시드 43, BC 단독 재학습과 Diffusion 29 동결 | 12 epoch, 각 2,184회 갱신, 144.02초, 장당 2,488.78 MiB. BC 8 epoch 0.057666, 80 대 20 혼합 0.056731, Diffusion 0.078030. p95 각각 1.76·20.70·20.18ms. Test 미사용. |
| `phase09-hybrid-replay-v1` | 2026-12-17 Kaggle CPU, BC 8·Diffusion 29·혼합 80 대 20 고정, 검증 2,982시점과 2,977개 연속 쌍, 잡음 803·804·805 | 80.76초. 저장한 BC 두 파일의 모델 텐서 일치, 첫 명령 GPU 대비 최대 RMSE 차이 2.25×10⁻⁹ 미만. 세 잡음 평균 차분 RMSE는 BC 0.038545, 혼합 0.038939, Diffusion 0.075698. |
| `phase09-scene-check-v1` · `phase09-trajectory-v1` · `phase09-limits-v1` | 2026-12-17 Kaggle CPU, MuJoCo 3.3.7, Train 34·Validation 5 무부하 30Hz | 여섯 축 부호와 두 카메라 확인. 검증 0→4프레임 RMSE 3.045°→1.549°, 범위 변경 후 1.391°. 각각 20.36·32.24·30.70초. |
| `phase09-playback-v1` · `phase09-scenario-v1` · `phase09-reach-v1` | 첫 검증 시연 395프레임, 실제 카메라 8쌍, 도달 지점 18개 | 재생 RMSE 1.687°. 검은 테 안경이 통 안에 남았다. 높은 접근점에서 손목 경사를 허용했다. |
| `phase09-pick-v1`~`v3` · `phase09-fixed-v1` | 사각 통, 시드 11·23·37·53·71, IK 대기 및 파지점 변경 | 20개 중 안착 8→10→17, 전체 성공 0→0→3/5. 시드 11 명령을 고정하자 다른 네 배치에서 안착 0/16. |
| `phase09-roll-bc-v1` · `phase09-roll-diffusion-v1` | 같은 5개 초기 좌표, 원통형 통, 영상 정책별 48초 × 30Hz | BC·초기 ACT·Diffusion·혼합 각각 파지 0/20, 안착 0/20, 작업 0/5. 각 274.80·309.32·236.57·275.55초. |
| `phase09-interface-v1` · `phase09-onset-v1` | 실제 Train 204시점 명령 대조, BC 5개 배치 첫 90프레임 진단 | 최대 차이 0.0000153 이내. 과거 변위 0 입력으로 명령 제한 363→140/450. 범위 변경만으로 큰 움직임이 남았다. 각각 44.24·61.39초. |

[Phase 9c 실측과 실패 분석](reports/phase09_simulation.md)

[Phase 1 상세 보고서](reports/phase01_pca.md) · [실측 지표 JSON](results/phase01-pca-v1/pca_summary.json) · [재구성 CSV](results/phase01-pca-v1/reconstruction.csv)

[Phase 2 상세 보고서](reports/phase02_clustering.md) · [실측 지표 JSON](results/phase02-clustering-v1/clustering_summary.json)

[Phase 3 상세 보고서](reports/phase03_autoencoder.md) · [실측 지표 JSON](results/phase03-autoencoder-v3/autoencoder_summary.json) · [학습 곡선](figures/phase03/autoencoder_curves.png)

2026-12-14에 `kaggle kernels output geekdele/so101-phase03-autoencoder/3`에서 위 JSON과 PNG를 회수했다. 소스와 분할 SHA-256, 분할별 프레임 수, 선택 기준, Rank별 업데이트 및 관절별 지표를 대조했다. `phase03/autoencoder.pt`는 Kaggle v3에 있다. v1은 취소 이력이고 v2·v3은 같은 Draft의 저장 이력이다.

[Phase 4 보고서](reports/phase04_dynamics_model.md) · [CPU 지표](results/phase04-dynamics-cpu-v2/dynamics_summary.json) · [평가 코드 검증 결과](results/phase04-dynamics-check-v1/dynamics_check.json) · [웹 GPU 노트북](https://www.kaggle.com/code/geekdele/so101-phase04-dynamics-gpu/edit)

[Phase 4 GPU 결과](results/phase04-dynamics-gpu-v2/dynamics_gpu_summary.json) · [학습 곡선](figures/phase04/dynamics_learning.png) · [Test 롤아웃](figures/phase04/dynamics_test.png) · [체크포인트 검증](results/phase04-dynamics-reload-v2/reload_summary.json)

[Phase 5 보고서](reports/phase05_computer_vision.md) · [시각 정합성](results/phase05-video-alignment-v1/video_alignment.json) · [영상 정합성 그래프](figures/phase05/video_alignment.png)

[영상 회귀 지표](results/phase05-visual-baselines-v1/visual_baselines.json) · [기준선 그래프](figures/phase05/visual_baselines.png) · [신경망 형상 검사](results/phase05-visual-baselines-v1/visual_shapes.json) · [웹 GPU 노트북](https://www.kaggle.com/code/geekdele/so101-phase05-visual-features/edit)

[5c 최종 결과](results/phase05-visual-features-v3/visual_features.json) · [5c 학습 곡선](figures/phase05/visual_learning.png) · [에피소드별 진단](results/phase05-validation-check-v1/validation_check.json) · [검증 그래프](figures/phase05/validation_episodes.png) · [5d 웹 노트북](https://www.kaggle.com/code/geekdele/so101-phase05-visual-stability/edit)

[5d 지표](results/phase05-visual-stability-v2/stability.json) · [고정 구간 곡선](figures/phase05/stability.png) · [시드별 민감도](figures/phase05/validation_sensitivity.png) · [그리퍼 Test](results/phase05-gripper-test-v1/gripper_test.json) · [Test 그래프](figures/phase05/gripper_test.png)

[5e 표본 검증](results/phase05-vision-samples-v1/sample_summary.json) · [모델 확인](results/phase05-yolo-check-v1/model_check.json) · [실영상 점검](results/phase05-yolo-interface-v1/interface.json) · [5e 웹 노트북](https://www.kaggle.com/code/geekdele/so101-phase05-yolo-tracking/edit)

[5e GPU 지표](results/phase05-yolo-tracking-v2/candidates.json) · [검출 후보](figures/phase05/candidates.png) · [5f 점검](results/phase05-track-audit-v1/track_audit.json) · [추적 그래프](figures/phase05/track_audit.png)

[Phase 6 보고서](reports/phase06_behavior_cloning.md) · [선형 기준](results/phase06-bc-baselines-v1/bc_baselines.json) · [이력 그래프](figures/phase06/bc_baselines.png) · [모델 점검](results/phase06-bc-check-v1/bc_check.json) · [6b 웹 노트북](https://www.kaggle.com/code/geekdele/so101-phase06-bc-gpu/edit)

[6b GPU 지표](results/phase06-bc-gpu-v2/bc_gpu.json) · [학습 곡선](figures/phase06/bc_learning.png) · [6c Test 지표](results/phase06-bc-test-v1/bc_test.json) · [관절별 그래프](figures/phase06/bc_test.png)

[Phase 7 상세](reports/phase07_act.md) · [선형 청크 지표](results/phase07-chunks-v1/chunks.json) · [명령 시차 그래프](figures/phase07/chunks.png)

[ACT CPU 검사](results/phase07-act-check-v1/act_check.json) · [7b 학습 코드](research/phase07_act_gpu.py) · [7b 웹 노트북](https://www.kaggle.com/code/geekdele/so101-phase07-act-gpu/edit)

[7b GPU 지표](results/phase07-act-gpu-v2/act_gpu.json) · [진행 기록](results/phase07-act-gpu-v2/act_progress.json) · [ACT 학습 곡선](figures/phase07/act_learning.png)

[7c Test 결과](results/phase07-act-test-v1/act_test.json) · [시연과 명령 시점별 그래프](figures/phase07/act_test.png)

[Phase 8 상세](reports/phase08_diffusion_policy.md) · [8a CPU 검사](results/phase08-diffusion-check-v1/diffusion_check.json) · [8b 웹 노트북](https://www.kaggle.com/code/geekdele/so101-phase08-diffusion-gpu/edit)

[8b GPU 지표](results/phase08-diffusion-gpu-v2/diffusion_gpu.json) · [진행 기록](results/phase08-diffusion-gpu-v2/diffusion_progress.json) · [학습 곡선](figures/phase08/diffusion_learning.png)

[8c 활성함수 비교](reports/phase08_activation.md) · [CPU 실측과 기울기](results/phase08-activation-check-v1/activation_check.json) · [8c 웹 노트북](https://www.kaggle.com/code/geekdele/so101-phase08-activation-gpu/edit)

[8c GPU 지표](results/phase08-activation-gpu-v2/activation_gpu.json) · [진행 기록](results/phase08-activation-gpu-v2/activation_progress.json) · [활성함수별 학습 곡선](figures/phase08/activation_learning.png)

[8d 상세](reports/phase08_optimization.md) · [가중치와 갱신 수식 검사](results/phase08-optimization-check-v1/optimization_check.json) · [8d 웹 노트북](https://www.kaggle.com/code/geekdele/so101-phase08-optimization-gpu/edit)

[8d GPU 실측](results/phase08-optimization-gpu-v2/optimization_gpu.json) · [진행 기록](results/phase08-optimization-gpu-v2/optimization_progress.json) · [학습 곡선](figures/phase08/optimization_learning.png)

[9a·9b 전체 학습](reports/phase09_mujoco.md) · [관절 CPU](results/phase09-full-joint-v1/full_joint.json) · [영상 CPU](results/phase09-full-video-v1/full_video.json) · [가중치 대조](results/phase09-full-check-v1/full_check.json) · [GPU 웹 Draft](https://www.kaggle.com/code/geekdele/so101-phase09-full-gpu/edit)

[9b 지표 복구본](results/phase09-full-gpu-v3/rendered_metrics.json) · [학습 곡선](figures/phase09/full_learning.png) · [마운트 검사](results/phase09-artifacts-v1/artifacts.json) · [영상 기간 비교 코드](research/phase09_diffusion_epochs.py) · [14·30 epoch 노트북](https://www.kaggle.com/code/geekdele/so101-phase09-diffusion-epochs/edit)

[기간 비교 실측](results/phase09-diffusion-epochs-v2/epochs.json) · [30 epoch 곡선](figures/phase09/epochs.png) · [저장본 검증](results/phase09-diffusion-replay-v1/diffusion_replay.json) · [혼합 보고서](reports/phase09_hybrid.md) · [혼합 실측](results/phase09-hybrid-pilot-v1/hybrid_pilot.json) · [비율별 그래프](figures/phase09/hybrid_pilot.svg) · [영상 BC 복원과 혼합 GPU v1](https://www.kaggle.com/code/geekdele/so101-phase09-bc-hybrid/edit)

[전체 BC 혼합 GPU v2](https://www.kaggle.com/code/geekdele/so101-phase09-bc-hybrid/versions/2) · [BC 진행 기록](results/phase09-bc-hybrid-v2/bc_progress.json) · [혼합 지표](results/phase09-bc-hybrid-v2/hybrid.json) · [정책 구성](results/phase09-bc-hybrid-v2/policy.json) · [학습과 비율별 곡선](figures/phase09/hybrid.png)

[혼합 정책 CPU 재현 코드](research/phase09_hybrid_replay.py) · [시연별 차분 오차](results/phase09-hybrid-replay-v1/hybrid_replay.json) · [명령 변화 그래프](figures/phase09/hybrid_replay.png)

2026-12-14 로컬 보존 확인. 5e 소스 조회에서 출력 경로를 생략해 Kaggle CLI가 기존 로컬 노트북 파일에 썼다. Kaggle 원본 v1에서 복구하고 작업 전 SHA-256 `89c7e623deadd4648ffec837a9ef6020cefe67e91e32cb0157ebe53aba71e28c`와 일치함을 확인했다. 원격 원본과 분석본 v4에 변경은 없다. 후속 소스 조회는 별도 임시 경로에 격리했다.

## 기존 시뮬레이션 및 환경 검증

| 단계 | 실행 | 관측 결과 |
|---|---|---|
| Phase 0 로컬 | `phase0-smoke-001` | 통과. 시드 42, EGL front/wrist 각각 120×160×3, 24스텝, 시뮬레이션 시간 0.8초, 관절 움직임 및 정상 truncation 확인 |
| Phase 0-A | `geekdele/so101-robot-learning/1` | 기존 GPU Batch는 처음 `QUEUED`. 사용자가 웹에서 Interactive를 종료하고 취소한 뒤 Kaggle CLI가 `CANCEL_ACKNOWLEDGED`와 `Canceled by request.`를 반환함 |
| Phase 0-B | `geekdele/so101-data-manager/1` | 비공개 CPU Notebook 생성 완료. Kaggle Python 3.13의 `ensurepip` 오류로 데이터 다운로드 전에 종료 |
| Phase 0-B | `geekdele/so101-data-manager/2` | 베이스 pip의 `--python`으로 격리 환경에 설치하도록 수정. 19.299초에 CPU 게시 성공. 671,032,440바이트·12개 파일, Apache-2.0, LeRobot v3.0, 에피소드 200개, 프레임 61,339개 |
| Phase 0-B | `geekdele/so101-data-mount-check/1` | 인터넷 비활성화, 읽기 전용 CPU 마운트 통과. 전체 파일 해시 일치, 에피소드 0의 관절 상태·행동 로딩, front/wrist RGB 각각 480×640×3 디코딩. 7.242초. CPU 작업 전후 GPU 0.11h 사용·29.89h 잔여 |
| Phase 0-C | `geekdele/so101-robot-learning/2` | 두 T4와 EGL 관절·카메라 스모크 후 ACT import에서 이미지의 Transformers와 Hugging Face Hub 버전 충돌. 84.533초. GPU 사용 0.11→0.14h |
| Phase 0-C | `geekdele/so101-robot-learning/3` | Transformers 4.57.6, Tokenizers 0.22.2를 고정하고 Kaggle 시작 환경용 wrapt를 추가해 재시도 제출. 12분 25초 경과 시점에 `QUEUED`, GPU 0.14h 사용·29.86h 잔여. 버전 모니터링 중 |
| Phase 0-D | 100스텝 및 새 GPU 세션 복원 | Phase 0-C 통과 후 실행 대기 |

데이터 원본은 `lerobot/so101_sim_blue_cube@13510780bd0bd55b45d10dc6a14f0fb22d9e243f`입니다. 검증된 게시 버전 2의 매니페스트 SHA-256은 `1d6f850d59d6b461762de5da6449d560522fd19176a21411f97ba44629a448a7`입니다. Kaggle 파일 목록의 크기 필드가 실제 아티팩트 크기와 다르게 표시되어, 소형 파일명 허용 목록과 파일 크기 제한을 적용하고 다운로드한 JSON과 출처를 별도로 검증합니다.

원격 설정·버전·승인 근거·재시도 내역은 `experiments/<run_id>/` 영수증에, 검증 결과 및 자원 사용량은 `results/<run_id>/report.json`에 기록합니다. 주간 GPU 초기화는 Kaggle이 반환한 시각을 사용합니다. Phase 0 검증용 실행에서 얻은 지표는 정책 성능 평가에 사용하지 않습니다.

<!-- kaggle-run-index -->
## 수집된 Kaggle 실행

| 실행 ID | Kaggle 버전 | 상태 | 런타임(초) | GPU 할당량 차이(h) | 실패 원인 |
|---|---|---|---:|---:|---|
| data-so101-blue-cube-13510780bd-01 | geekdele/so101-data-manager/1 | ERROR | 0.095 | — | python-environment:ensurepip |
| data-so101-blue-cube-13510780bd-02 | geekdele/so101-data-manager/2 | COMPLETE | 19.299 | — | — |
| mount-so101-blue-cube-13510780bd-01 | geekdele/so101-data-mount-check/1 | COMPLETE | 7.242 | — | — |
| phase0-smoke-001 | geekdele/so101-robot-learning/2 | ERROR | 84.533 | 0.03 | python-import-conflict:huggingface_hub.ResolvedRevision |

## 2026-12-17 · Phase 9c MuJoCo rosbag2

[상세 보고서와 산출물](reports/phase09_telemetry.md) · Kaggle CPU `phase09-bag-bc/1`, `bag-act/1`, `bag-diffusion/1`, `bag-hybrid/2`에서 원본 명령을 보존하고 총 20개 MCAP을 작성했다. 혼합 v1은 같은 이름의 입력 두 개 때문에 중단됐다. 해시로 선택한 v2로 복구했다. 28,800시점의 재계산 명령 최대 차이 4.49×10⁻⁷rad. `phase09-bag-report/1`에서 시드별로 CSV 6개와 영상 2개를 내보냈다.

## 2026-12-17 · Phase 9c · 동역학, 초기 자세와 관절 이력

[실행 조건·코드·그래프·회수 내역](reports/phase09_response.md) · 기존 영상 Train 34개, Validation 5개, Test 미사용. 모든 폐루프는 같은 시드 11·23·37·53·71, 30Hz와 600Hz 물리를 사용했다. 재학습 없이 기존 가중치를 사용했다.

| 실험 | 범위와 실제 결과 |
|---|---|
| phase09-response-v1, match-v1 | Kaggle CPU 111.01초와 42.20초. 팔 지연 3과 kv 4배에서 시연 대비 속도 RMSE 0.2234 → 0.1163rad/s. 그리퍼 힘 제한만 2배로 바꾸면 추적 시차 6 → 4 |
| phase09-initial-v1, poses-v1, history-v1 | Kaggle CPU 20 + 100 + 75회 각 3초. 39개 모두 0·8번 동시 사용 조건을 통과하지 못했다. 유효 구간 실제 이력과 시작 이력만 제거한 조건의 팔 RMS 6.554°와 6.395° |
| phase09-ablation-ab/c/d/e/f/g 각 v1 | Kaggle CPU, 조건별 5개 배치 × 48초. A는 기존 폐루프의 저장 명령 검증. E의 H8 P99 초과 35/7,200, F의 손 충돌 43/7,200. 모두 파지 0/20 |
| phase09-pulse-v1 | 로컬 CPU. 100회 × 4구간에서 첫 팔 목표를 절반으로 줄이면 다음 목표 RMS 1.883° → 1.174°. 별도 40회 × 90시점 이력 제거 대조. [개입별 결과](results/phase09-pulse-v1/pulse.csv) |
| phase09-pulse-v1의 F·J | 로컬 CPU. 각 5개 배치 × 48초, 153.25초와 149.31초. J에서 닫힘이 모두 앞당겨지고 손 충돌 43 → 212프레임, 양쪽 모두 파지 0/20 |

poses는 첫 CPU 동시 실행 상한 거절 뒤 빈 슬롯에서 정상 완료됐다. feedback 두 번과 ablation-j 한 번은 Kaggle 제출 단계에서 429로 거절됐다. 사용자 요청으로 후속 실험만 로컬 CPU에서 진행했다. 로컬 EGL 초기화 실패 뒤 OSMesa로 복구했다. [기존 센서 집계](results/phase09-response-v1/approach.csv) · [보정별 센서 집계](results/phase09-response-v1/approach_servo.csv)

## 2026-12-17 · Phase 9c · 팔 명령 지연과 BC 진동

- [phase09-spectrum-v1](results/phase09-spectrum-v1/per_run.csv)에서 기존 48초 BC 녹화 40개와 Validation 시연 5개의 응답을 30Hz로 재분석했다. 지연만 추가한 G는 6.02~6.08Hz, 감쇠도 키운 F는 6.02~6.04Hz였다. F의 가속도 RMS는 38.81rad/s², 손과 통·탁자 접촉 전후를 제외하면 38.86rad/s²였다. [12초 구간](results/phase09-spectrum-v1/windows.csv) · [그림](figures/phase09/spectrum.png)
- [phase09-delay-mask-v1](https://www.kaggle.com/code/geekdele/so101-phase09-delay-mask/versions/1)은 Kaggle CPU에서 BC 팔 과거 변위 40개만 0으로 둔 A·C·G·F × 5배치 × 300명령으로 총 188.40초가 걸렸다. G는 5/5회 6Hz, F는 5/5회 7.5Hz였다. F의 5Hz 이상 속도 RMS는 같은 길이의 대조군보다 89.3% 낮았다. 10초 진단의 파지 판정은 생략했다. [저장값](results/phase09-delay-mask-v1/) · [분석과 재현](reports/phase09_spectrum.md)

## 2026-12-17 · Phase 9c · 하한 진입 전 짝별 재분석

[phase09-prelimit-v1](https://www.kaggle.com/code/geekdele/so101-phase09-prelimit/versions/1) · Kaggle CPU 15.97초. 기존 BC 8 epoch 센서 기록 20쌍을 대조했다. 하한 전 가속도 RMS는 A 27.40 → 2.65, C 21.95 → 1.96rad/s²였다. 최초 팔 명령 제한 영향 전 공통 0.167초에서도 각각 90.6%, 90.9% 줄었다. 지연 조건의 범위 제한 후 현재 목표와 전달 목표가 90° 넘게 엇갈린 비율은 G 88.0%, F 83.4%였다. [상세 보고서](reports/phase09_prelimit.md) · [구간별 수치](results/phase09-prelimit-v1/paired.csv) · [방향 집계](results/phase09-prelimit-v1/direction.csv) · [그래프](figures/phase09/prelimit.png)

## 2026-12-17 · Phase 9c · 손목 하강 원인과 큐브 접근 검증

- [wrist-probe v1과 wrist-input v1](reports/phase09_wrist.md) · Kaggle CPU 111.72초와 84.20초. 팔 이력 제거 후 손목 하향 목표 2,825/3,000. 4초 내 어깨 하한 진입은 기준 10/10, 손목 목표 유지 3/10, 손목 입력 고정 4/10, 팔꿈치 입력 고정 0/10이었다. 팔꿈치 입력 고정 6회는 팔꿈치가 약 −96.8°로 끝났다.
- [hover v1과 v2](reports/phase09_hover.md) · Kaggle CPU 34.31초와 68.30초. 기존 네 정책은 20회 중 같은 물체 위에 세 프레임 연속 머문 사례가 없었다. 열린 집게 정지 기준선 v1에서 검출 23/30, 동작 2/30, 당시 거리 판정 통과 0/30이었다. v2 새 배치에서 단독 큐브 30/30 정지, 부재 30회 및 가림 15회 접근 명령 0회였다. 다른 물체만 있는 10회는 보류로 분류했다.

## 2026-12-18 · phase09-perception-v1 · Kaggle CPU

[실행 버전·조건·재현](reports/phase09_perception.md) · [학습·검출·허가·정지 그래프](figures/phase09/perception.png) · [결정](DECISIONS.md)

| 실행 | 사전 조건과 결과 |
|---|---|
| detection-scenes v1 | 독립 geom ID 상자와 상단 RGB. [640/128/240 분할](results/phase09-perception-v1/scenes.json), 기존 75장과 중복 검사 |
| grid-yolo v1 | 시드 91517, 24 epoch, Validation으로 23 epoch와 0.60/0.90 고정. [전체 검출](results/phase09-perception-v1/detection.json), [조건별](results/phase09-perception-v1/strata.csv), [학습 곡선](results/phase09-perception-v1/learning.csv). 일반 장면 클래스별 P·R·AP50 ≥0.90 통과 |
| localization v1 | [실패 기록](results/phase09-perception-v1/permission_v1.csv). 단독·동반·새 거리 21·21·20/30으로 각각 27회 미달, 원통 2회 오허가. 동작 중단 |
| localization v2 | [새 240장](results/phase09-perception-v1/permission_v2.csv). 30·27·30/30, 위험 0/150. 허용한 큐브·통 p95 5.48·5.63mm로 10·20mm 기준 통과 |
| detect-reach v1 | [105시도](results/phase09-perception-v1/approach.csv). 단독 29/30, 음성 접근 0/45, 통 동반 30/30. 정지 전에 6015 보류 |
| detection-audit v1 | [동작 재생 없이 궤적 검산](results/phase09-perception-v1/audit.json). 59회 5,310프레임 일치. 단독 1회 저신뢰와 독립 허가 시험의 가시성 보류 3회 확인 |
## 2026-12-18 · phase09-multi-v1

[상세 보고서](reports/phase09_multi.md) · [11개 비공개 Kaggle CPU 저장 버전·출력](reports/phase09_multi_files.md) · [결과](results/phase09-multi-v1/) · [판정](DECISIONS.md). 모두 v1이다. GPU 실행과 기존 정책 재학습은 없었다.

| 실행 | 측정과 실패 |
|---|---|
| inventory | 4,367개 관절 시연 중 상단 43, 손목 45, 정합 43. 59,096장 디코딩과 표본 262장 육안 판독을 분리했다. |
| four-props → catalog → domain | 기존 4종·통 2종에서 RGB·HSV·깊이가 0.85 기준을 넘었다. 24개 모델 렌더 확인. 기본 학습·검증·평가 510/102/204장, 별도 164장이다. |
| region-test | 기본 Test에서 RGB·HSV·깊이 macro F1 .888/.903/1.000. 깊이 XY RMSE 1.184mm, 미지 오인 6/48. |
| multi-grid | 경량/전이 F1 .094/.123, CPU 순전파와 복원 p95 6.94/15.70ms. 과거 큐브 0/180 회귀로 양쪽 모두 제어에서 제외했다. |
| target-selection · color-selection | 각각 같은 요청 260개. 깊이 점수 단독 오허가 16/134, 추가 마스크·형상 검사 후 0/134. 정상 선택 100/102. RGB·HSV 정상 83·88, 격자와 전이 1·7건 성공. |
| multi-reach | 단독 112/190, 보류 55. 복수 큐브 9/10과 케이스 7/10. 출발 155회, 13,950개 제어 시점. |
| multi-audit | 미학습 형상만 평가하면 깊이 36/48, 가림 9/34. HOME 대조 155회 중 31회가 2mm 초과 이동. 복수 실패 4건은 대조군에서도 같은 주변 물체 이동이 관측됐다. |
| id-reach | 같은 색 두 큐브와 통에서 10회 900시점, 좌우 각각 5/5 성공. 최초 두 접근 시험과 합쳐 출발 165회에서 오접근과 로봇 접촉은 0건이다. |
## 2026-12-18 · phase09-stability-v1

[실험 계약과 측정](reports/phase09_stability.md) · [Kaggle 비공개 CPU v1 6개](reports/phase09_stability_files.md) · [저장 결과](results/phase09-stability-v1/). GPU 사용 없음. 실험 시작 시 Kaggle CLI 표시 GPU 잔여 39.37/45시간, 프로젝트 자체의 주간 30시간 예산은 유지했다.

| 저장본 | 조건과 결과 |
|---|---|
| stability | 과거 20건 재현. 간격·비틀림·구름 계수 5개 조건이 모두 새 검증 0/20이었다. 첫 후보 없음. |
| support | 다중 접촉, 시간상수, 구름 저항의 6조건. 검증에서 multi_roll 고정 후 새 Test 40/40. 기본 0/40. |
| clearance | 같은 거부 37건에 관절 계산 2개와 높이 기준 3개. k-NN 통과 0·0·33건, 수치 IK 4·3·19건. |
| stable-reach | 검증 20배치 × 4조건에서 기존 경유점 유지와 상단 목표 k-NN 고정. 단독 Test 100쌍, 146회 출발, 접촉과 오접근 0회. 병은 13/20으로 탈락했다. |
| observe-cost | 같은 장면 102쌍에서 색 렌더 생략 시 관측 p95 59.3% 감소. 두 경우 모두 33.33ms 안에 완료된 관측 없음. |
| pitch | 새 검증 10장면 × 4조건 뒤 20쌍에서 0.16→0.44rad, 병 정지 12→18회. 펜 가림 보류 4건 모두 실제 가시 픽셀 손실 0개. |

## 2026-12-18 · phase09-servo-v1

[상세 조건](reports/phase09_servo.md) · [비공개 Kaggle CPU 실행과 산출물](reports/phase09_servo_files.md)

| 실행 | 측정과 실패 |
|---|---|
| Reobserve v1 | 9g의 20개 정적 판정과 출발 18개 위치 오차 재현. 12개 새 배치의 이동 관측 192개에서 HOME 0, 현재 자세 26개 수락. 펜 보류 4건 정면 확인. |
| 신규 제출 실패 | depth-track 저장 요청이 두 번 HTTP 429로 거절됐다. 실행 이력이 없는 것을 확인하고 Reobserve 버전으로 이어갔다. |
| Reobserve v2 | 시드 1110000번대 30개 중 27개 출발. 상단+정면 검증 6~24프레임에서 171/189, 이동 후 54/54. 두 큐브는 25/42였다. |
| Reobserve v3 Validation | C/D × 5·10Hz × 6배치. 주파수별 정밀 정지 10/12, 비동기 명령 슬롯 누락 22·29개로 5Hz 고정. |
| Reobserve v3 Test | 68개 배치 × A~D, 252회 출발, 22,680명령, 접촉·오접근 0건. 기존 정지 성공 63·54·46·46회, 5mm 성공 48·54·45·45회. 가림 보류와 소실 복구를 별도 집계했다. |

## 2026-12-18 · phase09-pregrasp-v1

[버전·설정·코드·파일 색인](reports/phase09_pregrasp_files.md) · [채택 기록](DECISIONS.md). 비공개 reobserve CPU 버전 4~17, 인터넷·GPU 끔, 기존 깊이 분류기와 YOLO 가중치 보존. 모든 지표는 Kaggle 측정값과 그 재집계다. 로컬은 소스·테스트·분석·그래프와 문서만 관리했다.

|버전|실험과 분할|결과|
|---|---|---|
|4|A 존재 24 검증·64 시험, FK 22개 설정|63/64, 오허가 0, 열린 간격 39.45mm|
|5|B 고정 후처리, 새 배치·형상·미지·겹침 162장|전이 F1 .110→.249, 미지 오인 3→21/24|
|6|C 회전 34 검증·85 시험|270개 중 125개 상단 IK, 승인 36/85|
|7·8|D 이름 분리 오류로 v7 중단, v8 재실행 56배치×3|방법당 34/40 독립 시험. 안경 거부 4건 중 2건 실제 가림 0px|
|9|E 9조건·독립 시험 27장면, 30Hz 정지 벤치|ID 319/378, 5·10Hz 관측 누락 0·2|
|10|A/D 2시점, 검증 8배치·시험 20배치|안경 1→5/5, 우회 정적 3/5·도중 1/5|
|11·12|F 첫 통합 8조건, 정면 색 교차 확인|피드백 0/24. v12는 정상 0/3으로 Test 전 중단|
|13·14|F 같은 시점 색, 21쌍 및 6개 진단|피드백 0/21, 30프레임에 비활성 병이 등장|
|15|B 소형 CPU 분류기와 ViT 확률 결합|깊이 671/671·결합 665/671, 미지 오인 6→1/48|
|16|F 비활성 물체 격리 전후, 새 21쌍 별도|기존 피드백 0→17/21, 신규 고정 6·피드백 13/21, 오접근·충돌 0|
|17|E 시계열 예측 Train 32·Val 8·Test 16시드|300ms XY 유지 7.308·Transformer 3.438·결합 3.209mm, 방향 단독 우세|

시각화 코드 초판의 인자명 충돌은 입력 파일명과 물체 필터명을 분리해 해결했다. 비활성 물체가 영향을 줄 수 있는 기존 결과는 소급 변경하지 않는다.

## 2026-12-18 · Phase 9i 정적 큐브, phase09-contact-v1

[실험 상세](reports/phase09_contact.md) · [버전별 소스와 결과](reports/phase09_contact_files.md) · [채택 근거](DECISIONS.md)

- Kaggle 비공개 CPU, MuJoCo 3.3.7, 30Hz×20 적분, GPU 사용 없음. 시작 전 CLI quota는 GPU 5.63/45시간 사용, 39.37시간 잔여로 표시됐다. 사용자 계획상의 예산 30시간은 별도다. 원본 영상·가중치 변경이나 학습 없음.
- [v1](results/phase09-contact-v1/rejected_v1_ik_levels.csv)은 회전축과 피치 축 합산 오류, 초기 물체가 남은 오류로 기각. [v2](results/phase09-contact-v1/ik_levels.csv)는 54/54 IK, 14mm에서 2건 간섭. [개구](results/phase09-contact-v1/aperture.csv) 49조건 접촉 0.
- [v3](results/phase09-contact-v1/v3_contact.csv) 4배치에서 고정 폐쇄 3건 경로 거부, 1건 출발 보류. [v4](results/phase09-contact-v1/v4_contact.csv)는 68mm 재인식, 접촉 반응을 고려한 대리 상자, 6배치 중 5개 폐쇄. 고정 팔 3방식은 각 0/6 통과, 중심 보정과 적응형은 각 5/6 통과.
- [v5 Validation](results/phase09-contact-v1/v5_contact.csv) 시드 2301000~2301005. 같은 6배치, 7방식, 빈 대조 35개. 양쪽 접촉 35건, 빈 대조 35건을 구분했다. gentle과 centered의 밀림 중앙값 6.70mm와 0.96mm로 팔 보정의 효과를 분리했다. adaptive를 우선 후보로 고정했다.
- [v6 독립 Test](results/phase09-contact-v1/contact.csv) 2311000~2311015, 7개 방법을 동일 16개 배치에 적용했다. 적응형은 14/16 통과, 1건 초기 장면 보류, 1건 정면 재추정 불일치. [빈 대조](results/phase09-contact-v1/empty.csv)와 실행한 폐쇄 각각 100건을 구분했다. 비교 영상은 2311000의 [재생 오차 0m](results/phase09-contact-v1/replay.json). 이후 인양·유지·운반은 실행하지 않았다.

## 2026-12-18 · Phase 9j · phase09-lift-v1

[상세](reports/phase09_lift.md) · [비공개 실행과 전체 파일](reports/phase09_lift_files.md) · [분할별 건수](results/phase09-lift-v1/summary.csv)

- 시작 전 9i v6 COMPLETE 확인. CLI 할당량 GPU 39.37/45시간 잔여. 새 비공개 CPU 전용 노트북을 순차 실행했다. GPU·TPU·인터넷·새 학습 없음. 9i를 포함해 다른 작업을 재제출하지 않았다.
- [v1](https://www.kaggle.com/code/geekdele/so101-phase09-cube-lift/versions/1) Validation 2401000~2401004. 상승 A·B 5/5, 유지 A 5/5, B 4/5. 2401000의 B가 초기 재접촉을 낙하와 같은 명칭으로 출력했다. [원본](results/phase09-lift-v1/v1_validation_trials.csv)을 보존했다.
- [v2](https://www.kaggle.com/code/geekdele/so101-phase09-cube-lift/versions/2) 130회. 재접촉과 5mm 하락을 분리하고 기존 합격 조건을 재검증했다. 같은 10행의 판정 변화 0. 9i 회귀 2311000~2311015 각 14/16 접촉, 14/16 상승, A 13/16·B 12/16 유지. 강건성 2421000~2421003 각 7조건에서 저마찰 0.025는 일측 경보 4/4 중단.
- 신규 시험 2411000~2411029 각 30배치. A·B 모두 허가 26, 상승 26, 유지 24. 폐쇄 품질 포함 A 22, B 23. 오접근·비의도적 충돌·과부하 0. 영상은 시드 2411000, 2421000에서 각각 150프레임 복호화, 저장한 높이·TCP·슬립·양패드 힘 재현 최대 차이 0. [제출·저장 소스와 출력 검증](results/phase09-lift-v1/versions.json).

## 2026-12-18 · phase09-path-v1 · 정적 큐브 운반 전 검증

[상세](reports/phase09_path.md) · [버전과 파일](reports/phase09_path_files.md) · [통계](results/phase09-path-v1/statistics.csv)

- v1 9j 회귀 30/30 시드 일치, 전 단계 23/30. 검증 및 실패 진단 8쌍의 상승 A~E 비교에서 재접촉 3·2·1·1·0. v3 신규 2521000~29에서 A 18/30, E 20/30. 미끄러짐 경보는 지연이 남는다.
- v2 최초 목적지 배치 6개 중 5건 초기 간섭 거부. v4 배치 변경 후 7/8 유지 및 재관측. v5 검증 2541000~02에서 2건 경로 진입. 독립 장면 직행 충돌·양방향 우회 비교 112프레임 디코딩 확인.
- v6 신규 2551000~29에서 원형·사각 각 15개, 25건 경로 진입. E 상승 이후 높이 경유 B의 전체 통과 24/30. 초기 밀림 초과 1건과 인식 보류 5건 포함. 추가 3개 출발 상태 × 9조건에서 D 11/27. 별도 10배치 × 8관측의 금지 조건에서 허가 오류 1/60. 시뮬레이터 외부 실험 및 주 장면 운반은 하지 않았다.
- v7 별도 검증 4개와 독립 20개 배치에서 정상·가림 구분은 두 방식이 같았다. v8은 2551007 회귀와 2571000~11의 13각도 대조다. [실루엣 감소](results/phase09-path-v1/boundary.csv) 136개 관측의 오허가 49→2, 정상 관측 20개는 모두 통과했다. 신규 2건은 각각 1픽셀 가림이다. 9l 실행 없이 종료했다.
- v7의 추가 광선 검사는 독립 정상 20/20·가림 보류 40/40, 유지 후 확인 6/6이었다. v8 경계에서 보류하지 못한 독립 시드는 2571004와 2571006이다.

## 2026-12-18 · Phase 9l / phase09-place-v1

비공개 Kaggle CPU에서 4a9eee9를 보존하고 [새 Notebook](https://www.kaggle.com/code/geekdele/so101-phase09-cube-place)을 실행했다. 가중치 학습·GPU 사용 없음. [실행 해시](results/phase09-place-v1/versions.json)와 [상세 보고서](reports/phase09_place.md)에 조건을 남겼다.

|버전|실험과 실측값|
|---|---|
|1~3|4건 중 상공 도착 3. v2 하중 초과와 링크 보류, v3 원형 성공과 사각 지지 미확인|
|4|Validation 네 배치에 다섯 조건. 고정 하강 0, A 3, B 4, C 2, RRT 경로와 B 개방 3건 성공|
|5|독립 2611000~29. 안착 19/30, 엄격 17/30. 장면 보류 4, IK 실패 2, 후퇴 시 패드 접촉 5|
|6|기존 9k 승인 25/25, 선행 포함 24/30 회귀. 정지 48장 중 공중 4장 오판, 회전 관측 16장과 스위치 대조 별도|
|7|재현 10건. 물리 비교 영상 4개, 729프레임 시연과 정답 분리. 재접촉 5건 모두 왼쪽 패드|
|8|추가 깊이 단면 시험 96장. 공중 오판 80→32, 1.5mm 이하 잔여 오판. 주 시험에 반영하지 않음|

[버전별 출력·그래프·테스트 색인](reports/phase09_place_files.md)

## 2026-12-18 · phase09-place-stability-v1

[상세 연구](reports/phase09_place_stability.md) · [비공개 실행본과 파일 색인](reports/phase09_place_stability_files.md) · [소스·출력 검증](results/phase09-place-stability-v1/versions.json)

- 비공개 Kaggle CPU 본 실험 v1은 2611000~29를 재실행해 물리 19, 엄격 17과 종료 원인을 재현했다. v2는 기존 실패 5와 검증 2701000~07 중 개방 7건의 여섯 경로를 비교했다. C·D·E는 모두 12/12, 피치 고정 B는 0/12였다.
- v3은 센서 2711000~07, 시점 2712000~05와 과거 보류, 저마찰 2713000~05 및 과거 IK 실패를 분리 진단했다. v4 채점 배열 초기화, v5 함수 인자 불일치로 중단해 두 실행을 제외했다. v6은 과거 실패 11건과 검증 8건에서 D 통합을 확인했다. 검증 상면 중앙값 27.93mm, 허용 편차 0.25mm를 고정했다.
- v7은 새 2721000~29에서 각각 연속 실행했다. 물리 A 13→D 30, 엄격 12→27이다. 새 D에서 재접촉·낙하·비의도적 충돌은 각 0건이었다. 감사 v1은 기존 성공 19건 유지, 신규 2731000~07 센서 128건과 2611001 시연·비교 영상의 정합성을 확인했다. 센서 판정 FP 0/80과 FN 32/48을 함께 기록한다.

## 2026-12-18 · phase09-fsm-v1

[가설·방법·결과](reports/phase09_fsm.md) · [실행 버전별 파일](reports/phase09_fsm_files.md) · [재현 정보](results/phase09-fsm-v1/versions.json)

기준 64e4dcd, 비공개 Kaggle CPU, 기존 카메라와 모의 센서, 원형·사각 통, 30Hz와 20단계 적분을 유지했다. 두 노트북에서 GPU·TPU·인터넷을 사용하지 않았다. 학습과 가중치 변경은 없었다.

|실험|분할과 비교|실제 결과|
|---|---|---|
|9m-a|2721000~29 [순차와 FSM](results/phase09-fsm-v1/comparison.csv)|각 452,140개 명령과 자세·속도 해시 일치. 물리 30/30, 엄격 27/30. 벽시계 중앙값 23.150→26.028초|
|9m-b|2802000에서 오류 20가지 개발, 2821000~01에서 [독립 40회](results/phase09-fsm-v1/fault.csv)|복구 가능군 13/14 복구. 접근 재확인 실패 1건. 차단군 26/26 정지. 주입한 시간 초과 2건 포함. 오류 시험은 HOME 전 종료|
|9m-c|2801000~05 [개발](results/phase09-fsm-v1/validation.csv)|정면 확인 보류 1건. 안착 5건 모두 두 복귀 계획 통과, 경유 복귀 5/5|
|9m-c 복수|2831000~05 [위치 대조](results/phase09-fsm-v1/tracks.csv)와 [점유](results/phase09-fsm-v1/repeat.csv)|두 트랙과 접근 계획 통과 0/6, 0/6, 5/6. 기존 하중 6/6 거부. 실제 두 번째 작업 미실행|
|9m-d|2811000~29 [독립 30건](results/phase09-fsm-v1/test.csv)|최초 24/30, 재관측 포함 29/30, 엄격 28/30. 출발 보류 2811024, 밀림 초과 2811000. 복귀 29/29, 충돌·낙하·후퇴 재접촉 0건|
|9m-d 시연|2801000 [프레임·명령 검산](results/phase09-fsm-v1/media.json)|정상 851, 복구 811, 보류 188, 운반 중단 309프레임. MP4 3개 전 프레임 디코딩|

Control v1 파지 결과 필드와 v4 초기화 순서, 본 v4 XML 읽기와 v6 시각 단위 오류를 기록했다. Control v2는 원본 모듈 복원 후 v3로 대체했다. 실패 버전과 중간 결과는 보존하고 작업 성공률 분모에서 인프라 실패를 제외했다.

## 2026-12-18 · phase09-compare-v1

[전체 보고서](reports/phase09_compare.md) · [비공개 실행별 입력·출력](reports/phase09_compare_files.md) · [기록 지문](results/phase09-compare-v1/runs.json)

1. 개발 2930000~03에서 초기 지문을 처음 명령 기록 전으로 옮기고 누락된 Diffusion 입력을 연결했다. [교정](results/phase09-compare-v1/initial_audit.csv) 이후 초기 상태 일치 4/4, 중단 전 감시·기본 영상/출력 일치 115쌍. 2930002의 고전 제어 출발 보류를 포함했다.
2. 독립 2941000~29의 [고전 제어](results/phase09-compare-v1/classic_test.csv) 첫 완료 25/30, 재시도 포함 30/30, 엄격 30/30. [동결 정책](results/phase09-compare-v1/frozen_test.csv) 3종과 감시 여부 2조건에서 각각 0/30이었다. 종료까지 859쌍의 입력·출력이 일치했다. 감시 후 BC는 명령 한계 30건, ACT는 명령 한계 26건과 실제 관절 한계 4건, Diffusion은 자기 접촉 30건으로 끝났다.
3. [오프라인 후퇴](results/phase09-compare-v1/shadow_metrics.csv)에서 3개 전문가 이력 324시점의 6축 RMSE는 BC 1.850°, ACT 1.409°, Diffusion 1.464°, 현재각 0.171°다. 실제 후퇴 완료와 안전성은 측정하지 않았다.
4. 별도 합성 시연을 수집했다. [A](results/phase09-compare-v1/expert_train_a.csv)와 [B](results/phase09-compare-v1/expert_train_b.csv) 117회 중 108개만 엄격 통과했다. 50개 42,653프레임과 100개 85,285프레임, 공통 Validation 13개 11,053프레임에서 [분할](results/phase09-compare-v1/splits.json)과 모델 입출력 검사를 통과했다. 현재각 유지 기준선은 전체 검증 0.009573rad, 팔 목표가 크게 바뀐 3,364시점에서 0.016007rad다. 새 학습 결과는 없다.
5. [비공개 GPU 코드 v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-gpu/versions/1)은 T4 두 장을 사용하는 사용자 Draft용으로 `--no-run` 저장했다. 입력 네 개는 Train A·B, Validation, CPU 분할 확인 출력이다. 제출 전과 저장 후 CLI의 GPU 잔여 표시는 39.37/45시간이었다. 실제 두 장 할당·사용과 저장된 학습 결과는 미확인이다.

## 2026-12-18 · Phase 9n 합성 학습과 후퇴 진단

[상세 결과](reports/phase09_scale.md) · [입력과 저장본](results/phase09-scale-v1/runs.json) · [파일별 위치](reports/phase09_scale_files.md)

| 실행 | 분할과 설정 | 측정 결과 |
|---|---|---|
| Scale GPU v2 | 비공개 사용자 저장본 T4 ×2, 엄격 성공 Train 50·100, 공통 Validation 13개, 초기화 시드 43, 모델별 14 epoch | [첫 목표 오차](results/phase09-scale-v1/offline.csv)가 BC 0.0253→0.0221°, ACT 0.0899→0.0563°, Diffusion 0.1004→0.0684°. 여섯 학습 루프 합 2,288초 |
| Scale Roll Check v1 | 2920000, 24시점, 6개 가중치, 유지·보간 | [최대 입력 경로 차이](results/phase09-scale-v1/check_trials.csv) 2.54×10⁻⁷rad. 12조건의 첫 400개 적분 감시 결과 일치 |
| Scale Classic v1 | 2951000~2951029, 원형과 사각 각 15건, 제한 900프레임 | [완료 및 엄격 기준](results/phase09-scale-v1/scale_classic.csv) 29/30. 2951006·2951026은 재시도, 2951029는 명령 없이 중단 |
| Scale Shadow v1 | 별도 개발 4건 중 후퇴 3건 × 108시점, 2930002 보류 포함 | [운동 한도](results/phase09-scale-v1/scale_shadow.csv) 통과는 BC 두 조건과 ACT 100에서 각각 3/3, 나머지 각각 0/3. 전문가 입력을 사용한 후퇴 진단으로 물리 재실행은 제외 |
| Scale Roll 여섯 v1 | 신규 30개 × 3정책 × 시연 수 2조건 × 유지·보간 2조건 | [실제 360회와 추가 감시 구간](results/phase09-scale-v1/summary.csv). 양쪽 접촉과 전체 완료 모두 조건별 0/30. 접촉 경보 225→35, 과부하 13→13 |
| Scale Display v1 | 첫 배치 2951000, FSM과 시연 100개 보간 모델 세 종류 | [표시 좌표](figures/phase09/scale/replay.json.gz) 및 [다시 기록한 정책 점수](results/phase09-scale-v1/display_check.csv). 원래 Test와 초기화, 실제 적분 수와 종료 일치 |
| 9o 1단계 | Ubuntu MuJoCo 창 자동 검사, 고전·세 정책 | [4개 기록 대조](results/phase09-scale-v1/viewer.json). 종료 시 오류 수정 후 정상. 초기 ACT 접촉 불일치 발견 |
| Scale Alarm v1 | 2951000, ACT·BC 각 1회 재현, 적분 전후 및 6자리 반올림 대조 | [대조 결과](results/phase09-scale-v1/alarm.json)에서 ACT 작업대 접촉은 네 조건 모두 발생. 로컬 XML 재로딩 후 적분 직후의 표시 좌표 간격 −0.0140063mm 일치 |
| 9o 배치 준비 | 저장된 9c 네 정책 × 5배치 | [검사](tests/test_phase09_scale.py)에서 원래 좌표·방향 일치. 신규 평가와 반복 작업 미실행 |

## 2026-12-18 · 9n 입력 진단과 9p CPU 비교

[관측 변경과 동일 상태 인계](reports/phase09_act_probe.md) · [9p 보고서](reports/phase09_goal.md) · [실행본·원본·지표](reports/phase09_act_probe_files.md)

- `phase09-act-probe-v1`은 기존 배치 관측 252쌍, ACT 개입 60건, 동일 상태 6축 인계 36건과 폐쇄축 18건을 진단했다. 상단 또는 폐쇄 직전 6축 인계는 0/36 완료였다. 집게만 넘기면 15/18이다.
- `phase09-goal-v1`은 첫 3초 114건, 5축 운반 24건, 단계별 전문가 후보 18/6/6, 3입력 개발 18건, 잔차 6쌍이다. 새 배치 2963000~11에서 FSM·BC·ACT의 완료 12·7·12건, 2964000~11에서 이력만의 인양 준비 11건, 목표 BC 12건이다. 후자 통합 완료는 FSM 12건, 목표 BC 7건이다. 실제 후보·성공 분모와 사후 분석은 보고서에 구분했다.
- 비공개 CPU, 새 GPU 학습 없음. 9o 미사용 평가와 구분한다. 센서 추가 및 정지한 시뮬레이션의 연산 지연을 포함하므로 실기 성능과 동일시하지 않는다.

[사후 진단](results/phase09-goal-v1/shape.csv)은 2964000~2964011에서 통 모양 교차 12회, 원래 실패 재현 5회다. 모양 변경 전후 완료 여부와 중단 원인이 12쌍 모두 동일했다. 독립 시험 7/12를 유지한다.

## 2026-12-18 · Phase 9p 후속 · phase09-goal-contact-v1

[보고서](reports/phase09_goal_contact.md) · [비공개 Kaggle 실행 및 파일](reports/phase09_goal_contact_files.md). goal-height v1은 기존 12쌍의 시작 지문과 종료 판정을 재현했다. goal-split v1의 하강 또는 폐쇄 한 구간만 위임한 시험은 각각 완료 12/12다. goal-inputs v1의 잘못된 실행 분기를 명령 검사로 차단하고 v2에서 수정했다. goal-history v1은 관절 변위만 Train 평균으로 고정해 12/12 엄격 통과했다. goal-size v1은 5개 크기 × 6개 기존 배치 × 2개 방식의 물리 시험과 영상만 바꾼 60건을 구분했다. 학습과 신규 독립 평가 없이 진행한 사후 대조다.

## 2026-12-18 · 9p 제어 분담 재생

[비공개 Kaggle CPU](https://www.kaggle.com/code/geekdele/so101-phase09-goal-viewer/versions/1)에서 7개 제어 방식에 두 배치씩 저장했다. 2963000의 FSM과 BC·ACT 집게 제어는 840구간 후 각각 안착·HOME을 완료했다. 2964001의 Goal BC는 576구간 후 지지 실패, 과거 변위 평균을 쓰면 865구간 후 완료했다. [재생 전용 결과표](results/phase09-goal-viewer-v1/view_check.csv)의 14건은 기존 배치다.

## 2026-12-19 · phase09-range-v1

- [Kaggle 버전과 재현 방법](reports/phase09_range_files.md). 비공개 CPU에서 positions v1 130건, paired1·paired2 v1 각 120건을 완료했다. [실험별 결과](results/phase09-range-v1/trials.csv) 370건과 [전이](results/phase09-range-v1/events.csv) 5,408건을 대조했다. 이 중 365건은 작업 평가, 5건은 네 물체 출발 전 진단이다. 명령을 낸 작업은 190건이다. 무명령 정지는 평가에 남겼다.
- [9o](reports/phase09_range.md)의 A~D 최초 24/9/1/1건, 최종 29/10/1/1건, 엄격 29/8/1/1건이다. [과거 5쌍](reports/phase09_range_legacy.md)에서 단독 53은 물리 안착과 최종 자세만 통과했다. 네 물체 관측은 전부 보류했다.
- [9p](reports/phase09_range_hybrid.md)의 기존 범위 FSM·ACT·Goal·평균 이력 완료는 29/28/24/29건, 넓은 범위는 모두 0건이다. [range-context v1](results/phase09-range-v1/context.json)은 두 Goal 정책의 120개 기존 시행에서 단계 입력 124건을 다시 대조했다. 물리 시행을 추가하지 않았다.
- 저장본 4개와 제출본의 셀 소스를 대조했다. [실행 환경 및 해시](results/phase09-range-v1/runs.json), [노트북 정보](results/phase09-range-v1/notebooks.json), [측정 기준](reports/phase09_range.md)을 남긴다. 새 GPU 실행·재학습·평가 후 설정 변경은 없다.

## 2026-12-19 · 9q-a~c · 목적지 관측

[비공개 CPU v1](https://www.kaggle.com/code/geekdele/so101-phase09-active-view/versions/1)에서 이전 FSM 90개, 신규 90개, 경계 48개, 부재·점유 각 12개를 여섯 관측 조건으로 비교했다. [1,512행](results/phase09-active-v1/views.csv)에서 같은 자세 1회 재관측은 코드를 바꾸지 못했다. 새 표본 HOME 48/90, 로봇 숨김 90/90, 베이스 −1.4rad 74/90, +1.4rad 49/90이다. 각 조건에서 거짓 허가 0/24다. [해석과 정적 자세 한계](reports/phase09_active.md).

## 2026-12-19 · 9r-a · 동결 정책 출처

[실물](https://www.kaggle.com/code/geekdele/so101-phase09-withdraw-shadow/versions/1)과 [합성](https://www.kaggle.com/code/geekdele/so101-phase09-scale-shadow/versions/1) 후퇴 대조의 기존 CPU 출력에서 시드별 현재 자세 유지 RMSE, 후퇴 진입과 길이를 맞췄다. 2930002는 대상 미확정으로 진입하지 않았다. 나머지 세 건·324시점의 [합산 RMSE](results/phase09-source-audit-v1/withdrawal_summary.csv)에서 합성 50→100개 증가는 BC +12.4%, ACT −49.6%, Diffusion −42.4%였다. [출처·평가 한계](reports/phase09_source_audit.md).

신규 [source-audit v1](https://www.kaggle.com/code/geekdele/so101-phase09-source-audit/versions/1)은 SaveKernel HTTP 429 응답으로 초기 제출이 보류됐다. 저장본과 중복 작업이 없음을 확인하고 간격을 둔 뒤 기존 CLI 인증을 갱신해 비공개 CPU에 제출했다. 최초 저장 버전 v1에서 100개 셀이 일치하고 [시연별 오차](results/phase09-source-audit-v1/episode_errors.csv)와 [검증 정보](results/phase09-source-audit-v1/source_audit.json)를 확인했다. Validation 13개·11,053시점에서 자세 유지 RMSE 0.5485°, 실물 BC/ACT/Diffusion 2.0079°/1.7666°/1.3604°, 합성 100개 0.0221°/0.0564°/0.0684°였다. 명령 실행과 신규 학습은 없었다.

## 2026-12-19 · 9q-c~e / 9r-b · 비공개 CPU

| 저장 버전 | 대상과 방법 | 결과 |
|---|---|---|
| sight-dev v1 | 개발 관측 비용 6×10, 통합 예비 9×5, 관측 행렬 43×5 | 양방향 3/6 복구, 음성 각 0/30 초기 승인. 일부 경로 비교 표지 오류로 v1 경로 통계 제외 |
| v2 | 개발 38건, 그중 8개 인양 상태에서 5개 계획 | RRT 64와 192 모두 5/8, 회전 후 운반한 3131016·3131018은 `lower_link` |
| v3 | 개발 15건, 외곽 분리 재검사 추가 | 해당 2개 모두 Strict 완료 |
| v4 | 신규 120×5, 기존 5×5, 53 연장 5 | 넓은 A/B/C/D/E 완료 13/13/9/9/12건(각 90), 좁은 28/28/13/13/13건(각 30). 30초 결과 고정 |
| v5 | 사후 개발 12건 인양, 36개 경로만 검사 | 장애물 입력이 상단이면 12/12, −170 mm이면 0/12. 통합 시험 수치에 미포함 |
| domain v2 | 실물·합성 동결 정책 각 3개, 정합 Validation 5개 및 합성 13개 | 실물 ACT의 비폐쇄 구간 오판 10227/10468. 물체 제거 시 405/484에서 현재보다 닫힘 방향 예측 |

[실행별 CSV·재생·검증](reports/phase09_sight_files.md) · [통합 보고서](reports/phase09_sight.md) · [행동 진단](reports/phase09_domain_probe.md). 신규 커널 저장 중 HTTP 429를 확인하고 중복 실행 없이 9q 실험별 버전으로 관리했다. 9r-b가 기존 9d의 이름을 재사용하여 v2로 저장됐다. 이전 v1과 소스는 보존했고 재현용 신규 이름을 분리했다.

## 2026-12-19 · 9q-e 후속·9q-f·9q-g

[버전·경로·실패 이력](reports/phase09_payload_files.md) · [측정 폴더](results/phase09-payload-v1/) · [총괄](reports/phase09_payload.md)

- `payload-id` v1은 프로젝트의 MuJoCo 준비 전 모듈을 가져오다가 실패했다. 분할 함수를 호출하는 시점으로 import를 옮겨 `payload-pixels` v1에서 12개 인양 상태와 시점 36개를 검사했다. −170 mm에서 상자 13개, 594픽셀 모두 파지 큐브였다.
- `payload-link` v1은 과거 거부 4장면의 36개 대안을, `payload-guard`와 `payload-safety` v1은 6·9개 원상태에서 정상 및 12개 변형을 검사했다. 독립 대조에서 세 시점 잔여 점유 방식은 정상 9/9, 위험 통과 0/108, 보이는 외부 점 삭제 0/7,877이었다. 위험 대조는 실행 명령을 보내지 않았다.
- `payload-expert` v1에서 144회 중 28·5·9개 시연을 채택했다. `payload-ridge` v1의 80개 설정에서 기존 17개와 신규 28개를 합친 잔차 선형 모델을 Validation으로 선택했다. 별도 예측 18구간 평균 명령 RMSE 0.00990°다.
- `payload-preview`는 신규 노트북 HTTP 429 제한으로 버전이 생기지 않았다. 추가 생성 요청을 멈추고 사용자 승인에 따라 이 연구의 `payload-pixels` v1만 보존한 채 v2에 통합 실행을 저장했다. 비공개 CPU 전용이며 GPU 잔여 시간은 CLI로 확인되지 않았다. GPU 요청과 새로운 GPU 학습은 없었다.
- `payload-pixels` v2는 개발 18×8과 링크 4×3, 독립 120×7, 회귀 10×7을 실행했다. [소스와 자격 동결](results/phase09-payload-v1/runs.json) · [시드별 득실](results/phase09-payload-v1/pairs.csv). A~G의 독립 완료는 순서대로 41, 26, 22, 40, 38, 32, 37건이다. 원래 분포명 대신 합산용 그룹으로 짝을 조회하던 보고서 집계 오류를 시드·정책 키로 고쳤다. 실험을 다시 실행하지 않았다.
- Ubuntu MuJoCo 3.3.7에서 저장 궤적 910개의 끝 자세를 확인했다. 전체 자동 테스트 259개가 통과했다. 3172023에서 B와 C의 운반 결정 전 저장 궤적 일치도 검사했다.

## 2026-12-19 · 9o, 9r 및 Phase 10 병행

[버전·파일·경로](reports/phase10_files.md) · [명령과 로그 검증](reports/phase10_reproduce.md) · [비교 조건](reports/phase10_protocol.md)

기준 3df8713의 사후 분석은 120개 장면 × 7개 제어기다. [원본 검산](research/phase10_regression.json)에서 기존 완료 41/120, 다중 시점 40/120, 잔차 BC 37/120, 합집합 47/120을 확인했다. 과거 장면은 학습에 추가하지 않았다. 아래 표의 개발·시험·회귀를 합쳐 하나의 성공률로 해석하지 않는다.

|비공개 Kaggle CPU 실행|자료와 결과|
|---|---|
|[09-fleet v1~4](reports/phase09_fleet.md)|240건 개발, 30건 재비교, 단독 510·다중 선택 210·과거 5·두 물체 선행 20, 진단 11건. 직육면체 25/30, 큐브 21/30, 원통 5/30 완료. 네 물체 지정 100/120, 접근 계획 78/120. 두 물체 3203105에서 오른쪽 패드와 목표의 조기 접촉 5.438 N.|
|[09-adapt-pilot v1~2](reports/phase09_adapt.md)|6축 예측 3개 모델 × 8조건, 5개 시연 집게 위임과 실물 초기화·혼합 분리, BC 시연 5·10·17·30·50·100개 × 3개 학습 시드. v2에서 10h 집게 대조도 실행. 개발 BC 0/8로 신규 평가 미진입.|
|[09-adapt-pilot v3~4](reports/phase09_adapt_matched.md)|v3의 5개 조건이 기존 궤적과 완전히 일치하지 않아 주 시험 보류. 버전을 보존하고 v4 재현 후보를 별도 표시. 같은 좁은 24개에서 미세조정 5개 14, 혼합 5개 18, 미세조정 17개 20, 고전 20건 완료.|
|[10-observation v1~2](reports/phase10_environment.md)|36회 병렬 측정. 관측 80·24·40개에서 물리 행동별 측정 432·136·220회. PPO 7조건 × 3시드 × 1,152회 선택. [시험 결과](reports/phase10_ppo.md)는 확인 25/40, 한 번이라도 확인할 수 있던 장면 28/40.|
|[10-residual v1~2](reports/phase10_residual.md)|v1 144회 학습, 24회 검증, 48회 외란 시험. 일부 오류 미노출로 신규 시험은 E·G만 24회 진행. [v2](reports/phase10_residual_verify.md) 재현 및 96회 외란 시험에서 정지 30/30, 복구 11/15로 E·R 동률.|
|[10-reference v1~2](reports/phase10_generalization.md)|v1 개발 5종 × 8, 신규 600, 회귀 40회. v2 개발 24회와 과거 공통 실패에만 추가한 대조 219회. 규칙 U와 K가 같은 두 장면을 완료.|
|[10-observation v3](reports/phase10_motion.md)|24개 학습용 장면에서 운반 전 14개 도달, 경로 검사 56회. 개발 24회, 신규 P·K·T 360회, 이전 배치 164회. 기존 시드 53에서 운반이 25프레임 단축돼 K가 29.23초에 복귀.|
|[09-adapt-gpu v1](reports/phase09_adapt_efficiency.md)|동일 연산 예산 시연 수 비교용 T4 두 장 코드 저장만 수행. 예상 35~60분. GPU 미실행 상태로 시간 및 성적 미측정.|
|[10-residual v3](reports/phase10_residual_sac.md)|PPO 144궤적과 승인 지문을 보존한 뒤 SAC 72회 학습, 6회 검증. 같은 입력·보상, 각 방법 120회 결정에서 유지 성공 57/60 대 59/60. 검증은 둘 다 4/6 완료했다.|
|[09-adapt-pilot v5](reports/phase09_adapt_matched.md)|훈련 시드 47·53을 각각 추가해 개발 60회. 기존 시드 43을 포함하면 6개 장면의 3시드 성적은 실물 초기화 후 합성 5개 4·5·5, 5개 혼합과 17개 미세조정은 각각 5·5·5. 무작위 초기화는 모두 0. 별도 Test는 43만 평가했다.|
|[10-observation v4](reports/phase10_reinforcement_learning.md)|개발 40회, 잔차와 고정 보정 24회, 동결한 O·Q·J·L·R의 독립 600회, O·Q의 회귀 148회. 예상 45~60분, 마지막 로그 47분 29초.|
|[10h 합동 분석](reports/phase10_reinforcement_learning.md)|같은 신규 120개 × 15종, 별도 기존 배치 회귀 571회. A 38건, P 35건, Q·K 각 39건, G·R 각 35건 완료. [CPU 18개 버전](results/phase10-control-v1/kaggle_costs.csv)의 로그 기준 시간 합계 304.62분은 병렬 구간을 중복 포함한다. 자동 테스트 333개 통과. Ubuntu MuJoCo에서 통합 3,097개와 물체별 59개의 마지막 자세를 대조했다.|

## 2026-12-19 · 9r-e GPU 제출 확인

[adapt-check v1](reports/phase09_adapt_efficiency.md#gpu-확인-결과)에서 Diffusion 두 초기화 각각 800회, T4 두 장에서 51,200행씩 처리하고 두 저장본을 검증했다. 실행 로그 258.18초, [Validation RMSE](results/phase09-adapt-v1/gpu_pair.json) 0.2101°와 0.1108°다. 이전 40개 조건은 이번 실행에 포함하지 않았다. 목차와 진행 표시를 넣은 [40개용 별도 v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-progress/versions/1)은 미실행이다.

## 2026-12-19 · 9r-d/e 사용자 저장본 후속 평가

[상세 연구](reports/phase09_adapt_grid.md) · [실행 버전 및 출력 경로](reports/phase09_adapt_grid_files.md)

|비공개 실행|범위와 결과|
|---|---|
|adapt-progress v2|T4 두 장, 실행 코드 1,849.43초. 40개 가중치와 40개 곡선, 80개 작업자 기록 대조. 검증 시점 11,053개|
|adapt-dose v1|CPU, 3302000~3302005 × 23. 138회 중 대상 미확인 23회, 충돌 경보 1회. 고전 제어 외 7개 조건만 통과|
|adapt-exam-a·b·c 각 v1|CPU, 3304000~3304029 × 8. 240회, 10,150개 집게 명령. 고전 23/30, Diffusion 전이 20/30, 무작위 14/30, ACT 전이 12/30, BC 전이 1~10/30. 위험 사건 0회|

시드별 분할과 가중치를 동결했다. 개발에서 평가 조건을 고른 후 독립 결과를 사용해 설정을 변경하지 않았다. GPU 재학습과 실기 실행은 없었다.

## 2026-12-19 · 9r-f 및 10i~l

| 실행과 상세 자료 | 검증 조건 | 확인 결과 |
|---|---|---|
| [9r-f 신규 전문가 및 sampler](reports/phase09_extend.md) | 48개 위치·방향 배치, 별도 Validation 13개 중 폐쇄 등 686시점 | 15개 완료, Strict 시연 14개 중 재시도·관측 이동 4개. 원본 수집 마지막 버전 표기 중 import 실패. 동결 모델 40조건에서 DDIM 4회는 8회보다 빠르나 폐루프 도입 보류 |
| [10i 잔차 제어](reports/phase10_jaw.md) | 36개 부분 훈련, 42개 정상 검증과 8개 오류 | 전이 모델 단독·PPO·SAC 각 5/6, 일반 모델 세 조건 각 2/6, 오류 8/8 정지 |
| [10j 선택기](reports/phase10_choice.md) | 18개 훈련 및 6개 검증 배치마다 3가지 선택을 모두 실행 | 검증 E 4/6, PPO 3개 학습 시드마다 4/6, 합집합 4/6 |
| [10k 경로](reports/phase10_routes.md) | 신규 6개와 원래 사각 통 실패 6개, 두 형상·두 제어기 총 48회 | 사각에서 하강 예측이 거부된 8개 모두 대안 실패. v1 인자 누락을 보존하고 v2로 검증 |
| [10l 기본 5종](reports/phase10_hybrid.md) | 독립 120개에 600회, 집게 외 다섯 축 유지 | A 41, D 41, E 40, 일반 22, 전이 29, 사후 합집합 43 |
| [10l 선택기](results/phase10-hybrid-v1/selector_trials.csv) | 개발 6개 × 3개 방법, 독립 120회 | 전이 Diffusion 11번, BC 13번, 고전 38번, 선택 전 보류 58번이다. 완료 39건으로 E에서 새 성공 0건, 손실 1건이었다. |

기본 600회와 선택기 120회는 같은 120개 배치다. [제출 이력](results/phase10-hybrid-v1/submissions.json)에 HTTP 429 거절과 실제 생성한 저장 버전을 구분했다. [GPU 9r-f](reports/phase09_extend_gpu.md)와 [GPU 10k](reports/phase10_routes_diffusion.md)의 v1은 모두 코드만 보관했다. [전체 위치와 재현](reports/phase10_hybrid_files.md)을 참고한다.

Ubuntu에서 30 Hz 저장 궤적 1,184개의 마지막 큐브·통 위치를 MuJoCo 3.3.7로 검증했다. 9r-e 240개, 10i 86개, 10j 72개, 10k 48개, 10l 개발 18개와 독립 720개다. [자동 검증](tests/test_phase10_hybrid.py) 중 최초 전체 비교에서 Python의 튜플과 JSON 배열 차이로 한 건이 실패했다. 평가 명세를 같은 직렬화 형식으로 대조해 기존 시험 포함 385개를 통과했다. 9r-e와 10k가 공유하는 6개 사각 통 회귀만 명시적으로 대조하며 다른 시드·장면 중복 검사는 유지한다.

## 2026-12-19 · 9r-g 입력 연결과 전수 학습 준비

- [비공개 영상 1 v1](https://www.kaggle.com/code/geekdele/so101-phase09-real-media-01/versions/1)에서 기존 표의 4,367개 에피소드와 지시 1,081종을 확인했다. 양쪽 파일이 존재한 43개 28,974시점, 손목만 있던 2개 1,148시점, 둘 다 없던 4,322개 2,435,821시점이다. [원본](https://huggingface.co/datasets/5hadytru/so101_bench_real/tree/4ab389c6f485606b44f48c01a6ab7db1906d1feb)의 290개 MP4 중 기존 3개를 보존했다. 신규 69개 총 14,811,647,365바이트의 해시와 `/kaggle/working/real_media/media_01.json`을 확인했다. 잔여 218개는 연결된 입력을 우선 사용하고 필요할 때만 원본에서 읽는다.
- 영상 2 묶음과 Diffusion 코드 저장 요청은 HTTP 429로 거절됐다. 기존 작업에 덮어쓰지 않았다. `python3 research/phase09_real_notebook.py diffusion`으로 `experiments/so101-phase09-real4367-diffusion-v1/`에 만든 비공개 T4 × 2용 노트북은 목차의 학습 진행률에서 처리량·ETA·GPU·저장 지점을 표시한다. `act`, `bc`도 같은 방식이다. 최신 세션 체크포인트를 Add Input으로 다시 연결한다.
- 30 Hz 이력 8개와 현재 상태를 합친 54차원 입력, 두 RGB 영상과 지시별 임베딩을 사용한다. 학습 전용 전수 자료에서 정규화한다. BC는 현재 한 명령, ACT·Diffusion은 미래 8시점까지의 유효한 명령을 현재 관절 기준으로 학습한다. 에피소드 경계 밖의 타깃은 가린다. 전체 프레임 수에 대한 실제 학습 완료는 `/kaggle/working/real_diffusion/coverage.csv`, `progress.json`과 마지막 가중치 재로딩 확인 후 판단한다. 기존 독립 평가 표본도 사용하므로 이전 평가 절차에 연결하지 않는다. 실제 GPU 학습은 미확인이다.

### 9r-g · 학습 전 영상 시간 구간 오류와 로컬 수정본 v2

2026-12-19 사용자가 실행한 기존 Diffusion 초안에서 두 T4 작업자가 첫 업데이트 전에 같은 관절 시작 행 215562에서 멈췄다. 상단 `file-014.mp4`의 시작은 7302프레임으로 앞 구간의 끝과 일치했고, 메타데이터 구간은 243.400~284.167초로 30 Hz 기준 1223프레임이었다. 관절 기록 680프레임과 달랐다. 어느 쪽이 실제 영상의 시작·끝인지 확정할 수 없어 해당 구간의 RGB를 잘라 맞추지 않는다.

[입력 처리](research/phase09_real_stream.py)에서 구간별 길이·겹침과 디코딩 시각을 검사한다. 일치하지 않는 카메라 구간은 제외하고 독립적으로 정합한 다른 카메라와 정상 관절·행동 기록을 유지한다. 두 시점이 개별 검사를 통과해도 상호 차이가 반 프레임 이상이면 둘 다 제외한다. 파일 해시와 관절 행 검사 실패는 여전히 중단한다. [두 GPU 작업자](research/phase09_real_train.py)가 같은 마스크를 사용하며 `alignment.json`, `coverage.csv`, `progress.json`과 체크포인트에 제외 근거와 실제 사용량을 나눠 보존한다.

[입력 회귀 검사](tests/test_phase09_real_alignment.py)에서 문제 구간 재현, 겹침, 관절 유지, 프레임 부족과 시각 불일치, 노트북 내장 소스, 합성 AV1 디코딩 6건이 통과했다. 이 과정에서 NumPy 정수로 쓴 메모리맵 헤더가 다시 열리지 않는 오류를 발견해 기본 정수로 변환했다. [비공개 CPU 확인](research/phase09_real_input_check.py)은 저장 요청이 HTTP 429로 거절돼 실데이터 전체에서의 제외 건수와 실제 훈련은 미확인이다. `python3 research/phase09_real_notebook.py diffusion`은 이전 로컬 파일과 다른 `experiments/so101-phase09-real4367-diffusion-v2/`에 생성한다.

2026-12-19 17:14 KST에 기존 사용자 초안을 보존하고 로컬 수정본 v2를 [새 비공개 Diffusion 노트북의 v1](https://www.kaggle.com/code/geekdele/so101-phase09-real4367-diffusion/versions/1)으로 저장했다. [편집 화면](https://www.kaggle.com/code/geekdele/so101-phase09-real4367-diffusion/edit)에서 사용자가 직접 실행한다. `--no-run`으로 저장 후 모든 셀과 입력 두 개, T4 × 2 설정을 대조했다. 저장 시 출력 파일은 없었다. 실행 후 `/kaggle/working/real_diffusion/`에서 학습과 영상 사용량을 확인한다.

### 2026-12-19 · 9r-g Diffusion · Step 2,913에서 재개

[Quick Save v2](https://www.kaggle.com/code/geekdele/so101-phase09-real4367-diffusion/versions/2)의 `/kaggle/working/real_diffusion/`에 `real4367_diffusion_resume.pt`, [progress.json](results/phase09-real4367-resume-v1/progress.json), `coverage.csv`, `alignment.json`이 있다. [Kaggle CPU v1](https://www.kaggle.com/code/geekdele/so101-phase09-real4367-next/versions/1)에서 [읽기 전용 검사](research/phase09_resume_cache.py)로 가중치를 엄격히 로드하고 AdamW의 상태 73개와 스텝을 대조했다. [검사 결과](results/phase09-real4367-resume-v1/resume_audit.json)는 `/kaggle/working/resume_audit.json`에 남겼다. 첫 에폭의 블록 85개, 1,004개 에피소드, 733,728프레임이 끝났다. 양쪽 영상 732,282프레임, 한쪽 766프레임, 관절 전용 680프레임이다. 합계 손실 114205.92488507787을 처리 프레임 수로 나눈 평균은 0.155652다. 사용자 화면의 0.122627은 마지막 블록 평균이다. LR 0.0005, AMP 배율 2048, 두 작업자의 CPU·CUDA 난수 상태와 원본 소스 해시를 확인했다.

이전 실행은 rank 0이 영상을 준비할 때 rank 1이 NCCL 브로드캐스트에서 기다릴 수 있었다. 표시된 순간 사용률과 753초 정체만으로 원인을 특정할 수 없다. 재개 지점 이후 기존 입력에 없던 영상 218개 중 첫 12개(2,378,882,826바이트)를 `/kaggle/working/real_media/media_02.json`과 함께 CPU v1에 저장했다. [입력 작업자](research/phase09_resume_feed.py)가 SHA-256을 검증하고 두 시점의 디코딩 및 후속 파일 다운로드를 겹친다. 두 rank는 CPU에서 같은 블록이 완성될 때까지 기다린다. 네트워크 재시도와 AV1 정체 재시도에 상한을 두고 429는 즉시 중단한다. 원본 고정 입력은 삭제하지 않는다.

[복원](research/phase09_resume_state.py)은 원본과 동반 파일, 학습 설정, 기존 모델·입력·트레이너 코드 해시를 비교한다. 재개 전용 실행부는 별도 해시로 기록한다. [학습](research/phase09_resume_train.py)은 원본의 블록별 순열, 최대 256개 배치와 교대 분배를 유지하고 두 rank의 방문 합계가 프레임마다 1인지 검사한다. [진행 화면](research/phase09_resume_progress.py)의 GPU별 이번 세션 수치는 실제 업데이트 표본 수이며 이전 367,635개와 366,093개는 원본 순서에서 계산한 값이다. 역전파의 CUDA 이벤트에는 DDP 통신이 포함된다. 별도 NCCL 시간은 최근 통계 집계와 CPU 결과 수신 구간만 측정한다.

[생성기](research/phase09_resume_notebook.py)를 `python3 research/phase09_resume_notebook.py`로 실행하면 `experiments/so101-phase09-real4367-resume-v2/`가 생긴다. 초안 v1에서 동시 다운로드 진행 파일 이름이 충돌하는 문제를 합성 AV1 검사로 찾아 수정했다. [재개 검사](tests/test_phase09_resume.py) 6건이 통과했다. [신규 비공개 GPU v2](https://www.kaggle.com/code/geekdele/so101-phase09-real4367-resume/versions/2)는 `--no-run`으로 저장하고 원격 15개 셀, 네 입력과 T4 × 2 설정을 확인했다. [사용자 실행](https://www.kaggle.com/code/geekdele/so101-phase09-real4367-resume/edit) 후 `/kaggle/working/real_diffusion_continue/`의 `blocks.jsonl`, `progress.json`, `coverage.csv`, `alignment.json`과 재개 체크포인트를 저장한다. Step 2,914 업데이트, 양쪽 GPU 처리량, 최종 내보내기는 아직 확인 전이다.

### 2026-12-19 · 9r-g 실물 입력 단계 분리

[재개 v4](https://www.kaggle.com/code/geekdele/so101-phase09-real4367-resume/versions/4)의 `/kaggle/working/real_diffusion_continue/`에서 `real4367_diffusion_resume.pt`와 네 동반 파일을 확인했다. [저장 지점](results/phase09-vault-v1/baseline/progress.json)은 Step 3,316, 835,181프레임, 1,177개 에피소드다. 기존 Step 2,913 원본도 유지한다. 두 GPU가 새로 처리한 50,823개와 50,630개의 합은 이번 세션의 101,453개와 일치한다. [블록 기록](results/phase09-vault-v1/baseline/blocks.jsonl)을 [집계](research/phase09_vault_report.py)한 [요약](results/phase09-vault-v1/baseline/summary.json)에서 체크포인트까지 434.595초, 233.44 frame/s였다. 입력 대기는 각 370.31초와 370.35초로 동시에 진행되므로 두 값을 합산하지 않는다. 사용자가 보고한 188.44 frame/s는 마지막 정체가 포함된 화면 값으로 측정 구간이 다르다. 손목 file-020.mp4 전송 실패로 다음 블록을 시작하지 못했다. 네트워크 정체의 세부 원인은 확인되지 않았다.

[비공개 CPU 원본 3번 묶음 v1](https://www.kaggle.com/code/geekdele/so101-vault-raw-3/versions/1)에서 기존 입력에 없던 [71개 MP4](results/phase09-vault-v1/media_03.json)의 길이와 SHA-256을 대조했다. `/kaggle/working/real_media/`에 13,849,523,305바이트를 저장했다. 손목 020도 포함한다. 이전 세 묶음과 합쳐 155개를 확인했다. 다음 묶음의 제출은 HTTP 429로 보류됐다. [원본 확보](research/phase09_vault.py), [캐시 생성](research/phase09_vault_preprocess.py), [오프라인 입력](research/phase09_vault_loader.py)을 분리한다. 캐시 전체 검증 전에는 GPU 학습을 실행하지 않는다.

### 2026-12-19 · 9r-g 원본 290개 준비 완료

[01 CPU v1](https://www.kaggle.com/code/geekdele/01-so101-raw-cpu/versions/1)의 전송 기록과 고정된 원본 목록이 290/290 일치했고 실패는 0개였다. [원본 Dataset v1](https://www.kaggle.com/datasets/geekdele/so101-bench-real-av1-4367/versions/1) 등록 요청은 HTTP 499로 끝났으나 중복 제출 없이 비공개 생성과 ready 상태를 확인했다. 목록 요약에 일시적으로 0바이트가 표시됐다. 상세 조회와 파일별 합계는 각각 59,608,057,019바이트로 일치했다. [등록 결과](results/phase09-vault-v1/inventory.json)와 [저장본 감사](results/phase09-vault-v1/anchor.json)를 보존한다. Step 3,316에서 모델 로드, AdamW 상태 73개, 학습률 0.0005, GradScaler 2048과 양쪽 GPU의 난수 상태 기록을 확인했다. [다음 전처리 및 학습](reports/phase09_vault.md)의 처리량과 재개 성공은 아직 미측정이다.

### 2026-12-19 · 9r-g 첫 CPU 캐시의 생성 및 부분 저장

[첫 구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-01/versions/2)에서 413,387프레임을 38분 48초에 검증했다. [실행 기록 및 조회 결과](results/phase09-vault-v1/benchmark.json)에서 48개 블록 중 25개가 원격 목록과 파일 길이 검사에 통과했다. 나머지 23개 및 시계열을 확인하지 못해 GPU 재개를 보류했다. 원격 파일 해시는 Kaggle에서 직접 확인한다. [복구 절차](reports/phase09_vault.md)는 최초 생성 목록에 맞춰 앞 구간을 재사용하고 손상·누락된 블록을 독립 복원한다. [비공개 복구 노트북 v1](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-repair-01/versions/1)은 실행 없이 저장했다. 원본 영상 및 체크포인트는 변경하지 않았다.

### 2026-12-19 · 9r-g CPU 1구간 복구 및 저장 확인

[복구 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-repair-01/versions/2)는 원본에서 48블록을 재생성했다. [목록 대조와 원격 크기 검사](results/phase09-vault-v1/benchmark.json)로 413,387프레임과 시계열이 포함된 출력 50개를 확인했다. 최초 부분 저장본은 보존하고 후속 입력으로는 복구 v2를 사용한다. 나머지 다섯 구간까지 289블록을 검증한 후 Step 3,316에서 학습을 재개한다.

### 2026-12-19 · 9r-g CPU 2구간 저장 확인

[2구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-02/versions/2)에서 48개 RGB 블록과 목록 1개를 확인했다. [검증 기록](results/phase09-vault-v1/benchmark.json)에 원격 파일 길이 48/48 일치와 413,399프레임을 기록했다. 복구한 1구간과 합쳐 96블록, 1,157개 시연, 826,786프레임이다. [3~6구간](reports/phase09_vault.md)은 사용자 실행용으로 등록했다. GPU는 시작하지 않았다.

### 2026-12-19 · 9r-g CPU 3구간과 Step 3,316 재개 지점 확인

[3구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-03/versions/2)에서 목록 1개와 RGB 49개를 확인했다. [저장 기록](results/phase09-vault-v1/benchmark.json)에 411,910프레임, 원격 파일 길이 49/49 일치, 누적 1,238,696프레임을 기록했다. 96번 블록 끝이 [체크포인트](results/phase09-vault-v1/anchor.json)의 835,181프레임 및 1,177개 시연과 일치했다. 나머지 144개 블록 확인 전에는 GPU 학습을 보류한다.

### 2026-12-19 · 9r-g CPU 4구간 저장 확인

[4구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-04/versions/2)의 출력 49개와 RGB 파일 길이 48/48 일치를 확인했다. [저장 기록](results/phase09-vault-v1/benchmark.json)에서 이번 구간은 880개 시연, 404,981프레임이다. 누적 193블록, 2,986개 시연, 1,643,677프레임이며 다음 구간은 블록 193에서 시작한다.

### 2026-12-20 · 9r-g CPU 5구간 저장 확인

[5구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-05/versions/2)의 출력 49개를 확인했다. RGB 48개 파일 길이는 모두 목록과 일치했다. [저장 기록](results/phase09-vault-v1/benchmark.json)에 706개 시연, 410,477프레임을 추가했다. 누적 241블록, 3,692개 시연, 2,054,154프레임이며 마지막 구간은 블록 241에서 시작한다.

### 2026-12-20 · 9r-g 전처리 완료와 오프라인 GPU 재개 준비

[6구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-06/versions/2)에서는 675개 시연 411,789프레임을 확인했다. [전체 기록](results/phase09-vault-v1/benchmark.json)에서 6개 목록과 RGB 및 시계열 290개 파일 길이를 대조했다. 289개 블록에 4,367개 시연과 2,465,943프레임이 들어 있다. [고정한 입력 해시](results/phase09-vault-v1/contract.json)와 [노트북 생성기](research/phase09_vault_manual.py)를 이용해 [비공개 GPU v1](https://www.kaggle.com/code/geekdele/so101-diffusion-4367-offline/versions/1)을 실행 없이 등록했다. GPU 할당량은 등록 전 조회 당시 39.56시간 남아 있었다. [실행 지침](reports/phase09_vault.md)에 따라 Step 3,317부터 이어간다. 학습 완료 판정은 실제 실행과 최종 출력 확인 후에 한다.

### 2026-12-20 · 9r-g Diffusion 1에폭 완료

[오프라인 v2](https://www.kaggle.com/code/geekdele/so101-diffusion-4367-offline/versions/2)에서 브라우저 마지막 표시 9,767 이후 최종 Step 9,793과 가중치 2개를 확인했다. [시드 43 기록](results/phase09-vault-v1/offline.json)은 시연 4,367개와 관절 2,465,943시점, 양쪽 영상 2,460,174시점, 누적 훈련 손실 0.131364다. [검증과 재현 방법](reports/phase09_vault.md)에 재개 구간의 시간과 비교 한계를 기록했다.

### 2026-12-20 · 9r-g BC → ACT 오프라인 실행 준비

[비공개 v1](https://www.kaggle.com/code/geekdele/so101-bc-act-4367-offline/versions/1)을 `--no-run`으로 저장하고 다시 받아 소스와 캐시 입력 6개, T4 설정, 인터넷 비활성화를 확인했다. 모델당 시드 43, 1에폭, 최대 배치 256, 목표 9,793회 갱신이다. [검사 6개](tests/test_phase09_pair.py)와 기존 기록 80건의 재생 점검을 통과했다. [실행 및 복원 방법](reports/phase09_pair.md)에 따라 사용자가 실행한 뒤 저장한 버전에서 성적을 확인한다. v1은 학습 결과가 없다.

### 2026-12-20 · 9r-g BC와 ACT 1에폭 저장 확인

[비공개 v2](https://www.kaggle.com/code/geekdele/so101-bc-act-4367-offline/versions/2)의 출력 23개를 확인했다. BC와 ACT 각각 9,793회 갱신, 4,367개 시연을 한 번씩 사용했다. [블록별 결과](results/phase09-pair-v1/training.csv)를 누적해 저장 손실과 대조했고, [검사기](research/phase09_pair_training.py)에서 Diffusion의 사용 범위와 일치함을 확인했다. 모델당 학습 상태 2개 및 추론용 1개를 Kaggle에 유지한다.

### 2026-12-20 · phase09-pair-v1 개발

[비공개 CPU v1](https://www.kaggle.com/code/geekdele/so101-real4367-dev/versions/1)에서 19조건 × 6배치를 실행했다. [최종 승인 목록](results/phase09-pair-v1/freeze.json)은 8조건이다. [제어 범위와 정지 원인](reports/phase09_pair_eval.md)에 첫 명령 거부와 물리 이동 후 정지를 분리했다. 전체 신경망 자율 실행을 허가하지 않았다.

### 2026-12-20 · phase09-pair-v1 독립 비교

[오프라인 156행 및 물리 1,000회](reports/phase09_pair_eval.md). 신규 120개에서 FSM과 실물 34개 Diffusion 각각 36개, 실물 4,367개 Diffusion 13개 완료. 회귀 5개는 8조건 모두 미완료다. 기존 실물 분할은 재평가하지 않았다.

## 2026-12-20 · Phase 9r-i~m · phase09-reflex-v1

[제어 실험](reports/phase09_reflex.md) · [물리 진단](reports/phase09_reflex_physics.md) · [작업별 링크와 재현](reports/phase09_reflex_files.md)

- 9r-g의 1,000회 평가와 별도로 시행했다. 세 모델은 1에폭으로 동결하고 폐쇄 축만 바꿨다. 기존 6개 개발 배치의 기준선 42개와 817개 위임 결정을 재현했다. 600 Hz에서 신규 BC·ACT 12/12 과부하, 기존 34개 모델까지 포함해 24/24 과부하였다. 신규 모델의 첫 패드 이후 대응 여유는 101.7~238.3 ms였다.
- 9r-i·l의 단독 후보는 96회와 120회다. 첫 접촉 뒤 추가 폐쇄 요구량의 25%만 남긴 A3에서 BC, ACT 모두 6/6 완료했다. Strict는 0/6, 3/6이었다. D4의 운동 제한만 써도 각각 6/6 완료, 5/6 Strict였다. 9r-j·k는 고정 관측 21,000건과 물리 시험 72회, 96회다. 신규 Diffusion은 전역 인덱스 158에서 6/6 최대 목표각을 냈다. 이전 명령과의 연속성에 가중한 C7은 완료 2→6건, 재개방 주기 평균 22.83→4.17이었다.
- 9r-m은 기존 실물 4,367개·2,465,943시점의 관절 기록과 34개 부분집합을 비교했다. 복제 환경 108회에서 모의 패드 접촉 시간 상수를 두 배로 바꾸자 BC·ACT 과부하가 각각 6/6에서 0/6으로 줄었다. 기존 기록 끝까지만 검사했고 공식 환경은 그대로 유지했다.
- [신규 개발](results/phase09-reflex-v1/development.csv)은 단독 72회와 조합 48회다. 12개 배치 중 폐쇄에 7개가 도달했다. BC A3→D4는 단독 D4와 6회 완료·5회 Strict로 동률이었다. ACT A3는 D9보다 한 건 더 완료했다. Diffusion 고정 잡음과 시간 결합을 함께 적용하면 두 패드 접촉이 없었다. [최종 선정](results/phase09-reflex-v1/freeze.json)은 이 단계에서 종료했다.
- [신규 독립 480회](results/phase09-reflex-v1/independent.csv)는 인식 실패와 출발 보류를 포함해 각 120개다. 완료 / Strict는 FSM 42/37, BC 37/34, ACT 34/7, Diffusion 38/30건이었다. 67개 배치에서 폐쇄 전 멈췄다. 감독기 과부하·충돌·낙하·재접촉은 각각 0건이었다. BC와 ACT가 3802007의 시간 초과를 해결한 반면 3802002에서는 FSM만 완료했다.
- [별도 난수 대조](results/phase09-reflex-v1/rng_control.csv)는 804~806 고정 18회와 C7 원본 기록 대조 6회를 추가했다. 고정 803~806 완료는 각각 6·0·4·0건이다. 803 단독 결과를 일반화하지 않는다. 비공개 CPU 저장 버전과 오류 이력은 [색인](reports/phase09_reflex_files.md)에 남겼다.

### 2026-12-20 · Phase 9s-a~c

[조사와 원자료](reports/phase09_gates_perception.md). 9r-i~m의 480회와 전이 6,414행을 대조했다. 비공개 Kaggle CPU so101-gates-pixels, vision, shadow v1을 사용했다. HOME 120개 인식 판정 일치, 가상 개입 4,480행, 검출 비교 120개와 미등록 10개다. 세 결과는 기존 480회와 합산하지 않는다.

### 9s-d~g 개발 및 동결

9s [운동 진단](reports/phase09_gates_motion.md)과 [개발 규약](results/phase09-gates-v1/development.json)을 분리했다. 각 후보당 개발 장면 16개와 정지 판단 40개다. A~G의 112회, H의 16회에서 모두 각 6회 완료, 위험 기록 0건이다. 센서 외부 보정 오류에서 A가 4건을 통과시켰다. H로 검사만 보강하여 정상 배치 A와 초기 상태, 단계 수, 종료, 폐쇄 직전, 완료와 Strict가 일치함을 확인했다. H와 B~G를 [동결](results/phase09-gates-v1/freeze.json)했다. 3931~3934천 번대 120개와 이전 회귀 55개를 분리한다. 신뢰도, 미분류 픽셀 및 거리 문턱을 완화한 후보는 실행하지 않는다.

### 2026-12-20 · phase09-gates-v1 · 동결 후 검증

- [9s](reports/phase09_gates.md) final-a/b/c. 비공개 Kaggle CPU 7조건 1,225회. 신규 H 기준 42/120, F 42/120, G 41/120. 회귀 각 0/55. 조기 거부 포함. Oracle은 출발 판정만 별도 대조했다.
- [9t](reports/phase09_tamp.md) axes·chain. 접근 기울기만 변경해 과거 5건 모두 인양 IK로 실패 위치가 바뀌었다. T5의 60개 중 42개가 복귀까지 예측을 통과했고 10개 장면 중 8개 완료했다. 다중 물체 graph·branch에서 0/11을 보존하고 calibrated에서 인식 7/11, Oracle 9/11 계획을 얻었다.
- [9u](reports/phase09_expert.md) ledger 기록기 10쌍 일치, chain 회귀 10건과 합쳐 원본 20건. compress에서 저장 방식 비교 및 인덱스 생성, calibrated에서 60파일 원격 해시 일치. 600 Hz, 30 Hz와 관측 트리거를 유지했다. GPU 학습과 대량 수집은 실시하지 않았다.

[실험 버전, 출력 경로, 재현 및 도표](reports/phase09_gates_index.md)

- [9t-f holdout v1](reports/phase09_tamp.md) 동결한 11×10개에서 센서 P4 F 계획 56/110, Oracle 90/110이다. 2,420개 질의와 49,832개 P4 F 후보 기록을 확인했다. 후보 발견만 평가했고 로봇 명령을 보내지 않았다.
- [tilts v1](https://www.kaggle.com/code/geekdele/so101-gates-tilts/versions/1) CPU 세션에서 10개를 완료했다. 505개 파일과 원장 10개, 151,720 물리 스텝, [짝별 비교](results/phase09-gates-v1/chain_paired.json)를 검증했다. 기울기 단독 8/10, 엄격 6/10으로 T5와 일반 완료 동일, 엄격 한 건 차이다. HTTP 429 이후 기존 실행 유무를 확인하고 대기해 첫 저장 버전으로 완료했다.

최종 점검에서 CPU 실험 22개 저장 버전의 run.json을 확인했다. chain v1 실패는 별도 보존했다. ROS 2 Jazzy 환경에서 unittest discover 465개가 통과했고 Ubuntu MuJoCo 3.3.7 Viewer에서 1,519개 기록의 최종 자세와 전환을 검사했다. 3802005 시작 화면은 1 T5, 2 기울기 단독, 3 기존 FSM, 4 접근 기울기 단독 순이다.

### 9v·9w 개발과 회귀

[development v1](reports/phase09_pitch.md) 물리 98회, 음성 및 가림 대조 52회. 8개 개발 배치에서 A~D 각 2, E~H 각 3개 완료. 3802 회귀 자동 피치 6/6. [동결](results/phase09-pitch-v1/freeze.json) 후 세 묶음의 독립 평가를 별도 관리한다.

### 2026-12-21 · 9v·9w 독립 물리와 9x 개발

- [9v·9w 독립군](reports/phase09_pitch.md) 비공개 test-a·b·c v1 각각 320회. 3991~3994 계열 120개 × 8조건에서 A~H 완료 수는 45, 46, 46, 46, 48, 48, 46, 47이고 Strict는 39, 40, 40, 40, 48, 42, 40, 41이다. [동일 초기 상태별 비교](results/phase09-pitch-v1/matrix.csv)를 기준으로 한다.
- [9w sensing v1](reports/phase09_pitch_perception.md) 같은 110개 장면에서 O0~O7 계획 질의 880건, 120개 HOME 입력의 7방식 처리 840건. 입력 영상이 같은 처리 결과를 독립 표본으로 세지 않는다.
- [9x](reports/phase09_pitch_fusion.md) x-shapes v1에서 형상 11종과 정답의 계획 질의 1,320건, 출발 및 회귀 대조 78건을 기록했다. x-dev v1 물리 156회와 기존 공통 기록 40회를 대조했다. 9v 개발군과 다른 4051~4054 계열에서 36회, 공통 3981~3984 계열에서 32회, 별도 과거 회귀에서 88회 신규 실행했다. 기존 9v·9w 독립 결과는 자격 판정에 쓰지 않았다.

### 2026-12-21 · 9x 복수 물체 대조 및 9y 기록 감사

- [x-multi v1](https://www.kaggle.com/code/geekdele/so101-pitch-x-multi/versions/1)에서 [새 110개 × 12개 방식](results/phase09-fusion-v1/x-multi/witness.csv) 1,320건 모두 명령 0건이었다. 관측 외접원과 볼록 껍질의 계획 발견은 각각 80·85개였고, 위험 간격 오승인은 0·14건이었다. 단일 물체 폐루프와 분리한다.
- [9y 기존 기록](results/phase09-redesign-v1/history/summary.json)에서 최초 거부 31개, 재확인 통과 8개, 잔여 23개다. [9s의 같은 초기 물리 상태](results/phase09-redesign-v1/history/regression.csv) 161행 중 대상 확인 3회, 완료 0회다. 9x 독립 자료는 개발에서 제외했다.

- 2026-12-21 [9x x-final-a·b·c v1](reports/phase09_pitch_fusion.md) 120×9 물리 시험. H → I에서 4062028 완료, 4061005 시간 초과. I → J에서 4062021 인양 후 경로 거부. [대응 검정](results/phase09-fusion-v1/paired_effects.csv).

- 2026-12-21 · [9v·9w review](reports/phase09_pitch.md) 960개와 [9x x-audit](reports/phase09_pitch_fusion.md) 1,080개 원장 일치. 각각 10·9개 배치의 어깨와 통 사이 음수 간격은 모두 첫 자세에 있었고 제어 명령 0개였다.

- 2026-12-21 · [9y-dev v1 실행 오류](reports/phase09_pitch_redesign.md). 기존 안착 함수와 보조 시점 검사 함수의 이름이 충돌했다. 진행 로그 20건을 제외하고 v2에서 동일 조건으로 재검증한다.

- 2026-12-21 · [9y-j y-check v1](reports/phase09_pitch_redesign.md). 129개 정지 장면 재생. 확인 61개 × 15종의 교란에서 객체 단위 재확인 0/915, 동일 증거 61/61. 명령 0회.

- 2026-12-21 · [9y-dev v2 91회](reports/phase09_pitch_redesign.md). 제어기별 새 배치 3/8, 회귀 1/5 완료, 위험 사건 0건. 시작 거부 43건 중 22건에서 8 mm 초과. 7개 제어기와 신규 120배치 동결.

- 2026-12-21 · [9y-k 독립 120 × 7](reports/phase09_pitch_redesign.md). 9x 종료 결과를 후보 선정에 쓰지 않고 동결한 별도 균형군이다. y-final-a/b/c v1에서 각각 40개 장면, 280회 시행했다. A 완료 45, B~G 각각 53. G 위치군별 30·20·3·0. G의 최종 장면 거부 22개, 회전 시작 거부 20개, TAMP 보류 22개였다. [추가 관측](results/phase09-redesign-v1/route_response.json) 45건 중 확인 25건, 재계획 승인 0건.
- 2026-12-21 · [y-audit v1](results/phase09-redesign-v1/y-audit/run.json). 별도 명령 없이 물리 6,285,920개, 제어 상태 315,136개가 들어 있는 840회 원장을 검사했다. 30 Hz 축약본과 제어 주기 말 600 Hz 센서·명령 대조 840/840 일치. [시행별 진단](results/phase09-redesign-v1/scene_evidence.csv)에서 장면 거부 149회 중 미분류 픽셀 관측 0회였다. [출력 목록과 버전](reports/phase09_pitch_index.md)

## 2026-12-21 · phase10-rpl-v1

[9y 840회 사후 분석](reports/phase09_close.md)과 [10.1~10.4 CPU 실험](reports/phase10_rpl.md)을 분리했다. 신규 정적 240장면 720뷰의 센서와 교사 파일 1,440개를 확인했다. 검증 144뷰에서 통 검출 139, 별도 clear 102였다. 세 시점 중앙값은 공통 46장면의 통 XY RMSE를 8.48에서 7.66 mm로 줄였다. 별도 신규 동역학 40장면 80건의 완료 42건 중 Strict 40건을 경로 시연으로 썼다. 통의 넓은 변화와 동시 변화 각 6장면은 A·G 모두 완료 0이었다.

masks v1·v2, check 선행 연결·디렉터리, reuse v1, paths v1의 실패 원인과 복구는 [실행 기록](reports/phase10_rpl.md)에 보존했다. 물리 원장은 재실행하지 않았다. [입력과 출력 목록](reports/phase10_rpl_index.md)의 seg 및 routes v1은 사용자 실행 전 코드만 있다. CPU 최적화 0회, 전체 자동 테스트 545개 통과, MuJoCo Viewer 종료 자세 80개 대조 완료.

## 2026-12-21 · Phase 10.2/10.4 전이 파일럿

[보고서](reports/phase10_sim2real.md) · [버전과 경로](reports/phase10_transfer_index.md) · [결과](results/phase10-rpl-v1/)

- coverage v1은 289블록의 메타데이터로 Train 3,493개 중 상단 유효 3,483개, 1,969,217시점을 확인했다. real-views v1은 마운트 순서, v2는 검은 영상 검출 시 멈췄다. v3에서 블록 번호순 정렬, 카메라 오류 마스크, 검은 손목 2장 및 중복 35장 제외 후 표본 Train 13,911장과 Validation 1,738장을 얻었다.
- real-labels v1은 통 외곽 근사 마스크 1,668/170장을 구성했다. transfer-check v1은 두 입력, v2는 혼합까지 세 입력의 모델 호환성과 손실 계산을 확인했다. 최적화 0회. sim2real v1은 비공개 T4 두 장용 코드 저장본이다.
- cross v1은 실행용 관측 경계가 정답 요청을 거부했다. v2는 분리된 채점 렌더러에서 120쌍을 만들었다. field-check v1은 실물 검토 64장과 합성 240장 파일을 검사하고 4장에 대해 입출력을 확인했다. domain v1은 직렬화된 시간 간격 검사에서 멈췄다. v2는 기존 기록과 동일한 dt를 확인하고 정적 48장과 물리 복제 16건을 검증했다. 학습·실기 성적은 미측정이다.

## 2026-12-21 · Phase 10.2 · sim2real v2

- [T4 × 2 저장본](https://www.kaggle.com/code/geekdele/so101-rpl-sim2real/versions/2)의 6조건, 단계당 6에폭, 총 3,168스텝. [학습 곡선](figures/phase10/rpl/sim2real-v2.png)과 [보존 검사](results/phase10-rpl-v1/receipt-v2/receipt.json)에서 24개 가중치 파일, 두 rank의 상태와 마지막 재개본의 일치를 확인했다. CUDA 복구 재실행은 하지 않았다.
- [고정 최종본 대조](reports/phase10_sim2real_v2.md). A·B·C·D·E·G 순으로 실물 근사 외곽 적중은 0·62·2·63·61·61/64, 합성 적중은 120·1·120·0·120·0/120, 합성 부재 오검출은 0·2·0·17·0·14/120이었다. [장면별 1,824행](results/phase10-rpl-v1/field-v2/field.csv), [대응 통계](results/phase10-rpl-v1/sim2real-v2/paired.csv). 실물 음성, 실제 작업 완료, 배포 성능은 미측정이다.
- GPU 추가 실행 없이 CPU에서 저장본을 점검하고 정적 영상을 채점했다. 자동 테스트 557개 통과. 원본 RGB와 가중치는 비공개 Kaggle에 유지했다.

### 2026-12-21 · 실물 전수 입력

[Phase 10 실물 전수 실험](reports/phase10_full.md)에서 비공개 CPU v1 다섯 건을 확인했다. census 289블록과 4,440,167 유효 RGB, consensus 64개 상단 검토 장면과 손목 192관측, command-bank 1,921,919 Train 창, full-check 42장과 action-check 4개 정책의 순전파 검사다. [원본과 버전](reports/phase10_full_index.md)에 기록한 두 GPU v1은 --no-run이다. 사용자의 저장 출력 확인 전에는 학습 건수에 포함하지 않는다.

신규 합성 mix-bank의 CPU 제출은 약 2·4·8분 대기 후에도 SaveKernel HTTP 429로 등록되지 않았다. [상태 기록](results/phase10-rpl-v1/full-scale/readiness.json)에 2,240개 배정만 남겼다. Run All 대기 중인 두 실물 GPU 실험이나 시뮬레이션 실패로 합산하지 않는다.

### 2026-12-21 · Full-Real v2와 비공개 CPU 후속 3건

[원본과 복구 기록](reports/phase10_resume_index.md)에서 실물 라벨 289블록과 두 체크포인트를 확인했다. 1,186,545개 적격 Train 영상 중 259,200개 저장, Validation 0개다. gradient norm 오류로 중단됐다. resume-audit v1 확인, review-parent v1 336장 추출, mix-bank v1 신규 합성 4,960장 생성이 완료됐다. full-continue v1은 --no-run으로 등록했다.

### 2026-12-22 · Phase 10.2~10.4

[Full-Continue v2와 후속 검사](reports/phase10_finish.md)에서 실물 상단 목적지 마스크 Train 1,186,545장, Validation 125,507장, Test 0장으로 1 Epoch를 마쳤다. Full-Shift v1의 동결 모델 3개 × 1,024장에 이어 Full-Twins v1의 패키지 경로 오류를 수정하고 v2에서 480쌍을 채점했다. 438쌍 중 415쌍이 통을 제거해도 예측 IoU 0.50 이상이었다. Mix-Select와 Mix-Inputs에서 2,299장과 두 초기화 입력을 검사했다. 후속 GPU 학습은 별도다.

### 2026-12-22 · 10.2·10.3 실물 행동 학습과 혼합 비율 선별

[실험 기록](reports/phase10_screen.md) · [세부 원장](reports/phase10_screen_index.md). Actions-Guard v2의 실물 창 1,921,919개 학습과 243,613개 검증, Mix-Screen v2의 26조건 3,250스텝을 확인했다. Kaggle CPU에서 가중치와 검증창 기준선, 1,748창 시퀀스, 동일 영상 5,504회 비교를 완료했다. 각 조건의 실물·기본·무작위 점수와 양쪽 랜덤화 회귀를 별도 보존한다. 시드 804·805는 사용자 실행 대기다.

## 2026-12-22 · Phase 10.2 · Mix-Repeat v2

[상세 기록](reports/phase10_repeat.md) · [전체 산출물](reports/phase10_repeat_index.md). 16조건 2,000스텝, T4 두 장의 누적 학습 노출 각 16,000장. 실물 25% 공통 초기화와 시각 무작위화의 개발 적중은 시드 803·804·805 순으로 233·239·238/240, 부재 오경보는 4·5·4/240이다. 개발 자료에서 정한 합의 규칙을 고정했다. 새 120쌍에서 E 115건, 합의 119건 적중, 각각 오경보 0건이다. 정적 인식에 한하며 물리 명령은 0건이다.

Mix-Absent에서 Train 전용 통 제거 2,000장을 만들었다. Mix-Mine v1은 2,000개 점수 기록 후 현재 출력 폴더의 점수표를 입력에서 조회해 실패했다. 실패 당시 점수표의 무결성을 고정해 별도 검사에 재사용했다.

Mix-Neg-Check v1은 저장된 CSV 해시 대조와 6개 추출 계획, 혼합 손실 입력 검사를 완료했다. Train의 통 부재 오경보는 41/2,000이었다. Mix-Negative v1은 사용자 실행용으로 등록했다. 신규 학습 성능은 대기 중이다.

## 2026-12-22 · Phase 10.2 · 음성 교체와 전체 규모 입력 검증

[Mix-Negative v2와 CPU 3건](reports/phase10_whole.md)에서 사용자 학습 6조건 750스텝과 24개 저장본을 확인했다. [대응표](results/phase10-rpl-v1/mix-negative-v2/paired.csv)와 [805 통계 대조](results/phase10-rpl-v1/mix-negative-v2/buffers.csv)를 보존했다. [Whole-Check v1](results/phase10-rpl-v1/whole-check/whole_check.json)은 289블록 및 첫·끝 배치 8건을 검사했다. 최적화 0회다. Whole-Mix v1은 T4 두 장용 비공개 수동 실행본이다. [전체 경로](reports/phase10_whole_index.md).

## 2026-12-22 · 10.2 Whole-Mix 복구

[비공개 CPU 검사 및 재개 등록](reports/phase10_whole.md)에서 두 체크포인트의 해시와 복원을 검증했다. 최신본에 실물 726,400장, 합성 2,179,200회와 평균 손실 1.48719가 남았다. 실물 검증은 시작 전이다. 화면 정지와 실제 학습 중단 시점은 다를 수 있다. 세션 종료 원인은 미확인이다. [산출물](reports/phase10_whole_index.md).

## 2026-12-22 · 10.2 Whole Resume v2 완료 및 CPU 대조

두 GPU가 45,400스텝에서 이어서 74,160스텝과 검증 3,923스텝을 마쳤다. [최종 지표](results/phase10-rpl-v1/whole-resume-v2/progress.json)의 평균 손실 1.40691, 검증 손실 1.78401 및 약한 라벨 평균 IoU 0.94892를 확인했다. [Whole-Verify](results/phase10-rpl-v1/whole-verify/whole_receipt.json)에서 네 파일과 검증 영상 1,024장을 검사하고 [Whole-Errors](results/phase10-rpl-v1/whole-errors/diagnostic.csv)에서 합성 오류 9개 시드 36장을 진단했다. [보고서와 범위](reports/phase10_whole_results.md).

## 2026-12-22 · 10.2 Whole-Mix 폐루프 4조건

[phase10-loop-v1](reports/phase10_loop.md) · 비공개 Kaggle CPU에서 개발 32회 및 위험 대조 28회 후 독립 120×4회를 수행했다. [위치별 집계](results/phase10-loop-v1/analysis/rates.csv)의 A/B/C/D 완료는 49/50/35/38, Strict는 46/50/33/38회다. 물리 3,116,840스텝, 정지 대조는 별도 480장이다. 외관 대조 v1의 반환값 처리 오류와 사후 원장 감사 v1의 0스텝 하중 필드 오류는 해당 분석에만 수정했다. 본실험 세 작업은 모두 v1이다. [출력과 재현 정보](reports/phase10_loop_index.md)를 참조한다.

### 2026-12-22 · 진행 중인 Phase 10 실험

- [행동별 성공 예측과 능동 관측](reports/phase10_affordance.md) 개발 400/100장면, 난조건 24장면. 독립 80/120장면 수집.
- [ICROS 2027 폐루프 추가 검증](reports/phase10_k5_repro.md) 첫 블록의 기존 40회와 신규 40쌍, 859,040스텝, 147회 추론, 938.77초. 세 블록 중 하나다.

### 2026-12-22 · ICROS 2027 Phase 10.2 추가 실험 완료

동결된 [phase10-k5-v1](reports/phase10_k5_repro.md)에서 기존 120회와 신규 240회, 2,530,220 물리 스텝, 추론 446회를 확인했다. [원고 표](reports/phase10_k5_paper.md)에서 기존 손실 13/14 회복과 새 배치 전환 0/120을 분리했다.

### 2026-12-22 · Phase 10.5·10.6 관측 독립군 검증 완료

[비공개 CPU 저장본](reports/phase10_affordance_index.md)의 신규 120장면, 1,080개 정지 대안과 480개 팔 경로 검사, 온라인 요청 198회를 검증했다. 9y G 72/120, 확장 첫 선택 80/120, 정적 재시도와 이력 정책 각각 83/120이다. [확인·실패·처리량](reports/phase10_affordance.md)은 작업 완료율과 별도로 기록한다.

### 2026-12-22 · 10.7·10.8 [zo-probe](reports/phase10_spatial.md)

비공개 Kaggle CPU v1. 과거 개발 456개 사전 판정 일치, 과거 독립 19장면 진단, 별도 16장면에서 새 관측 이동 24회 중 대상·통 확인 8회. 미실행 후보의 성공은 미상이다.

### 2026-12-24 · 10.7/8 공간 검사와 학습

[zo-proof](results/phase10-spatial-v1/analysis/zo-proof_metrics.csv) 실제 폐루프 72회에서 대상 확인 +7, 작업 완료 변화 0건이었다. [zo-fit](results/phase10-spatial-v1/zo-fit/runtime.json) CPU 801.65초와 [zo-encoder](results/phase10-spatial-v1/zo-encoder/runtime.json) CPU 112.00초를 검산했다. 500개 Train과 100개 Validation에서 21개 신경망 조건과 격자 모델을 분리했다. [중복 로그와 수동 GPU 재현](reports/phase10_spatial.md)을 참조한다.

### 2026-12-24 · 수동 T4 × 2 재현

[Zo-Dual v2 결과](results/phase10-spatial-v1/zo-dual-v2.json)와 [Zo-Verify v1](results/phase10-spatial-v1/zo-verify/run.json)에서 4개 모델 × 2개 시드 × 30 epoch, 16개 파일을 검산했다. 목적은 관측 동작의 제안 다양성이다. [검증 그래프](figures/phase10/spatial/dual.png)와 [연구 보고서](reports/phase10_spatial.md)에 각 모델의 손실과 표본 한계를 기록했다.

## 2026-12-26 · phase10-multipath-v1

[원장](results/phase10-multipath-v1/README.md) · [분석](reports/phase10_multipath.md). 4,800개 중 3,337개를 감독하에 실행해 과거 미실행 2,409개를 해소했다. 관측 검증 100장면에서 Train 고정 55, 기존 2회 62, 사후 최선 75. 기존 7건의 234개 내부 검사를 복원했으나 추가 완료는 0건이다. 별도 지그 6개는 직접 1, 상단·규칙·RRT·k-means와 사후 최선 4개 Strict 완료다. 실패는 HOME 경로 없음과 모든 후보 거부였다. 9n의 새 두 장면에서 동결 Diffusion 앙상블은 유지 2, 완료 0이다.

## 2026-12-26 · phase10-recovery-v1

[49회 원장](results/phase10-recovery-v1/README.md) · [판정](reports/phase10_recovery.md). 기존 거부 7건의 네 초기 조건은 Strict 0/7이다. 복귀 외곽을 함께 적용하면 운반·복귀 사전 승인 5건이지만 접근 3건과 도착 후 바닥 확인 2건에서 멈췄다. 접근 외곽과 관측 중심을 연결해 5건 안착, HOME 경유점 우선 3건, 직행 4건, 정지 중복 제거 5건 완료다. 남은 2건의 54개 기각은 보호 영역 여유 부족이다. 알려진 거부 사례의 회귀 전용이며 기존 원장과 독립 평가는 보존했다.

## 2026-12-26 · phase10-posture-v1

[원장](results/phase10-posture-v1/README.md) · [분석](reports/phase10_posture.md). 19장면 대응 비교 57회, 거부 원인 추가 비교 20회, 복귀 시간 추가 대조 15회다. 기존 방식·X축 상승·Y축 상승 순으로 기존 7건은 5/4/3건, 신규 12건은 8/8/7건을 완료했다. 92회 중 접근 전 정지 38회, 안착 54회, 복귀 시간 초과 7회, Strict 완료 47회다. 충돌·예기치 않은 접촉·낙하는 모두 0건이다. 분할명 오류로 중단된 3개 v1의 부분 기록 21건을 별도 보존하고 같은 조건으로 v2에서 다시 실행했다. 680개 테스트 중 676개 통과, ROS 2 Jazzy 관련 4개 생략.

## 2026-12-26 · phase10-first-v1

[19건 대응 비교와 300건 관측](results/phase10-first-v1/README.md) · [판정](reports/phase10_first.md). 9d623b9 기준선의 5/7, 8/12 완료를 유지했다. 배치 불가 3건으로 파지 후보 30개와 운반 예측 90회를 생략했다. 관측 거부는 blind_zone 1건, target_scene 2건이다. 별도 측정 150건과 확인 150건에서 259건을 측정했고 41건은 미확인이다. 중심·반경 절대오차 95백분위는 0.555·0.638 mm다. 300건의 전체 작업은 실행하지 않았다.

## 2026-12-26 · phase10-views-v1

[원장](results/phase10-views-v1/README.md) · [보고서](reports/phase10_views.md). HOME 정지 시점 690개와 승인된 동작 후 156개 관측을 검사했다. 39장면 대응 비교에 기존 기준선 19건과 이번 59회를 썼다. 기존 완료는 13/19→15/19, 신규는 2/20→3/20이다. 새 실행의 물리 표본 381,480개를 대조했고 영상 비교 391건이 일치했다. 충돌·예상 밖 접촉·낙하는 모두 0건이다. 전체 테스트 696개 중 692개 통과, ROS 2 Jazzy 관련 4개 생략.

## 2026-12-26 · phase10-floor-v1

[원장](results/phase10-floor-v1/README.md) · [결과](reports/phase10_floor.md). 기존 기준선 39회와 신규 실행 87회로 63쌍을 비교했다. 기존 안착·복귀는 18/39→21/39, 신규 무작위는 3/12→4/12, 신규 +Y는 0/12→7/12다. 신규 실행에서 물리 표본 681,520개, 영상 대조 750건 일치, 충돌·예상 밖 접촉·낙하 각 0건을 확인했다. 별도 정지 대조 18회 중 빈 통 3건만 승인했다. 테스트 706개 중 702개 통과, ROS 2 Jazzy 관련 4개 생략.

## 2026-12-26 · phase10-solo-v1

[실행·원장](results/phase10-solo-v1/README.md) · [보고서](reports/phase10_solo.md). 기존 63건의 8방향 기록과 새 실행 111회로 87쌍을 비교했다. 두 방식 모두 복구 11/11, 그 외 기존 성공 21/21, 기존 정지 0/31, 신규 8/24였다. 정지 검사 v1은 도형 ID 미초기화로 제외했다. v2의 40자세 × 83개 점유 배치에서 오승인은 8방향 54건, 한 대 181건이었다. 추가 실행한 물리 명령은 0개다. make test 715건 중 711건이 통과했고 ROS 2 환경이 필요한 4건을 건너뛰었다.

## 2026-12-26 · Phase 10.9 후속 · 하강 전 다중 시점 검사

[실험 보고서](reports/phase10_precheck.md) · [여섯 실행과 원장](results/phase10-precheck-v1/README.md)

기존 87건과 신규 24건을 대응 비교했다. 이번 실행은 변경 후 111건과 신규 기준선 24건이다. 궤적 해시 111쌍이 일치했다. 두 조건 모두 안착·HOME 49/111, Strict 47/111이다. 신규 6013038·6013062는 파지 중 블록 이동량이 2 mm를 초과했다. 복원한 49자세에서 기존 규격 오승인은 기준선·첫 돌출 보존·승인 전 8방향·두 변경 순으로 73·72·0·0/4,067건, 별도 한계 시험은 180·175·19·19/686건이다. 장애물이 있는 상태에서는 하강하지 않았다. 전체 테스트 721건 통과, ROS 2 관련 4건 생략.

## 2026-12-26 · Phase 10.9 후속 · 2 mm 상자와 경사 8시점 해상도

[보고서](reports/phase10_rays.md) · [원장 및 실행 방법](results/phase10-rays-v1/README.md)

고정 14위치에서 기존 방식·동일 해상도 재촬영·512×384 추가 검사의 오승인은 기존 686건에서 19·18·0건, 신규 112건에서 4·3·0건이었다. 신규 위치 미세 이동 112건에서는 5·4·0건이었다. 원래 4개 규격의 신규 664건은 모두 거부했다. 빈 통 57자세에서 추가 거부는 없었다. 신규 폐루프 24쌍은 모두 궤적 일치, 두 방식 모두 안착·HOME과 Strict 8/24건, 16건은 운반 도착 전 정지였다. 정지 대조에서는 마지막 검사에만 보인 장애물 14건을 모두 거부했다.

## 2026-12-26 · Phase 10.9 후속 · 고해상도 검사에서 읽는 픽셀 수와 소요 시간

[비교 보고서](reports/phase10_roi.md) · [실행 방법과 원장](results/phase10-roi-v1/README.md)

기존 57개 도착 자세를 복원하고 신규 작업 24쌍 중 도착한 10개 자세를 더했다. 세 조건을 자세별 3회씩 순서를 바꿔 측정했다. 검사 시간 중앙값은 전체 화면 795.3 ms, 관심 영역 읽기 514.3 ms, 부분 렌더링 448.8 ms였다. 전체 화면과 관심 영역 모두 정지 장애물 2,100건에서 고해상도 검사 전 남은 65건을 전부 거부하고 빈 통 67건을 승인했다. 신규 작업은 모두 안착·HOME 10/24, Strict 9/24였다. 6071020은 파지 중 이동이 2.266 mm였고 14건은 도착 전에 멈췄다. 두 조건의 24쌍 모두 궤적 해시가 일치했다. 장애물을 넣은 상태에서는 하강하지 않았다.

## 2026-12-26 · Phase 10.9 후속 · 정면 단서와 관측용 회전

[보고서](reports/phase10_glimpse.md) · [원장과 재현 절차](results/phase10-glimpse-v1/README.md)

기존 통 도착 전 정지 14건을 분석했다. 5건은 정확한 통 중심으로도 HOME 안전 여유가 음수였고, 3건은 장면마다 36개 운반 후보가 공통으로 지나야 하는 어깨 각도에서 거부됐다. 대상 관측 거부 6건 중 4건을 다시 확인하고 6073048을 끝까지 복구했다. 총 56쌍을 대조했다. 최초 비교의 카메라 보정 거부 8건을 보존하고 해당 분기 9건 전체를 수정 후 재실행했다. 기존 24건의 안착·HOME은 10→11건, 엄격한 성공은 9→10건이었다. 신규 24건은 두 지표 모두 12→12건, 추가 가림 8건은 모두 0→3건이었다. 새 물리 실행 97회의 적분 표본 715,820개와 센서 대조 1,124건을 검증했다. 두 블록이 있는 음성 대조에서 접근 계획 단계까지 간 2건은 별도 정지 시험으로 추적했다.

[추가 정지 실험](results/phase10-glimpse-v1/glimpseshield/run.json)에서 ROI와 관측 보완 모두 두 블록 2건을 놓쳤다. 정면과 상단에 남은 점까지 확인하면 30건의 음성 대조 모두 목표 선택 전에 멈췄다. 단일 블록 56건 중 15건이 거리 검사까지 진입했고 56쌍 모두 정지 사유가 같았다. 팔 명령은 전송하지 않았다.

### 2026-12-26 · Phase 10.9 · [두 블록 오승인과 단일 블록 완료율](reports/phase10_twin.md)

[배치 원장](results/phase10-twin-v1/grid.csv) 192건 중 38건을 물리적 배치 조건으로 미실행 처리했다. [세 방식 462회](results/phase10-twin-v1/twinprobe/boundary.csv)의 파지 계획 전 오승인은 6 → 2 → 0건이다. 각 방식이 관측 회전 13건을 수행했다. 접근·파지는 전송 전에 차단했다. [전체 작업](results/phase10-twin-v1/paired.csv)의 엄격한 성공은 기존 A 10/24, 기존 B 12/24, 가림 선별 3/8, 신규 8/24로 모두 유지됐다. 안착과 HOME은 34/80이며 6071020의 2 mm 초과 실패를 유지했다.

비공개 CPU 작업 제출 중 HTTP 429가 발생해 간격을 두고 재시도했다. [6개 실행](results/phase10-twin-v1/README.md)의 v1 코드·환경·입력 및 수치 원장을 대조했다. 신규 기준선 24회와 변경 후 80회에 758,660개 물리 표본, 센서 재현 대조 1,275건이 있었다. 오접촉·충돌·낙하는 없었다. [추가 진단](results/phase10-twin-v1/summary.json)에서 첫 전경의 지름으로 두 블록 관측 회전 13건을 사전에 거부할 가능성을 확인했다. 실제 절감은 미검증이다.

### 2026-12-27 · Phase 10.9 · [관측 전경 지름과 카메라 가림](reports/phase10_span.md)

- [두 블록 154쌍](results/phase10-span-v1/dual.csv)에서 Guard와 Span의 실행 순서를 절반씩 바꿨다. 첫 전경 지름으로 139건을 거부하고 15건은 기존 사각지대 정지를 유지했다. 계획 오승인 0 → 0건, 내부 선택 2 → 0건, 관측 회전 13 → 0회, 카메라 입력 1,589 → 567묶음, 정지까지 중앙값 838 → 248 ms다.
- [기존 80건 및 신규 24건](results/phase10-span-v1/paired.csv)의 궤적과 종료 사유가 모두 같았다. 엄격한 성공은 기존 33/80, 신규 무선별 2/12, 신규 선별 6/12다. 기준선 80건을 재사용했다. 새 전체 작업 128회에서 898,480스텝과 센서 대조 1,552건을 검산했다. 충돌·예상 밖 접촉·오조작·낙하는 각각 0건이다.
- [가림 12배치 × 5조건 × 3방식](results/phase10-span-v1/occluded.csv)에서 계획 직전 오승인 11 → 11 → 0건을 관측했다. 가림판이 있는 단일 블록 104건 전부에서 광선 검사도 막혔다. 두 블록에서는 파지 계획에 진입하지 않았다.
- [계획 거부 18건](results/phase10-span-v1/rejected.csv)의 570개 기각 기록을 재검산했다. 234개는 운반 시작 간섭, 333개는 필수 회전 각도에서 어깨 여유 부족, 3개는 접근 속도 제한이다. [실행 환경과 절차](results/phase10-span-v1/README.md)에 비공개 CPU v1 8개와 Cloud CPU 진단을 구분했다.

### 2026-12-27 · 10.9 · [고정 가림판과 측면 카메라](reports/phase10_cross.md)

- [기존 60조건과 신규 56조건](results/phase10-cross-v1/negative.csv)에 Span, Lock, Cross를 순환 배정했다. 파지 계획 오승인은 각각 기존 11/0/0건, 신규 14/0/0건이었다. Cross는 116조건 모두 팔을 돌리기 전에 정지했다. 두 블록은 실제로 파지하지 않았다.
- [단일 블록 128건](results/phase10-cross-v1/tasks.csv)에서 가림판 없는 계획 진입은 82건, 고정판에서 Span 70건, Lock 0건, Cross 62건이었다. 가림판 없는 Span → 고정판 Cross의 전체 작업에서 안착·HOME 49 → 39건, 엄격한 성공 48 → 38건이었다. 기존 41 → 34건, 신규 무선별 4 → 1건, 신규 선별 3 → 3건이다.
- [성공을 잃은 10건](results/phase10-cross-v1/changes.csv) 중 4건은 새 검사에서 통 확인 전 회전을 허용하지 않았다. 6건은 같은 가림판의 Span도 계획 직전에 도달하지 못했다. 통 미확인 22건에서 [16개 추가 상단 위치](results/phase10-cross-v1/bin.csv)는 0/352였다. 6123076은 융합 후 4 mm 부동소수점 경계에서 정지했다.
- [추가 촬영](results/phase10-cross-v1/latency.csv) 214장은 정지 재현과 모두 일치했다. 단일 블록의 측면 확인 99건 중 96건은 270°로 충분했고, 3건은 90°를 더 읽었으나 작업 성공은 없었다. 초기 구성 오류로 [444행](results/phase10-cross-v1/excluded.csv)을 제외하고 재실행했다. [전체 작업 152회](results/phase10-cross-v1/summary.json)에서 충돌·예상 밖 접촉·오조작·낙하가 없었다. 기존 모델을 유지하고 신경망 학습을 보류했다.

### 2026-12-28 · 10.9 · [경로 신경망 학습과 안착·복귀](reports/phase10_route.md)

- [phase10-mono-v1](results/phase10-mono-v1/README.md)의 비공개 CPU 5회에서 기존 128쌍과 새 24쌍을 비교했다. 30 mm 가림판에서 조건부 90° 추가 → 270° 한 대의 계획 진입 72 → 72, 안착·HOME 46 → 45, 엄격한 완료 45 → 44/152건이었다. 두 블록 오승인은 정면 37/168, 두 측면 0/168, 한 측면 0/168건이었다. 추가 촬영 285 → 198장, 공통 영상 198장 일치다. 6163080은 한 대에서 접근 계획이 62.58초로 60초를 초과했다. 최초 통 미확인 4건의 새 시점은 [0/400](results/phase10-mono-v1/bin.csv)이었다.
- [phase10-route-v1](results/phase10-route-v1/README.md)은 클라우드 CPU에서 별도 지그로 수행했다. 16·2·4개 파지 출발 상태를 분리해 학습 100, 검증 13, 개발 12조건을 만들었다. [교사 678개](results/phase10-route-v1/teachers.csv) 중 학습에 431개, 검증에 66개를 사용했다. 단일 회귀·방향 회귀·조건부 Diffusion을 시드 109·209·309에서 1,800회씩 학습했다. 검증 최근접 RMSE는 단일 0.35931, 방향 3개 0.05590, k-means 3개 0.04233, Diffusion 3개 0.14524, 32개 0.03533 rad였다. 단일 회귀의 평균 검증 손실은 100회 0.957에서 마지막 1.488로 증가했다.
- [동일 출발의 물리 비교](results/phase10-route-v1/metrics.csv)는 학습 시드 109를 썼다. 직접 1, 고정 좌·우·좌우 평균 각 6, 단일 회귀 8, 고정 상단·규칙·RRT-Connect·k-means·방향 회귀·Diffusion 각 9/12건이다. Diffusion의 첫 후보로도 9건을 완료했고 32개로 늘리면 평균 계획 시간만 0.60 → 19.33초로 늘었다. 1초 예산을 재구성했을 때 방향 회귀 8건, Diffusion 7건이었다.
- [540개 슬롯](results/phase10-route-v1/candidates.csv) 중 승인 409개, 실제 실행 155개, 동일 명령 1개, 상한 확정 후 미실행 253개다. 실행 155개 모두 안착했고 112개가 엄격한 완료, 43개가 복귀 경로를 찾지 못했다. d01b1에서 4개, d02b1에서 39개다. d03b2는 승인 0개다. 충돌·예상 밖 접촉·낙하 0건, 기존 4.5 mm 및 600 Hz 감시 조건을 유지했다. 전체 후보 상한도 9/12건이다.

## 2026-12-28 · Phase 10.9 · phase10-paired-v1

- [가림판 없는 60장면](results/phase10-paired-v1/paired.csv)을 고정했다. 비공개 CPU fsmorigin v1 60회, truthone·truthtwo v1 각 30회를 새로 실행했고 현재 Span 60회는 기존 원장을 사용했다. 초기 상태 60/60 일치, 학습과 새 평가군 사용 없음.
- [단계별 실측](results/phase10-paired-v1/stages.png)에서 10.2 A, 현재 Span, 정답 인식 순으로 통 위 도착 7·17·26건, 안착·HOME 0·16·25건, 엄격한 완료 0·15·25건이다. 충돌, 낙하, 잘못된 대상과 예기치 않은 접촉은 각 0건이다.
- [현재 실패 원인별 결과](results/phase10-paired-v1/changes.png)에서 관측·재관측 10건과 파지 기준 1건을 얻고 6121014를 잃었다. 정답 인식의 미완료 35건은 HOME 배치 불가 18건, 접근 거부 16건, 후퇴 시야 거부 1건이다. [정답 대체 전 전면 관측](results/phase10-paired-v1/information.csv)이 거부한 2건을 완료에서 제외하면 23건이다.

## 2026-12-28 · Phase 10.9 · 어깨 거리 131 mm와 122 mm의 대응 비교

- [사전 측정](results/phase10-clearance-v1/freeze.json)에서 추종 522,520스텝과 관측 측정 128건, 확인 131건으로 실험값을 고정했다. 비공개 CPU에서 과거 원본 읽기 2회, 개발 4×15회, 신규 4×30회, 충돌 원본 검산 1회를 진행했다. 개발 기존 조건은 c55b36e 원장을 대조했다.
- [엄격한 완료](results/phase10-clearance-v1/results.csv)는 개발 전체 15→20/60, 통과 가능 15→20/39, 새 시드 전체 15→17/60, 통과 가능 15→17/33이다. 기존 성공은 모두 유지했다. 새 시드의 대응 검정은 p=0.50이다. [추가 성공](results/phase10-clearance-v1/paired.csv)은 모두 접근 계획 거부에서 바뀌었다.
- 후보가 움직이는 동안 로봇과 통의 접촉은 0건이었다. 두 방식에서 [6211080의 오른쪽 패드가 파지 전에 블록과 접촉](results/phase10-clearance-v1/gapcontact/contact.csv)했다. 초기 접촉 개발 3건과 새 시드 8건은 전부 0스텝이다. [보고서와 그림](reports/phase10_clearance.md)에 접촉 근거와 비용을 기록했다.

## 2026-12-28 · Phase 10.9 · phase10-observation-audit-v1

- [생성 검산](results/phase10-observation-audit-v1/draws.csv)에서 기존 초기 접촉 11건과 대체 배치 1건을 거부했다. 132회 검사 후 120개 전부 초기 무접촉을 확인했다. 교체 장면은 작업 성공률에 넣지 않았다.
- [기존 유효 장면](results/phase10-observation-audit-v1/summary.csv)의 131→122 mm 엄격한 완료는 개발 15→20/57, 6211은 15→17/52였다. [별도 통합 확인](results/phase10-observation-audit-v1/sim/trials.csv)은 완료 1건과 관측 거부 2건, 17,700스텝, 충돌 0건이다.
- [관측 실패 23건](results/phase10-observation-audit-v1/failures.csv) 중 전체 블록 노출은 개발 9/12와 6211의 3/11, 같은 화면에서 두 종류가 모두 visible인 경우는 6/12와 0/11이다. [사후 수치](reports/phase10_observation_audit.md)에서 3×3 주변 검사로 전체 노출의 경고는 22→13프레임이었다. 제어에는 적용하지 않았다.

## 2026-12-28 · Phase 10.9 · phase10-shade-v1

- [부품 분석](results/phase10-shade-v1/causes.csv)에서 23건 중 전체 노출이 한 번도 없던 11건의 2,391픽셀을 손목·집게 본체·카메라 마운트·가동 집게로 귀인했다. 완전 가림 2건의 엄격한 완료는 0건이었다.
- [대응 비교](results/phase10-shade-v1/summary.csv)에서 재현 0→8/23, 기존 성공 37→37/37, 신규 8→9/30, 신규 어깨 근사 통과 8→9/21이다. 수정본 90건의 충돌과 로봇·통 접촉은 각각 0건이다.
- [단계별 확인](reports/phase10_shade.md)에서 수직·경사·이웃 시점 추가로 새 확인이 3→5→9건이었다. 경사·이웃 후보의 안착과 HOME은 5→8건이었다. 초기 코드 오류 5개 실행은 중단 기록만 보관하고 재실행했다.
- Cloud CPU에서 관련 검사 11개 통과, 전체 864개 중 860개 통과, ROS 2 Jazzy 관련 4개 건너뜀. 비공개 Kaggle CPU에서 기존 출력의 해시를 검산하고 재관측과 물리 실행을 진행했다.

## 2026-12-28 · Phase 10.10 깊이 기반 위험 인식

[실험 보고서](reports/phase10_perception.md) · [재현](results/phase10-perception-v1/README.md) · [원장 비교](results/phase10-perception-v1/scope.csv)

Cloud CPU에서 일반 훈련 3,000, 어깨 근접 보강 900, 검증 800, 동결 후 최종 1,600개를 생성했다. 16회 학습과 240 epoch를 기록했다. 어깨 CNN은 12,800개 중 접촉 262개에서 0.5 기준으로 26개, 검증 기준으로 4개를 놓쳤다. 상단 높이 PointNet의 안착 누락 427건 중 384건은 영상 동일, 35건은 점 추출 후 동일했다. 두 시점은 5건 중 4건이 영상 동일이었다. 거리 API의 접촉 불일치 31/121은 별도 상자 계산으로 해소했다. 9o D 1/30과 10.9 원형 통 9/30은 과거 서로 다른 평가군이다. 이번 1,600개에서 두 위치가 모두 변했으나 작업을 실행한 건수는 0이다.

## 2026-12-28 · Phase 10.10 양쪽 위치 랜덤 30장면 × 3조건

[보고서](reports/phase10_both.md) · [실행 명령](results/phase10-both-v1/README.md) · [전수 대응표](results/phase10-both-v1/paired.csv)

Cloud CPU에서 시드 6911000~6911029 중 초기 접촉 3건을 같은 형상으로 재추첨했다. 검출기 원본과 동결한 신경망 가중치 6개를 확인했다. 10.9 기준선 9/30, 윗면 면적 8/30, CNN·PointNet 시점 선택 8/30이다. 6911014를 복구하고 6911016과 6911100을 잃었다. 두 대안의 명령은 같았다. 433,900개 물리 스텝, 센서 재생 655건 모두 대조했다. 충돌·낙하 0건이다. 별도 재현 시드 6251006은 기존 완료, 신경망 미출발로 집계에서 분리했다. 추가 학습과 실기 제어는 없었다.

## 2026-12-28 · Phase 10.10 · phase10-action-v1

[실험 보고서](reports/phase10_action.md) · [실행 방법](results/phase10-action-v1/README.md) · [원본 검산](results/phase10-action-v1/audit.json)

실물 캐시에서 31블록을 확보해 Train 231시연으로 관절·영상 명령 모델을 비교했다. 같은 지시에서 영상 MAE가 4.46% 감소하고 다른 지시에서 4.71% 증가했다. 시뮬레이션 훈련 80장면 중 23개, 선택 24개 중 5개에서 두 행동 모두 실행했다. 새 양쪽 무작위 30개에 실물 두 모델의 60개 제안은 전부 거부됐다. 별도 재관측 비교의 72회 물리 실행에서 일반 완료 6→8→9, Strict 5→7→8건이었다. 348,800스텝, 센서 대조 520/520, 충돌과 낙하 0건이다.
