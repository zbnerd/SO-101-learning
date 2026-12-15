# 연구 설계

## 실데이터 연구

실제 SO-101 연구는 [AGENTS.md](AGENTS.md)의 Phase 1–13 순서를 적용한다. Kaggle 분석본 v4의 에피소드 분할 코드를 같은 입력에 재실행하고 집계를 검증한 뒤 고정 ID와 입력 해시를 Kaggle 출력에 보관한다. 후속 Phase는 이 분할을 재사용한다. 데이터 전처리, 학습, 평가는 Kaggle의 비공개 CPU 또는 T4 x2 실행에서 수행한다.

Phase 1의 가설은 상관된 관절 상태를 6개보다 적은 직교축으로 근사할 수 있다는 것이다. Train으로 표준화와 PCA를 적합하고 평균 자세 및 일부 관절 유지 기준선과 비교한다. 원시 단위 PCA로 표준화의 영향을 확인한다. 사전에 정한 Train 설명 분산과 Validation 재구성 오차 기준으로 차원 수를 선택한 뒤 Test를 평가한다. 상세 수식과 조건은 [Phase 1 보고서](reports/phase01_pca.md)에 기록한다.

Phase 2에서는 고정 분할에서 자세와 제어 명령을 군집화한다. 분리도, 할당률, 계산 시간을 비교하고 낮은 분산의 PCA 성분을 제거했을 때 결과가 달라지는지 측정한다. Phase 3에서는 같은 관절 상태를 비선형 Autoencoder로 복원하고 동일 잠재 차원의 PCA 및 선형 Autoencoder와 비교한다. [군집화 보고서](reports/phase02_clustering.md) · [Autoencoder 보고서](reports/phase03_autoencoder.md)

Phase 4는 6차원 관절 상태와 최근 명령으로 상태 변화량을 예측한다. Phase 3의 복원에서 Pan과 Roll 오차가 커져 압축을 적용하지 않는다. Persistence와 Ridge에 이어 MLP, LSTM, Transformer가 30스텝 오차 누적을 줄이는지 검증한다. 현재 명령만 입력할 때와 과거 8개를 추가할 때 시작점을 일치시킨다. 모델군별 이력과 Epoch는 Validation 30스텝 RMSE로 확정한다. [Dynamics 보고서](reports/phase04_dynamics_model.md)

Phase 5는 카메라별 AV1 디코딩과 PTS 정합성을 먼저 검증한다. Phase 4에서 그리퍼와 팔의 오차가 다르게 움직였으므로, 첫 시각 특징 비교에서는 같은 시각의 그리퍼 관측값을 영상에서 읽을 수 있는지 측정한다. 카메라별 정보량을 확인하기 위한 초기 검증이다. 물체 위치·파지 후보는 별도 검증 라벨 및 카메라 보정이 필요하다. [영상 보고서](reports/phase05_computer_vision.md)

Phase 5d는 같은 가중치로 Train과 Validation을 매 Epoch 다시 측정한다. 5c의 최저점 선택과 조기 종료로 생기는 영향을 줄이기 위해 12 Epoch를 고정하고 3개 시드, 카메라 구성, 학습률과 Dropout 효과를 비교한다. 에피소드별 오차와 4~6회 대비 10~12회 오차 변화를 본다.

5d에서는 검증 구간 평균으로 주 후보를 정하고 각 시드의 최저 Validation 체크포인트를 고정했다. 5Hz 그리퍼 관측 Test 4개 에피소드는 한 번 평가했다. 결과는 [결정 기록](DECISIONS.md)에 남겼다.

Phase 5e에서는 영상의 그리퍼 관측과 물체 인식을 구분한다. Train 34개 에피소드에서 같은 시간 간격으로 표본을 뽑아 두 카메라별 YOLO11n-seg 후보 분포를 조사한다. 신뢰도 문턱을 높이면 후보 수가 줄어들 때 카메라에 따라 감소 폭이 다를 수 있다. 중간 시점 전후 연속 15프레임에서 동일 범주 상자를 IoU로 일대일 연결한다. 사람의 독립 라벨을 확보하기 전에는 점수 문턱별 후보 비율과 연속 길이만 해석한다. 카메라 간 ID 연결과 물리 좌표 변환은 보류한다.

Phase 5f는 저장한 마스크 중심을 복원하고 후보가 인접 프레임까지 유지된 비율을 같은 클립에서 비교한다. 고정된 후보가 긴 추적을 차지할 수 있어, 로봇 좌표와 파지 대상 검증에는 독립 라벨과 카메라 보정값이 필요하다.

Phase 6은 동일 시점의 시연 명령을 6축 관절 상태와 영상에서 예측한다. 5Hz 영상 시점과 원본 30Hz의 상태 이력을 결합해 움직이는 방향을 관측한다. Train에서만 표준화한 명령 잔차를 회귀하고, 자세 유지와 Ridge부터 MLP·CNN·소형 ResNet·ViT·동결 YOLO 특징까지 같은 시점에서 비교한다. 검증 시 전체·그리퍼·팔 오차와 에피소드별 편차를 함께 본다. 물체 라벨과 실제 좌표를 요구하지 않는 오프라인 검증이다. [Phase 6 보고서](reports/phase06_behavior_cloning.md)

Phase 7은 관측을 5Hz로 갱신하면서 30Hz 명령 여러 개를 함께 예측한다. 시점마다 다른 움직임을 학습하면 한 명령을 반복할 때보다 다음 관측 직전의 오차가 줄어든다는 가설이다. 각 관측에서 앞 6개 유효 명령을 중복 없이 채점한다. 시점별 Ridge와 경량 ACT에서 같은 시각에 해당하는 과거 예측을 더했을 때의 효과를 검증한다. 관절 이력, 카메라, 명령 수, CVAE 효과는 같은 분할과 시드에서 비교한다. [Phase 7 보고서](reports/phase07_act.md)

Phase 8은 Phase 7과 같은 관측과 명령에서 조건부 잡음 예측을 학습한다. 하나의 관측에 여러 행동이 가능할 때 생성한 명령의 분포가 달라질 수 있다. 초기 잡음별 오차의 변동과 반복 추론 비용을 측정한다. 과거 관절 0·8프레임, 두 카메라 사용 여부, 예측 길이 8·16, 실행 길이 6·12, 복원 단계 4·8·16의 영향을 비교한다. 동일한 6개 명령 범위의 Ridge 및 ACT와 비교하며 미래 명령은 추론 입력에서 제외한다. [Phase 8 보고서](reports/phase08_diffusion_policy.md)

### Phase 9 · 전체 Train 데이터 학습과 MuJoCo 작업 성공률

Phase 6~8은 43개 영상 에피소드로 BC, ACT, Diffusion Policy의 구현을 초기 검증한다. Phase 8을 마치면 [Phase 9 지침](AGENTS.md)에 따라 세 정책의 대규모 학습과 비교를 진행한다. 가설은 물체·가림·시작 자세가 다양한 시연을 늘리면 새로운 장면에서 놓치거나 잘못 내려놓는 실패가 감소한다는 것이다.

| 단계 | 비교 방법 | 남길 근거 |
|---|---|---|
| 9a 데이터 확대 | 기존 분할을 보존하고 추가 시연의 중복, 카메라와 관절의 시각 정합성, 단위를 확인한다. 학습량별 검증 곡선과 부족한 장면 유형을 근거로 추가 규모를 정한다. | 데이터 버전, 에피소드 수, 유효 프레임 수, 제외 근거, 고정 분할 |
| 9b 전체 학습 | BC·ACT·Diffusion Policy 각각에서 초기 표본과 전체 유효 Train을 비교한다. 정책 간 비교에는 같은 입력 범위, 예측 주기, 공통 평가 장면과 시드를 사용한다. 구조나 계산 예산이 다르면 차이를 기록한다. | 학습 데이터 사용률, Validation 선택 근거, 동결한 모델별 Test 오차, 학습 시간·메모리·추론 p95 |
| 9c MuJoCo 검증 | 30Hz에서 실제 궤적 재생과 명령·카메라 대응을 먼저 검증한다. 고정된 장면 목록에서 각 정책이 자신의 관측과 행동으로 끝까지 수행하도록 한다. | 시도 수와 성공 수, 파지·배치 실패, 충돌, 시간 초과, 미학습 물체·배치별 결과 |

관절 전용 모델은 기존 Train 3,493개 에피소드(1,974,306프레임)와 새 Train 시연 전체를 대상으로 한다. 영상 모델은 기존 Train 34개 에피소드의 동기화된 23,289쌍과 추가 Train 영상의 전체 30Hz 유효 시점을 대상으로 한다. 영상이 없는 시연과 다중 작업이 섞인 관절 정책은 별도 평가한다. 기존 437개씩의 Validation과 Test는 그대로 유지한다.

학습 사용률은 실제 학습에 사용한 고유 (데이터 출처, 에피소드, 시작 시점) 수를 모델별 유효 시작 시점 수로 나눈다. 여러 Epoch와 겹치는 청크 때문에 같은 시점이 중복 집계되지 않도록 한다. 전처리 전 전체 수와 이력 부족·디코딩 실패 등으로 제외한 수를 함께 보고한다. 초기 모델의 구조나 입력 빈도가 바뀐다면 같은 빈도에서 데이터 규모만 바꾼 비교도 분리한다.

작업 성공률은 제한 시간 안에 지시한 물체를 모두 지정 용기에 넣고 놓기까지 성공한 시도 수를 전체 평가 시도 수로 나눈다. 물체 안착 판정과 유지 시간, 파지와 충돌의 정의를 평가 전에 고정한다. 동일한 장면에서 정책별 성공 여부를 짝지어 비교하고, 오프라인 명령 오차 순위와 작업 성공률 순위가 달라지면 실패 구간을 분석한다. 결과와 채택 근거는 `reports/phase09_mujoco.md`와 `DECISIONS.md`에 남긴다.

CPU 실험은 Kaggle CLI로 실행한다. GPU 실험은 비공개 노트북을 실행 없이 저장하고 웹 Draft에서 사용자가 시작한다. 출력 포함 Quick Save 후 버전과 파일을 검증한다. [실행 방식 결정](DECISIONS.md)

## 기존 Phase 0 환경

로컬은 Ubuntu 24.04 LTS, Python 3.12, Intel i5-7500, RAM 16GB, GTX 1660 SUPER 6GB입니다. Kaggle Notebook은 `geekdele/so101-robot-learning`이며 메타데이터에 비공개, 인터넷 사용, `NvidiaTeslaT4`, Docker 이미지 다이제스트가 설정되어 있습니다. 노트북 내부 UI 메타데이터에는 CPU 및 인터넷 비활성 값이 기록돼 있어 실행 요청에는 `kernel-metadata.json`을 사용하고 GPU 할당은 런타임에서 확인합니다.

다운로드한 노트북은 MuJoCo 3.3.7, EGL 장치 0, 시뮬레이터 커밋 `4684f500b94d07194f2c860314c4e27cb9349e8c`에서 SO101Env를 리셋하고 두 카메라를 렌더링합니다. 관절 위치 명령과 사인파 모션을 실행하고 MP4를 생성합니다. 다운로드본 8개 셀의 실행 횟수와 출력은 비어 있습니다. 시뮬레이터의 행동은 관절 각도와 그리퍼의 0–100 열림 정도로 변환되며, `info["is_success"]`는 지정된 큐브가 모두 상자에 들어갔을 때 참입니다. [고정 시뮬레이터 소스](https://huggingface.co/lerobot/so101-tabletop-mujoco/raw/4684f500b94d07194f2c860314c4e27cb9349e8c/env.py), [MuJoCo 렌더링 문서](https://mujoco.readthedocs.io/en/3.3.7/programming/).

## 기존 Phase 0 실행 구조

`Kaggle CPU Notebook → 비공개 버전 출력 → Kaggle GPU 읽기 전용 마운트 → LeRobot 학습 → 검증된 클라우드 체크포인트 → 로컬 소형 산출물 수집`

CPU 게시물의 매니페스트는 에피소드 분석 및 GPU 입력 검증에 사용합니다. GPU 작업용 영수증에는 불변 Kaggle 버전, 설정, 페이로드 SHA-256, 전후 할당량을 남깁니다. GPU의 2장 할당과 학습에 쓰는 1장은 각각 기록합니다. Phase 0에는 Python 3.12에서 설치해 검증한 의존성 핀을 사용합니다. ACT는 Linux x86_64 Python 3.13, LeRobot 0.4.4, PyTorch 2.8.0 CUDA 12.6 및 전이 의존성을 별도 고정합니다. GPU 스모크는 Kaggle 이미지의 CUDA·PyTorch를 사용하고 LeRobot 계층을 따로 고정합니다. 통과 여부와 실제 환경은 실험 기록에서 확인합니다. [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), [LeRobot 학습 소스](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/scripts/lerobot_train.py), [PyTorch CUDA 빌드](https://pytorch.org/get-started/previous-versions/).

## 기존 Phase 0 운영 기록

통상적인 CPU 및 GPU 실험은 지속 권한에 따라 실행합니다. 주간 GPU 사용 상한은 90%이며 나머지 10%를 예비로 확보합니다. 초기 스모크는 10분, GPU 세션은 6시간으로 제한합니다. 같은 작업은 실패 원인을 수정한 뒤 최대 3회 재시도하며 원인이 반복되면 멈춥니다. 예산 초과, 유료 서비스, 영구 삭제, 비공개 자산 공개, 핵심 설계 변경, 실제 로봇 제어는 사용자 승인 대상입니다.

Phase 0은 A 세션 확인, B CPU 게시 및 새 오프라인 세션의 읽기 전용 마운트, C 두 T4의 PyTorch CUDA·EGL·ACT Forward/Backward, D 별도 GPU 세션의 100스텝 체크포인트 저장 및 복원 순서입니다. D는 검증용 체크포인트를 비공개 Kaggle Notebook Output으로 저장합니다. 새 Notebook이 출력 파일을 마운트하고 해시, AdamW 상태, Global Step을 대조한 뒤 101번째 업데이트를 수행합니다. 본학습은 이 검증 증거를 확인한 후 실행하고, 장기 작업에 필요한 중간 체크포인트는 비공개 Hugging Face 저장소에 보존합니다.

## 기존 시뮬레이션 중심 로드맵

| 단계 | 완료 기준 |
|---|---|
| 0. 시뮬레이터 | 고정 시드 리셋, front/wrist EGL 이미지, 관절 운동 및 정상 종료를 로컬과 Kaggle에서 확인 |
| 1. 공개 데이터셋 | 라이선스와 출처 확인, CPU 게시, 각 에피소드 길이와 행동 범위, 누락/중복, 카메라와 좌표계 분석, 분할 동결 |
| 2. 사전 학습 ACT | 고정 모델 리비전과 시뮬레이터의 카메라 키, 상태 및 행동의 차원·단위·주파수를 매핑해 시뮬레이션 롤아웃 |
| 3. Behavioral Cloning / ACT | 스텝 제한을 둔 ACT 학습으로 손실, 체크포인트 저장, 새 세션에서 재개를 확인한 뒤 검증 세트로 모델 선택 |
| 4. Diffusion Policy | 동일한 에피소드 분할, 시뮬레이터 시드와 정의로 ACT와 비교 |
| 5. 모방학습과 강화학습 | 모방학습 초기화 정책을 고정 기준선과 비교하고 성공·충돌을 함께 기록 |
| 6. Domain Randomization | 초기 오브젝트, 카메라와 물리 파라미터 조합을 바꾸고 학습과 겹치지 않는 시나리오를 평가 |
| 7. VLA | 언어 조건과 이미지/행동 스키마를 검증하고 같은 평가 과제에서 비교 |
| 8. 실기 배포 | 사용자와 별도 실기 계획을 수립하고 ROS 2 Jazzy 연동은 인터페이스 검증 이후 진행 |

훈련·검증·테스트에 중복 에피소드를 허용하지 않습니다. 같은 원본 수집 세션이나 증강 계열이 있으면 같은 쪽에 묶습니다. 통계는 훈련 에피소드에서만 계산하고 검증 정책의 선택 기준을 사전 정의합니다. 테스트는 최종 선택을 마친 뒤 고정 시드로 평가합니다. 학습 곡선과 검증 격차를 점검해 과적합과 과소적합을 구분합니다. [LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3), [ACT](https://huggingface.co/docs/lerobot/en/act).

## 평가 지표

| 지표 | 집계 |
|---|---|
| Task Success Rate | 성공 종료 에피소드 / 유효 롤아웃 |
| Grasp Success Rate | 물체를 잡아 사전에 정한 높이와 유지 시간을 충족한 에피소드 / grasp 측정 에피소드 |
| Collision Rate | 허용 접촉 쌍을 제외한 충돌이 한 번 이상 발생한 에피소드 / 충돌 측정 에피소드 |
| Episode Duration | 관측 스텝 / 제어 FPS와 벽시계 시간을 함께 기록 |
| Inference Latency | 워밍업 후 CUDA 동기화를 포함한 정책 호출 시간의 p50·p95와 정책 호출 간격 |
| Generalization Performance | 미학습 시나리오별 성공률과 기준 시나리오 대비 차이 |
| GPU Memory Usage | 작업 프로세스의 CUDA peak allocated / reserved bytes |
| Training Time | ACT 실행 시간, Kaggle 세션 보고 시간, 계정 quota 차이를 각각 기록 |

정책 평가 결과는 `evaluation/metrics.py`가 시나리오별로 집계합니다. 에피소드 로그 입력은 `scenario`, `seed`, `episode`와 선택적으로 `task_success`, `grasp_success`, `collision`, `duration_s`, `inference_ms`를 포함합니다. 비율은 유효 표본 수와 Wilson 95% 구간을 보고합니다. Phase 0 사인파 모션은 시뮬레이터 점검으로 기록하며 정책 지표에는 합산하지 않습니다.
