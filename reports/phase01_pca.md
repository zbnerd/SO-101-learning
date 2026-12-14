# Phase 1. 실제 SO-101 관절 상태의 주성분 분석

## 연구 목적과 가설

실제 SO-101 관절 상태 여섯 값을 더 적은 선형 좌표로 표현할 때 복원 품질이 어느 정도 유지되는지 확인한다. 향후 자세 군집화와 비선형 Autoencoder의 비교 기준도 마련한다. 기존 분석에서 보고된 Shoulder Lift–Elbow Flex Pearson 상관계수는 −0.870이다. 두 관절의 동시 변화가 공유 축에 반영될 가능성은 있지만, 이 계수만으로 필요한 전체 잠재 차원이나 물리적 원인을 추정할 수 없다.

가설은 표준화된 6차원 상태에서 6개보다 적은 주성분으로 Train 분산 95% 이상을 보존하고, Validation 표준화 RMSE를 0.25 이하로 유지할 수 있다는 것이다. 이 문턱은 압축 표현을 비교하기 위해 실행 전에 정한 연구 기준이며 실기의 제어 허용 오차는 별도 검증 대상이다.

## 입력, 전처리, 데이터 흐름

Kaggle 분석본 v4의 35번째 셀은 정렬한 에피소드 ID를 영상 파일 보유 여부로 층화하고 시드 42로 두 번 분할한다. 첫 분할은 80/20, 두 번째 분할은 남은 에피소드를 50/50으로 나눈다. 표본마다 같은 에피소드의 프레임은 하나의 분할에만 속한다. 원래 셀에서 ID를 별도 파일로 저장하지 않았으므로 동일 코드를 재현한 뒤 에피소드·프레임·영상 후보 개수 전체와 비중복·완전 커버리지를 확인한다. 영상 후보는 두 파일의 존재 여부로 판단한다. PCA에는 영상, 행동, 작업 명령, 타임스탬프를 넣지 않는다. [기존 Kaggle 분석본](https://www.kaggle.com/code/geekdele/so101-robot-learning)

| 단계 | 형상 | 값의 의미 |
|---|---|---|
| Parquet `observation.state` | `[N, 6]` | 행은 프레임, 열은 메타데이터 순서대로 정렬된 관절 상태 |
| `episode_index` | `[N]` | 분할용 식별자 |
| `StandardScaler` | `[N, 6] → [N, 6]` | Train 평균을 빼고 Train 표준편차로 나눈 값 |
| 공분산과 주성분 계수 | `[6, 6]`, 선택 시 `[k, 6]` | 표준화 공간의 관절 간 공분산과 단위 직교축 |
| 투영과 역변환 | `[N, 6] → [N, k] → [N, 6]` | 축별 좌표를 계산하고 데이터셋의 원래 수치 스케일로 복원 |

Train에서 관절별 평균 `μⱼ`와 표준편차 `sⱼ`를 추정해 `zᵢⱼ = (xᵢⱼ − μⱼ) / sⱼ`로 변환한다. 분산이 0인 열은 scikit-learn의 스케일 1 처리 방식을 따른다. Validation과 Test도 같은 Train 평균과 스케일을 적용한다. 원래 수치 단위를 각도나 라디안으로 해석하려면 별도 검증이 필요하다. [StandardScaler 공식 문서](https://scikit-learn.org/1.8/modules/generated/sklearn.preprocessing.StandardScaler.html)

## 알고리즘과 수식 유도

1. 표준화 Train 행렬을 PCA 평균으로 한 번 더 중심화한 행렬을 `Zc`라 하면 공분산은 `C = Zcᵀ Zc / (n − 1)`이다. 단위 방향 `w`로 투영한 값의 분산은 `wᵀ C w`다.
2. `wᵀw = 1` 아래에서 투영 분산을 최대화한다. 라그랑주 함수 `wᵀ C w − λ(wᵀw − 1)`를 `w`에 대해 미분하면 `2Cw − 2λw = 0`이다. 따라서 첫 축은 가장 큰 고윳값에 대응하는 고유벡터다. 이후 축은 이미 고른 축과 직교한다는 조건 아래 다음 고윳값을 따른다.
3. 큰 고윳값부터 `k`개 고른 직교축을 열로 모은 `Wₖ`로 `T = Zc Wₖ`를 계산한다. 복원은 `T Wₖᵀ`에 PCA 평균을 더한 뒤 표준화를 역변환한다. 직교 투영의 피타고라스 관계에 따라 전체 제곱 크기에서 투영의 제곱 크기를 빼면 복원 잔차 제곱합이 된다. 투영 분산을 최대화하는 축을 고르면 표준화 Train 공간의 제곱 복원 손실이 최소화된다. 성분 `j`의 설명 분산 비율은 `λⱼ / Σλ`다.

6개 특성에 프레임이 많은 구조여서 `covariance_eigh`를 사용한다. PCA는 신경망과 달리 반복 최적화나 Epoch가 필요하지 않으므로 학습 곡선 대신 차원별 Train·Validation 재구성 곡선을 기록한다. 로딩 그래프에는 `components_`의 고유벡터 계수를 표시한다. 한 전체 축의 부호는 뒤집어도 같은 부분공간을 나타낸다. [PCA 공식 문서](https://scikit-learn.org/1.8/modules/generated/sklearn.decomposition.PCA.html)

## 실험 방법과 판단 기준

- 평균 자세 기준선은 모든 프레임에서 Train 관절 평균을 재출력한다. 동일 차원의 관절 선택 기준선은 Train 원시 분산이 큰 관절 `k`개를 유지하고 나머지 열을 Train 평균으로 복원한다. 같은 용량의 관절 선택과 선형 결합을 비교한다.
- 표준화 적용 PCA와 미적용 PCA를 같은 `k = 1, …, 6`에서 비교해 표준화의 영향을 확인한다. 양쪽을 Train 스케일 기준으로 평가하므로 큰 범위의 관절이 집계 지표를 지배하는 효과를 줄인다.
- 주 평가 지표는 `sqrt(mean(((x − x̂) / s_train)²))`다. 프레임과 관절을 동일 가중치로 집계하고 각 관절의 원래 수치 스케일 RMSE를 함께 남긴다. 평균 자세 대비 개선율은 `100 × (기준선 RMSE − PCA RMSE) / 기준선 RMSE`다.
- Train 누적 설명 분산 95%와 Validation 표준화 RMSE 0.25를 모두 만족하는 최소 `k`를 고정한 뒤 Test를 한 번 평가한다. Test에는 선택 모델과 두 기준선만 포함한다. 2D·3D 그림은 Train의 시드 42 고정 표본을 사용한다.
- 학습 시간은 스케일러와 PCA 적합 시간, 추론 시간은 준비 호출 후 단일 프레임을 표준화하고 투영하는 CPU 호출 시간, 메모리는 실행 프로세스의 최대 RSS다. 30Hz 실기 루프의 센서 입력, 정책 계산, 통신 및 구동은 별도 측정 대상이다.

구현은 [phase01_pca.py](../research/phase01_pca.py), 실행은 [비공개 Kaggle CPU](https://www.kaggle.com/code/geekdele/so101-phase01-pca)에서 수행한다. Parquet의 두 프레임 필드는 행 배치로 읽고, 영상은 디코딩하지 않는다. [LeRobot v3 파일 구조](https://huggingface.co/docs/lerobot/en/porting_datasets_v3), [PyArrow ParquetFile](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html)

## 실측 결과

`geekdele/so101-phase01-pca/1`이 Kaggle CPU에서 완료됐다. Train 3,493개 에피소드·1,974,306프레임·영상 후보 34개, Validation 437개·250,168프레임·5개, Test 437개·241,469프레임·4개가 확인됐다. 기존 집계의 9개 값이 모두 일치했고, 집합의 비중복과 전체 에피소드 커버리지를 검증했다. 재현한 고정 ID는 버전 1 출력의 `phase01/episode_split.json`에 보관했다. 기존 분석본에 저장된 원시 ID 목록은 없으므로, 동일 코드를 확인하고 같은 입력에 재실행한 결과를 고정한 것이다. 모델 파라미터 `phase01/pca_parameters.npz`도 해당 Kaggle 출력에 보관했다.

원시 Train 표준편차는 `gripper.pos` 11.05에서 `elbow_flex.pos` 40.60까지 차이가 났다. 표준화 후 Train 평균은 모든 열에서 0과의 차이가 `8 × 10⁻¹⁴` 미만이고 표준편차는 1이었다. 같은 변환 후 Validation 표준편차는 0.995–1.048이었다. 그리퍼 Train 최댓값은 자기 평균보다 7.39 표준편차 위에 있었다. 다른 관절과 동등한 분산 기준으로 PCA에 들어갔지만 이 값의 출처나 이상 여부는 별도 궤적 분석이 필요하다.

| k | Train 누적 설명 분산 | 표준화 PCA Train RMSE | 표준화 PCA Validation RMSE | 원시 PCA Validation RMSE | 관절 선택 Validation RMSE |
|---:|---:|---:|---:|---:|---:|
| 1 | 40.99% | 0.7682 | 0.7855 | 0.8000 | 0.9270 |
| 2 | 59.09% | 0.6396 | 0.6490 | 0.6818 | 0.8331 |
| 3 | 75.10% | 0.4990 | 0.5132 | 0.5392 | 0.7266 |
| 4 | 89.75% | 0.3202 | 0.3280 | 0.4152 | 0.5871 |
| 5 | 98.49% | 0.1229 | 0.1232 | 0.2928 | 0.4174 |
| 6 | 100.00% | ≈0 | ≈0 | ≈0 | 0 |

두 선택 기준을 처음 만족한 `k = 5`를 고정했다. Validation에서 표준화 PCA의 RMSE는 원시 PCA보다 57.92% 낮았다. 원시 PCA의 5차원 그리퍼 복원 오차는 7.77, 표준화 PCA에서는 0.45였다. 원시 스케일의 제곱오차를 줄이는 과정에서 분산이 작은 그리퍼 방향이 덜 보존됐다는 해석과 일치한다. 이 선택이 모든 관절의 원시 RMSE를 줄이지는 않았다. Shoulder Lift와 Elbow Flex에서는 원시 PCA의 오차가 더 작았다.

| Test 모델 | 보존 차원 | 표준화 RMSE | 평균 자세 대비 감소 |
|---|---:|---:|---:|
| 평균 자세 | 0 | 0.988525 | 기준선 |
| 관절 선택 | 5 | 0.384774 | 61.08% |
| 표준화 PCA | 5 | 0.121032 | 87.76% |

같은 5차원 관절 선택보다 Test RMSE가 68.54% 낮았다. PC1에서 Shoulder Lift와 Elbow Flex의 계수는 각각 +0.5874, −0.5867이다. 기존 음의 상관관계와 같은 방향의 관측이며 관절 간 물리적 인과를 확정할 근거는 아니다. 5차원 PCA의 Test 원시 RMSE는 관절 순서대로 0.232, 8.033, 8.475, 0.778, 0.386, 0.439였다. 유실된 PC6의 계수가 Shoulder Lift와 Elbow Flex에서 각각 +0.676, +0.704로 커서 이 두 관절의 잔차가 상대적으로 크다는 결과와 부합한다.

4차원은 Train과 Validation에서 모두 오차 목표를 넘었다. 이 기준에서는 차원이 부족한 표현이다. 5차원의 Validation–Train RMSE 차이는 0.00035였고 Test에서도 비슷한 오차가 관측됐다. 고정 분할 안에서 큰 일반화 격차는 관측되지 않았다. 프레임 가중 집계여서 긴 에피소드가 지표에 더 크게 반영되고, 수집 환경·물체·세션 홀드아웃에 대한 일반화와 행동 예측·제어 성능은 별개의 검증이 필요하다.

| 자원 | Kaggle 실측 |
|---|---:|
| 입력 검증 및 로드 | 6.814초 |
| 표준화 및 PCA 적합 | 0.450초 |
| 원시 PCA 적합 | 0.082초 |
| 1프레임 표준화·투영 p50 / p95 | 0.228 / 0.256ms |
| 실행 프로세스 최고 RSS / 전체 실행 시간 | 732.64 MiB / 13.043초 |

실행 환경은 Python 3.13.18, NumPy 2.1.3, scikit-learn 1.6.1, PyArrow 23.0.1, Matplotlib 3.10.0과 BLAS 스레드 2개다. 적합과 최종 평가를 완료했다. Kaggle HTML 변환에서 발생한 이스케이프 경고는 지표 저장 이후에 발생했고 완료 상태와 출력 7개를 확인했다. [실행 버전의 PCA 문서](https://scikit-learn.org/1.6/modules/generated/sklearn.decomposition.PCA.html), [실행 버전의 StandardScaler 문서](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.StandardScaler.html)

## 채택과 다음 실험

5차원 표준화 PCA는 시각화와 Autoencoder의 선형 복원 기준선으로 조건부 채택한다. 군집화의 기본 입력은 6차원 표준화 상태를 유지하고 5차원 입력에서 작은 분산 방향을 제거하는 효과를 별도로 비교한다. 실기 제어에서 압축 상태를 채택하려면 관절 단위·한계, 전체 30Hz 루프 지연, 파지·배치의 성공과 충돌을 별도로 검증해야 한다. [채택 기록](../DECISIONS.md)

[설명 분산과 로딩](../figures/phase01/variance_and_loadings.png) · [Train 2D·3D 투영](../figures/phase01/train_projection.png) · [재구성 곡선](../figures/phase01/reconstruction.png) · [지표 JSON](../results/phase01-pca-v1/pca_summary.json) · [차원·관절별 CSV](../results/phase01-pca-v1/reconstruction.csv)
