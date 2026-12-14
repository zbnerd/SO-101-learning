# Phase 2. 실제 SO-101 자세와 행동 명령 군집화

## 목적과 가설

비슷한 자세와 제어 명령을 묶어 대표 표본을 찾고, 에피소드가 달라져도 군집의 거리 구조가 유지되는지 평가한다. Phase 1에서 5차원 PCA의 복원 손실이 두 관절에 집중됐다. 전체 복원 오차가 작아도 낮은 분산 방향 제거가 군집의 경계에는 영향을 줄 수 있다는 가설을 검증한다. 제어 명령은 개별 프레임의 행동 벡터로 비교한다. 궤적의 시간적 순서를 학습하는 것은 후속 Dynamics 연구에서 다룬다.

## 데이터와 형상

Kaggle에 보관한 Phase 1 분할과 Parquet 입력 해시를 확인한다. 시드 42로 에피소드당 최대 3프레임을 무작위로 뽑아 긴 에피소드의 표본 과대표집과 군집화 비용을 줄인다. 상태와 명령은 같은 프레임의 두 `[N, 6]` 행렬이다. 상태에는 Phase 1 Train 스케일러를 쓰고 명령의 평균·표준편차는 Train 명령 표본에서 적합한다. PCA 비교는 같은 상태를 `[N, 5]`로 바꾼다. 출력은 프레임별 군집 ID `[N]`와 군집당 실제 대표 자세·명령 `[K, 6]`이다.

## 알고리즘과 평가

- K-means는 군집 할당과 중심 평균 갱신을 교대로 적용해 `Σᵢ ||xᵢ − μ_{cᵢ}||²`를 줄인다. 할당이 고정되면 각 중심에 대한 미분은 `2Σ(μ − xᵢ)`가 되어, 0이 되는 중심은 해당 군집의 평균이다. MiniBatch K-means는 매 갱신 일부 프레임만 사용한다. `k = 2, 4, 6, 8, 12`에서 관성 곡선과 Validation 분리도를 함께 살핀다.
- GMM은 `p(x) = Σₖ πₖ N(x | μₖ, Σₖ)`로 각 군집의 비율, 평균, 공분산을 적합한다. EM의 E 단계에서 Bayes 규칙으로 프레임의 구성 요소별 소속 확률을 추정하고, M 단계에서 소속 확률을 가중치로 혼합 비율·평균·공분산을 갱신한다. 전체 공분산은 기울어진 자세 군집을 표현할 수 있지만 더 많은 파라미터와 수렴 반복이 필요하다.
- DBSCAN은 반경 `ε` 안에 자신을 포함해 12점 이상인 핵심점에서 시작해 연결된 밀집 구역을 확장한다. `ε`는 Train에서 12번째 이웃 거리의 50·70·85·95 백분위수로 정한다. Validation과 Test는 반경 안의 가장 가까운 **Train 핵심점**으로 할당하고, 핵심점이 멀면 미할당으로 둔다. 이미 학습한 군집에 점을 추가로 분류하는 확장이며, Validation에 다시 DBSCAN을 적합하는 방식과 다르다.
- Silhouette `(b − a) / max(a, b)`에서 `a`는 자기 군집 평균 거리, `b`는 가장 가까운 다른 군집의 평균 거리다. Davies–Bouldin 지수는 군집 내 산포가 중심 간 거리보다 작을수록 낮아진다. 미할당률의 영향을 반영해 Validation에서 `Silhouette − (1 − 할당률)`을 사용하고, 90% 이상 할당과 수렴을 선택 조건으로 둔다. 두 군집 미만이면 두 거리 지표를 계산하지 않는다.
- 각 입력의 Validation 선택을 고정해 Test를 평가한다. PCA 제거 효과는 상태 6차원에서 각 방법으로 선택한 설정을 유지하고 입력만 5차원으로 바꿔 비교한다. 점수 계산의 거리는 양쪽 모두 원래 표준화 6차원에서 계산한다. DBSCAN의 수치 반경은 같은 백분위수 규칙으로 다시 정한다.
- 중심까지의 거리 또는 DBSCAN 미할당은 수동 검토용 후보로 사용한다. 정상·비정상 정답이 없어 탐지 정확도 및 실기 안전 효과를 계산할 수 없다.

[scikit-learn 군집화](https://scikit-learn.org/1.6/modules/clustering.html) · [GaussianMixture](https://scikit-learn.org/1.6/modules/generated/sklearn.mixture.GaussianMixture.html) · [Silhouette](https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.silhouette_samples.html) · [Davies–Bouldin](https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.davies_bouldin_score.html)

## Kaggle 실측 결과

`geekdele/so101-phase02-clustering/1`에서 Phase 1 출력의 분할 SHA-256과 실데이터 입력 해시를 검증했다. Train 10,479프레임, Validation과 Test 각 1,311프레임을 사용했다. Kaggle CPU에서 후보 학습 및 평가에 22.61초, 프로세스 피크 RSS 587.96 MiB가 측정됐다. [Kaggle 실행](https://www.kaggle.com/code/geekdele/so101-phase02-clustering)

| Validation 입력 | 방법 | 설정 | Silhouette | Davies–Bouldin | 할당률 | 적합 시간 |
|---|---|---:|---:|---:|---:|---:|
| 관절 상태 | K-means | 2 | 0.3124 | 1.0725 | 100% | 73.4ms |
| 관절 상태 | MiniBatch | 2 | 0.3124 | 1.0725 | 100% | 19.4ms |
| 관절 상태 | GMM | 2 | 0.2273 | 1.4193 | 100% | 171.2ms |
| 관절 상태 | DBSCAN | ε=0.7473 | 0.2367 | 0.7198 | 84.59% | 448.2ms |
| 행동 명령 | K-means | 2 | 0.3007 | 1.1148 | 100% | 47.6ms |
| 행동 명령 | MiniBatch | 4 | 0.3020 | 1.5086 | 100% | 27.8ms |
| 행동 명령 | GMM | 2 | 0.2043 | 1.5810 | 100% | 136.4ms |
| 행동 명령 | DBSCAN | ε=0.6062 | −0.0625 | 0.9647 | 63.62% | 396.5ms |

자세 기준선 K-means와 MiniBatch는 Validation에서 동률이었다. 고정 선택 순서에 따라 K-means를 Test에서 평가했다. MiniBatch의 적합 시간은 같은 실행에서 73.5% 짧았지만, 군집별 비용과 성능의 재실행 변동은 측정하지 않았다. 행동 명령에서 MiniBatch의 Silhouette는 K-means보다 0.00129 높았고 Davies–Bouldin 지수는 더 높아져, 두 기준에서 우열이 일치하지 않았다. 모든 GMM 후보는 수렴했다. GMM의 타원형 분포 적합과 비교에 사용한 유클리드 거리 지표가 다른 목적을 최적화한다는 점이 성능 차이의 가능한 설명이다.

DBSCAN에서 여러 군집을 유지한 설정은 할당률 90%를 충족하지 못했다. 상태 반경을 늘려 Validation의 93.52%를 할당한 설정에서는 하나의 군집만 남았다. 행동 명령에도 같은 패턴이 관측됐다. 실험한 반경과 표본 분포에서의 결과이며, 별도의 밀도 설정이나 데이터 규모에 대한 일반화는 미검증이다.

| 최종 Test | 방법 | Silhouette | Davies–Bouldin | 할당률 | 예측 p95 |
|---|---|---:|---:|---:|---:|
| 관절 상태 | K-means 2군집 | 0.3121 | 1.0876 | 100% | 0.254ms |
| 행동 명령 | MiniBatch 4군집 | 0.3084 | 1.4674 | 100% | 0.223ms |

자세 K-means의 Train 표본·Validation·Test Silhouette는 0.3149·0.3124·0.3121이었다. 행동 MiniBatch는 0.2974·0.3020·0.3084였다. 이 표본에서는 큰 분할 간 격차가 없었고, 절대 분리도는 두 입력 모두 약 0.3에 머물렀다. 자세의 대표 두 표본은 Shoulder Lift가 −5.17과 −90.60, Elbow Flex가 24.24와 78.70인 원래 관절 스케일의 자세였다. 군집별 크기는 7,100과 3,379프레임이었다. 행동 명령의 대표 표본 네 개는 JSON에 있다.

같은 자세 K-means에 PCA를 넣으면 Validation Silhouette가 0.312409에서 0.312401로 변했다. GMM은 0.2273에서 0.2479로 올라 비교한 구성에서는 표현 변화 효과가 방법마다 달랐다. 이는 Validation ablation 1회 결과다. Train 중심거리 99백분위수로 Test에서 자세 6/1,311개와 명령 10/1,311개를 수동 검토 후보로 표시했다. 실제 고장·충돌은 확인하지 않았다.

## 채택과 한계

K-means를 대표 자세 탐색 기준선으로, MiniBatch K-means를 행동 명령 탐색 및 표본 규모 확장 후보로 조건부 채택한다. 낮은 절대 분리도와 한 번의 표본 추출을 고려해 작업 단계의 정답 라벨로 취급하려면 추가 검증이 필요하다. DBSCAN은 현 설정의 일반 군집 모델로 기각했다. 이 실험은 프레임 군집을 평가했으며 명령의 시간적 패턴과 실기 탐지 성능은 검증 범위 밖이다. Phase 3에서는 복원 기준을 유지하며 Autoencoder 잠재 공간이 PCA보다 적은 차원에서 정보를 보존하는지 평가한다.

[구현](../research/phase02_clustering.py) · [군집과 Elbow 그림](../figures/phase02/clustering.png) · [지표 및 대표 자세 JSON](../results/phase02-clustering-v1/clustering_summary.json) · [후보별 CSV](../results/phase02-clustering-v1/clustering_validation.csv)
