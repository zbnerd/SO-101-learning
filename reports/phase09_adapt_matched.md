# 9r-d·e 후속 · 합성 시연 5개와 17개의 실제 집게 위임

[5개 시연 최초 시험](phase09_adapt.md) · [입력 대조와 시연 규모](phase09_adapt_efficiency.md) · [비공개 CPU v3](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/3)

## 비교 목적

이전 여섯 배치에서 실물 초기화 뒤 합성 5개로 미세조정한 Diffusion은 4/6, 혼합형은 5/6을 완료했다. 합성만 학습한 같은 구조의 정책은 0/6이었다. 세 가지 질문을 나눴다.

1. 합성 시연을 17개로 늘려도 무작위 초기화와 실물 초기화 사이에 차이가 남는가?
2. 사전학습 가중치를 고정된 출발점으로 쓸 때 5개와 17개의 폐루프 성적이 다른가?
3. 같은 5개 합성 시연에서 실물 데이터를 미세조정 중에도 섞을 이득이 있는가?

비용을 맞춘 기준은 **같은 합성 관측 노출 수와 같은 갱신 횟수**다. 모든 프레임을 여러 차례 읽는 학습과는 구분한다. 시연 절감 여부를 판단할 완료율 목표는 앞서 [9r-e](phase09_adapt_efficiency.md)에서 제안한 80%다. 미통과 후보를 신규 배치의 실패로 바꾸지 않는다. 독립 평가 권한을 얻지 못한 조건에는 그 분포에서의 추정치가 없다.

## 학습 및 물리 조건

- [훈련 코드](../research/phase09_adapt_matched.py)는 [9n](phase09_scale.md)에서 사용한 동일 Train 접두 집합 5개 또는 17개와 별도 Validation 13개를 사용한다. 9p에서 사용한 별도 17개와 다르다. 시연 파일 해시와 에피소드 경계를 확인하고 입력·출력 표준화는 각 크기의 Train에서 다시 추정했다. `matched_training.json`에 각 시연별 노출 수와 순서 지문이 있다.
- 상단·손목 RGB [2,96,128,3]와 관절·과거 변위 54차원을 사용한다. 시드 43, AdamW, 학습률 0.0005, 가중치 감쇠 0.0001, 기울기 노름 상한 1, 합성 16행×48회다. 5개와 17개에서 분모가 달라져 같은 표본 인덱스를 강제하지 않는다. 한 크기 안에서는 같은 표본 순서와 확산 잡음을 사용한다. 무작위 초기화와 실물 전체 초기화에 동일한 합성 잡음 예측 MSE를 적용한다. 혼합은 같은 계산에 실물 8행을 더해 $L=(2L_\mathrm{sim}+L_\mathrm{real})/3$로 훈련한다. 혼합은 실물 384행과 연산량이 추가된다.
- [9q-g E](../research/phase09_payload_task.py)의 인식·경로·감독을 유지한다. 모델 권한은 6축 예측 중 집게 1축, 최대 50회다. 동일한 8개 행동 묶음의 첫 명령만 적용하고 30Hz마다 다시 예측한다. 기존 600Hz 물리, 단일 30초, 센서 안착·후퇴·HOME, Strict 및 안전 정지 판정이 그대로 적용된다. 9q-g A 및 9n 6축 정책과 다른 비교다.
- 개발 3301000~3301005는 이전 시연과 비교하는 회귀 조건이다. 새 좁은 범위 3303000~3303023은 원형·사각 통 각 12개다. 이전 9q-g Test와 10h의 120개와 분리했다. 매 조건은 HOME부터 독립적으로 진행한다. 시뮬레이터의 물체 정답은 사후 채점에만 사용한다. 동일 배치에서는 초기 물리 상태와 하강·폐쇄 직전 상태 및 그때까지 보낸 전체 명령 해시를 대조한다.
- [승인 규칙](../research/phase09_adapt_matched_gate.py)은 개발에서 의도하지 않은 충돌·낙하·오접근·후퇴 재접촉이 없고 최소 1개 완료를 요구한다. 5개 scratch는 v1 0/6으로 재학습 및 명령 예측 대조에만 포함했다. 사전에 무작위 재추첨·시간 연장·판정 변경을 제외했다.

## v3 재현 진단

기존 v1 모델 파일에는 학습 시간과 추론 시간이 함께 저장돼 있다. 원본 [v1 지문](../results/phase09-adapt-v1/pilot.csv)과 새 실측값으로 저장한 모델 해시를 분리했다. v3는 임시 디렉터리에서 파일명과 두 시간 필드만 v1과 맞춘 경우의 SHA-256도 비교했다. 기존 모델과 기록을 수정하지 않았다.

세 조건 모두 691개 검증 시점 중 시연 경계 두 개를 뺀 689건의 폐쇄 혼동행렬이 v1과 같았다. 하지만 6축 RMSE가 최대 약 $7.45\times10^{-8}$° 달라 동일한 시간 필드를 쓴 임시 해시도 모두 달랐다. 부동소수점 계산 순서의 영향은 가설이다. 파일에는 가중치 외에 통계와 점수도 있으므로 불일치가 가중치 차이인지 해시만으로 확정할 수 없다.

[개발 판정](../results/phase09-adapt-v1/matched_freeze.json)에서 5개 full 4/6, mix 5/6으로 이전 완료 수가 재현됐지만 검증 점수 및 이전 기록 완전 일치 요건을 통과하지 못했다. 두 조건 모두 v3 신규 배치에서 제외했다. 17개 scratch는 0/6으로 접촉 검증에서 모두 멈췄다. 실물 초기화 뒤 17개로 미세조정한 full만 5/6으로 승인됐다. 개발 24회 중 위험 사건은 없었다. [개발 CSV](../results/phase09-adapt-v1/matched_dev.csv)와 [훈련·검증 결과](../results/phase09-adapt-v1/matched_scores.csv)를 보존했다.

[노출 내역](../results/phase09-adapt-v1/matched_training.json)상 무작위 복원 추출로 실제 최적화에 사용한 고유 관측은 5개 709/4,298개, 17개 748/14,566개였다. 5개 시연에는 각각 130~182행, 17개 시연에는 35~55행이 배정됐다. 따라서 17개가 더 다양한 장면을 포함하지만 시연당 평균 노출 수는 153.6개에서 약 45.2개로 줄었다. [v3 비용](../results/phase09-adapt-v1/matched_runtime.json)은 총 608.48초, 모델 5개 학습 구간 합계 43.71초다.

폐루프 비교에는 5개 full의 원본 [v2 가중치](../results/phase09-adapt-v1/factor.json)와 mix의 원본 v1을 쓴다. full의 v1은 오프라인 검증만 했고, 같은 설정의 v2를 새로 학습해 개발 여섯 건을 실행했다. 아래 파일 해시 재현 시험의 원본은 둘 다 v1이다.

[v3 대응 기록](../results/phase09-adapt-v1/matched_reproduction.csv)에서 5개 full·mix 합계 12건의 이전 기록과 비교하면 완료·Strict·종료 상태가 12건 다 같았다. 600Hz 기록의 전체 파일 지문은 12건 모두 달랐고 최초 위임 RGB는 모두 같았다. 그 시점의 6축 예측 지문은 8건 일치했다. 첫 집게 명령 자체는 3301002 full에서 $2.98\times10^{-8}$ rad 차이가 났다. 50개 폐쇄 명령을 끝까지 비교한 최대 차이는 $4.89\times10^{-5}$ rad였다. 따라서 타이밍 메타데이터 차이 외에 실제 적용 명령에도 작은 차이가 있었다.

## 합성 시연 5개로 별도 재학습

v3 결과는 그대로 두고, 5개 시연에 관한 새 학습 모델을 별도 연구로 정의했다. 2026-12-19 08:50:10 KST에 v3의 신규 24개 실행 시작 전에 코드를 고정했다. 셀 SHA-256은 `5a500d083a791284afd73a8ca9a30790ebb4cb49901be61f28982e141b3e4225`다. [새 학습 코드](../research/phase09_adapt_matched_repeat.py)에는 v3 점수, 선별된 모델, 시연 17개의 학습 결과나 신규 배치 결과가 들어가지 않는다. 같은 실물 초기 모델과 9n Train 5개를 사용한다. v1의 가중치와 일치한다고 가정하지 않는다.

[별도 승인 규칙](../research/phase09_adapt_matched_replica.py)은 미리 정한 5개 full과 mix를 각각 다시 6개 개발 장면에서 검증한다. 각 조건의 완료가 1개 이상이고 위험 사건이 0이어야 같은 24개에서 비교할 수 있다. 단독 합성 scratch는 계속 진단용이다. v1 점수·해시와의 대조는 재현성 진단 전용이다. 재학습한 조건의 정확한 명칭은 `replica_full_5`와 `replica_mix_5`다.

[비공개 CPU v4](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/4)의 [개발 판정](../results/phase09-adapt-v1/matched_repeat_freeze.json)은 full 4/6, mix 5/6, 위험 사건 각 0으로 나왔다. 둘 다 신규 장면에 진입했다. [v4 검증표](../results/phase09-adapt-v1/matched_repeat_scores.csv)의 `sha256`은 실측값으로 저장한 실제 파일의 지문이다. 진단용 `timing_normalized_sha256`은 새 학습을 실행한 v3과 v4 사이에서 3/3 일치한다. 검증 오차까지 포함한 메타데이터 전체를 v1의 값으로 대입해 만든 임시 저장본도 v1과 0/3 일치했다. v4의 텐서 지문은 모델과 표준화 통계를 따로 계산했다. v1에 대응하는 텐서 단독 지문이 없어 어느 계층이 달라졌는지는 판정하지 못했다. v3와 v4의 5개 학습 full·mix 개발 궤적 지문은 12/12가 일치했다.

## 같은 24개 신규 배치에서 안착과 복귀 비교

[기존 고전 제어와 full 17](../results/phase09-adapt-v1/matched_new.csv), [새로 학습한 full 5와 mix 5](../results/phase09-adapt-v1/matched_repeat_new.csv), [조건별 결과](../results/phase09-adapt-v1/matched_new_rates.csv), [배치별 전환](../results/phase09-adapt-v1/matched_pairs.csv)을 함께 사용했다. 30초 안에 안착을 확인하고 HOME으로 돌아오는 비율의 분모는 출발 보류까지 포함한 24개다. 95% 구간은 배치를 단위로 계산한 Wilson 구간이다. 동일 장면에서 두 조건의 완료 여부가 다른 수를 $m$이라 할 때, 한쪽 방향으로 바뀐 수는 귀무가설 아래 $\mathrm{Binom}(m,0.5)$를 따른다고 보고 양측 정확 검정을 병기한다. 여러 쌍의 비교는 탐색용이다.

| 제어 | 인양 유지 | 최초 완료 | 복구 포함 | Wilson 95% | Strict | 평균 모의 시간 | 평균 계산 시간 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9q-g E | 23 | 17 | 20/24 | 64.1~93.3% | 19/24 | 24.99초 | 18.57초 |
| full 17 | 23 | 17 | 20/24 | 64.1~93.3% | 19/24 | 24.95초 | 19.28초 |
| 재학습 full 5 | 15 | 12 | 14/24 | 38.8~75.5% | 13/24 | 19.13초 | 15.23초 |
| 재학습 mix 5 | 21 | 15 | 18/24 | 55.1~88.0% | 17/24 | 23.18초 | 17.77초 |

학습 정책마다 23건×50개, 즉 1,150개 명령을 직접 적용했다. 집게 제어 후의 완료율은 full 17에서 20/23, full 5에서 14/23, mix 5에서 18/23이다. 96건 모두 위험 사건과 위임 실패 후 고전 집게로의 교체는 없었다. 초기 및 위임 직전 상태의 지문이 모두 일치했다. 완료율이 낮은 모델은 조기 정지가 많아 평균 시간이 짧아진다. [v4 비용](../results/phase09-adapt-v1/matched_repeat_runtime.json)은 총 562.78초, 모델 3개 학습 시간의 합은 32.43초였다.

시드 43에서는 검증 6축 RMSE가 full 5에서 0.2300°, full 17에서 0.2374°로 조금 커졌는데도 폐루프 완료율은 좋아졌다. [실제 집게 명령](../results/phase09-adapt-v1/matched_jaw.csv)과 [집단별 중앙값](../results/phase09-adapt-v1/matched_jaw_medians.csv)에서 full 5의 인양 유지 성공 15건은 마지막 목표각 0.2792 rad, 실패 8건은 0.2933 rad였다. 최고 패드 힘 중앙값은 각각 3.85 N과 1.49 N이었다. 여덟 번의 실패는 한쪽 접촉 6회, 접촉 없음 1회, 불안정 1회였다. 종단까지 덜 닫는 경향이 보인다. 각도만으로 접촉을 보장할 수 없고 이 값들은 사후 분석에만 썼다.

결론은 **합성 5개가 17개를 대체했다는 근거는 부족하다**는 것이다. 같은 예산으로 실물 초기화 후 5개 대신 17개를 학습하면, 완료가 6건 증가하고 이전 성공을 잃은 경우는 없었다. +25.0%p이고 양측 정확 검정은 $p=0.03125$였다. 5개를 유지하고 미세조정에 실물 데이터를 추가하면 +4건, −0건으로 +16.7%p였다. 이 차이의 $p=0.125$다. 소규모 여러 비교 중 하나이므로 17개의 우위도 새로운 학습 시드와 추가 배치에서 재확인할 필요가 있다.

3303011은 대상 확인에서 모두 멈춰서 집게를 학습 정책에 맡길 기회가 없었다. 3303005·3303007·3303017에서는 고전 및 full 17이 집었으나 운반 전에 하강 경로의 링크 간섭으로 보류했다. full 5는 3303007·3303017에서 파지 확인을 통과하지 못했다. mix 5는 이 두 사례에서 파지를 회복했어도 뒤의 계획 단계에서 멈췄다. 두 가지 5개 학습 조건 모두 3303002와 3303004에서 파지에 실패했다.

![독립 장면별 집게 동작과 전체 완료 비교](../figures/phase09/adapt/matched.png)

## 학습 시드가 달라져도 같은 효과가 나타나는가?

[비공개 CPU v5](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/5)에서는 학습 시드 47과 53을 추가했다. [추가 실험](../research/phase09_adapt_matched_seeds.py)은 개발 6개만 사용하고 신규 평가를 다시 열지 않는다. 기준 시드 43의 실제 실행 30건은 v1의 scratch 5·mix 5, v2의 full 5, v3의 scratch 17·full 17이다. v3·v4의 5개 재현 진단은 반복 수에 중복 산입하지 않는다. v5에서 2시드×5조건×6장면으로 60건을 더했다. 90건의 초기 상태와 하강·폐쇄 직전 상태, 그때까지 적용한 명령의 지문을 동일 장면 안에서 대조했다.

[집계 코드](../research/phase09_adapt_matched_repeats.py)는 학습 시드마다 완료 수를 6으로 나눈 $x_s$를 계산한다. $s$는 학습 시드다. 표에는 평균과 표본 표준편차를 적었다. [시드별 원자료](../results/phase09-adapt-v1/matched_by_seed.csv)와 [시드 간 차이](../results/phase09-adapt-v1/matched_seed_estimates.csv)에 $95\%$ 근사 구간 $\bar{x}\pm 4.303\,s_x/\sqrt{3}$을 기록했다. $s_x$는 시드 간 표본 표준편차다. 두 조건의 차이도 같은 시드 안에서 뺀 다음 계산한다. 정규성 가정과 자유도 2에 크게 의존해 음수나 100% 밖이 될 수 있다. 같은 개발 6개를 재사용하므로 신규 18개 배치에 대한 신뢰구간으로 해석하지 않는다.

[집게 동작 기록](../results/phase09-adapt-v1/matched_seed_jaw.csv)은 30 Hz 관측에서 두 패드가 동시에 0.15 N 이상인 첫 시점과 실제로 적용한 마지막 집게 명령, 그때의 개구 폭을 담는다. 정식 파지 허가에는 3프레임 접촉 지속 등 기존 9i 조건이 모두 필요하다. 집게 명령을 마지막까지 적용하지 못한 경우 개구 폭 중앙값에서만 제외하며 완료율 분모에 그대로 둔다.

| 초기화 및 학습 | 시드 43 | 시드 47 | 시드 53 | 완료율 평균(%) ± 표준편차(%p) |
|---|---:|---:|---:|---:|
| 무작위, 합성 5개 | 0/6 | 0/6 | 0/6 | 0 ± 0 |
| 실물, 합성 5개 | 4/6 | 5/6 | 5/6 | 77.8 ± 9.6 |
| 실물, 합성 5개와 실물 혼합 | 5/6 | 5/6 | 5/6 | 83.3 ± 0 |
| 무작위, 합성 17개 | 0/6 | 0/6 | 0/6 | 0 ± 0 |
| 실물, 합성 17개 | 5/6 | 5/6 | 5/6 | 83.3 ± 0 |

실물 초기화의 완료율 이득은 합성 5개에서 평균 +77.8%p, 17개에서 +83.3%p로 세 학습 시드에서 모두 나타났다. 실물 초기화 후 혼합하거나 합성을 17개로 늘린 추가 이득은 **시드 43의 개발 한 건에서만** 나타났다. 학습 시드 간 표준편차가 0이어도 새 장면의 불확실성은 크다. 예를 들어 5/6의 장면 단위 Wilson 95% 구간은 43.6~97.0%다.

추가로 갱신한 10개 모델은 [시드별 6축·집게 검증 오차](../results/phase09-adapt-v1/matched_seeds_scores.csv)와 [실제 개발 60건](../results/phase09-adapt-v1/matched_seeds_dev.csv)을 분리했다. 세 시드를 합쳐 개발 90건에서 위임한 명령은 각각 50개, 총 4,500개다. 위험 사건은 없었다. 무작위 초기화 36건은 모두 접촉을 확인하지 못했다. 마지막 패드 간격의 장면별 중앙값은 무작위 초기화에서 모델별 32.12~35.82 mm로 큐브 너비 28 mm를 넘었다. 실물 초기화에서는 27.49~27.68 mm였다. 실물 초기화 54건 중 시드 43의 full 5가 3301004에서 한 번 파지 불안정으로 정지했다. 남은 53건은 인양을 유지했고, 각각의 실물 초기화 모델에서 3301003은 하강 가능성 검사로 정지했다. Strict 완료는 full 5가 시드별 3·2·4건, mix 5가 4·3·4건, full 17은 4·4·4건이었다.

![개발 6개에서 학습 시드별 조건 비교](../figures/phase09/adapt/matched_seeds.png)

[학습 손실 비교](../results/phase09-adapt-v1/matched_training_windows.csv)는 같은 합성 잡음 예측 손실만 네 번씩 평균해 초기화 효과를 비교한다. 선은 3시드 평균, 음영은 시드 간 최솟값과 최댓값이다. 45~48회 갱신 구간 평균은 5개 합성에서 무작위 1.618, 실물 초기화 0.353, 혼합 0.340이었다. 17개 합성에서 무작위 1.764, 실물 초기화 0.588이었다. 이 값은 훈련 목적 함수 일부라서 모의 실험의 작업 점수와 구분한다.

![합성 잡음 예측 손실과 학습 시드 간 범위](../figures/phase09/adapt/matched_training.png)

[v5 실측](../results/phase09-adapt-v1/matched_seeds_runtime.json)은 총 659.66초다. 데이터 준비·훈련·검증·체크포인트 저장까지 209.89초, 물리 실험 및 결과 포장에 449.76초가 걸렸다. 모델을 초기화하고 갱신하는 구간만 더하면 103.90초다. v2는 모델별 훈련 초를 기록하지 않아 비교표에서 해당 필드는 비워 뒀다. v3~5 세 실행에서 개발 96건과 독립 평가 96건을 합쳐 총 192건, 노트북 안의 측정 구간 합계는 1,830.92초다. 시연 수·학습 시드 비교에 쓴 이전 개발 회귀 기록은 이 합계에 중복으로 넣지 않았다.

**판단** · 짧은 학습 예산의 한 축 제어에서 실물 초기화는 다음 비교의 기준으로 조건부 채택한다. 혼합의 추가 이득과 합성 시연 절감량은 추가 검증이 필요하다. 분포와 감독 조건을 고정하고 무작위 초기화와 실물 초기화가 모두 물리 검증을 통과하는 시연 수를 먼저 찾아야 한다. 완료율 80%를 처음 만족한 시연 수의 차를 절감량으로 계산하려 했지만, 이번 5개·17개 무작위 초기화는 모두 개발에서 탈락했다. [환산 보류 기록](../results/phase09-adapt-v1/matched_interpretation.json)의 절감량을 비워 둔 이유다.

## 원본 5개 혼합과 기존 합성 100개를 동일 장면에서 비교

[10h 독립 시험의 전이 T](../results/phase10-control-v1/decisions_trials.csv)는 v1의 `diffusion_mix.pt`를 실제로 마운트하고 SHA-256 `0b503d1ece331fdba2ef14bcd168bd93f330fefc12cf4bf701c6d20721052430`을 확인했다. [합성 I](../results/phase10-control-v1/imitation_trials.csv)는 기존 9n `diffusion_100.pt`를 사용했다. [고전 E](../results/phase10-control-v1/reference_trials.csv)는 앞의 두 방법에 공통인 팔 제어를 사용하고 집게도 고전 제어로 열고 닫는다. 3411~3414번대 독립 120건과 이번 3303번대 24건은 분리한다. 세 방법의 120개 장면 지문과 로봇 초기 상태가 일치했다. 하강 및 집게 위임에 도달한 사례의 직전 물리 상태·명령 지문도 같았다.

| 10h 제어기 | 학습 집게 명령을 보낸 배치 | 인양 유지 | 안착·HOME | Strict |
|---|---:|---:|---:|---:|
| E 고전 | 해당 없음 | 71 | 34/120 | 32/120 |
| I 합성 100 | 72 | 18 | 11/120 | 11/120 |
| T 실물 초기화와 합성 5개·실물 혼합 | 72 | 67 | 32/120 | 31/120 |

[동일 배치 전환](../results/phase09-adapt-v1/matched_integrated.csv)에서 I가 완료하고 T가 잃은 사례는 0건이고, 반대는 21건이었다. E와 비교하면 T는 3412010에서 시간 초과를 완료로 바꾼 반면 3411024는 접촉 불안정, 3411013과 3412024는 접촉 미확인으로 실패했다. 전체 성적은 E보다 두 건 낮다. 위임 전에 멈춘 48건에는 정책에 집게 동작을 맡길 기회가 없었다.

[중단 원인](../results/phase09-adapt-v1/matched_integrated_stops.csv)에서 위임한 72건의 차이를 좁힐 수 있다. I와 T는 각각 같은 72건에서 3,600개씩 집게 명령을 보냈다. I는 접촉 없음 44건, 불안정 7건, 한쪽 접촉 3건으로 54건이 실패했다. T는 접촉 없음 3건, 불안정 1건, 인양 역기구학 실패 1건으로 5건이 파지 확인 단계에서 정지했다. T에서 인양까지 성공한 67건 중 32건은 운반 경로 계획, 3건은 배치 공간 확인에서 멈췄다. 집게 성공의 증가분이 그대로 안착과 복귀로 이어지지 않은 이유다.

**같은 한 축을 제어할 때 실물 사전학습과 짧은 미세조정이 유효한 후보라는 근거**다. I와 T는 합성 시연 수 외에도 초기 가중치, 실물 혼합, 갱신 횟수와 학습 데이터 노출량이 다르다. 이 비교로 95%의 합성 시연을 절감했다고 결론내릴 수 없다. 특히 I도 합성 100개를 학습한 뒤 폐쇄축만 평가했다. 과거 9n의 전 축 자율 제어 0/30과 합치지 않는다.

## 코드와 재현

루트는 `/home/rokey/SO101-Robot-Learning/`이다. [조립기](../research/phase09_adapt_matched_notebook.py)는 v1·v2의 기존 모델을 불러와 덮어쓰지 않는다. 원본 지문과 검증 결과, 9n 시연 데이터 및 기존 실물 체크포인트를 참조한다. [저장본 검증](../research/phase09_adapt_matched_archive.py)에서 비공개 CPU 여부와 셀 일치, 검사된 출력 해시, 궤적과 명령 정합성을 확인한다. [그래프·통계 코드](../research/phase09_adapt_matched_report.py)에서 성공 및 Strict의 Wilson 95% 구간, 같은 배치의 개선·회귀, 집게 명령 오차를 계산한다. 시연과 가중치, 600 Hz 원본은 해당 비공개 노트북의 `/kaggle/working`에 남기고 통계와 30 Hz 기록만 회수한다.

| Kaggle 비공개 CPU | 실험 코드 | 실행 지문 | 30 Hz 기록 | 전체 600 Hz 원본 |
|---|---|---|---|---|
| [v3](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/3) | [합성 5·17](../research/phase09_adapt_matched.py) | [저장본](../results/phase09-adapt-v1/matched_run.json) | [72건](../figures/phase09/adapt/matched_replay.zip) | `/kaggle/working/matched_full.zip` |
| [v4](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/4) | [독립 학습 5](../research/phase09_adapt_matched_repeat.py) | [저장본](../results/phase09-adapt-v1/matched_repeat_run.json) | [60건](../figures/phase09/adapt/matched_repeat_replay.zip) | `/kaggle/working/matched_repeat_full.zip` |
| [v5](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/5) | [개발 반복](../research/phase09_adapt_matched_seeds.py) | [저장본](../results/phase09-adapt-v1/matched_seeds_run.json) | [60건](../figures/phase09/adapt/matched_seeds_replay.zip) | `/kaggle/working/matched_seeds_full.zip` |

모델은 버전마다 해당 `/kaggle/working/{label}.pt` 파일이다. `label`과 실측 파일 SHA-256은 각 버전의 `*_scores.csv`에 있다. 복원할 때 [기존 복원기](../research/phase09_adapt_roll.py)의 `restore("diffusion", path, sha256, split)`로 확인한다. [v3](../results/phase09-adapt-v1/matched_curves.csv), [v4](../results/phase09-adapt-v1/matched_repeat_curves.csv), [v5](../results/phase09-adapt-v1/matched_seeds_curves.csv)의 훈련 손실은 갱신마다 기록했다. 검증 오차는 48회 갱신 후 한 번 측정해 중간 검증 곡선이나 수렴 시점은 없다. 모든 실험은 CPU로 진행했다.

```bash
cd /home/rokey/SO101-Robot-Learning
T=$(mktemp -d)
kaggle kernels pull geekdele/so101-phase09-goal-viewer/1 -m -p "$T/base"
for v in 3 4 5; do
    K=geekdele/so101-phase09-adapt-pilot/$v
    name=matched
    opt=()
    if [[ "$v" == 4 ]]; then name=matched_repeat; opt=(--repeat); fi
    if [[ "$v" == 5 ]]; then name=matched_seeds; opt=(--seeds); fi
    python3 research/phase09_adapt_matched_notebook.py "$T/base" "$T/$name" "${opt[@]}"
    kaggle kernels pull "$K" -m -p "$T/${name}src"
    D="$T/${name}out"
    mkdir -p "$D"
    kaggle kernels files "$K" --page-size 180 > "$D/files.txt"
    kaggle kernels output "$K" -p "$D" --file-pattern "^${name}_(scores[.]csv|curves[.]csv|training[.]json|dev[.]csv|dev_steps[.]csv|dev_events[.]csv|freeze[.]json|new[.]csv|new_steps[.]csv|new_events[.]csv|runtime[.]json|replay[.]zip)$"
    .venv/bin/python research/phase09_adapt_matched_archive.py "$T" "${opt[@]}"
done
.venv/bin/python research/phase09_adapt_matched_report.py
.venv/bin/python research/phase09_adapt_matched_repeats.py
.venv/bin/python tests/test_phase09_adapt_matched.py
```
