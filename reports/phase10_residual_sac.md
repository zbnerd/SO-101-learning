# Phase 10d 후속 · 같은 하강과 조임에서 PPO와 SAC 비교

[기존 PPO](phase10_residual.md) · [PPO 독립 안전 검증](phase10_residual_verify.md) · [SAC 구현](../research/phase10_residual_sac.py) · [비공개 Kaggle CPU v3](https://www.kaggle.com/code/geekdele/so101-phase10-residual/versions/3)

## 질문과 비교 조건

기존 실험에서 잔차 PPO는 성공한 하강 장면의 최대 패드 힘을 줄였지만 초기 평균 명령도 조임을 0.007rad 약화했다. 학습이 실제로 무엇을 바꾸는지 알려면 같은 기본 명령·초기 정책·탐색 조건에서 다른 학습 방법과 대조해야 한다. SAC는 이전에 적용한 행동도 다시 학습할 수 있어 새로운 물리 실험이 비싼 상황에서 유리할 수 있다. 반면 여기서는 독립 학습 시드당 의사결정 수가 작아 두 개의 가치 함수가 충분히 수렴하기 어렵다. 훈련 보상 외에 동결 후 검증의 전체 완료와 Strict, 인양 유지, 최대 힘, 밀림, 집게 내부 상대 이동, 소요 시간과 계산 비용을 본다.

| 항목 | PPO R과 SAC S의 공통 조건 |
|---|---|
| 장면 | Train 3500000~3500023, Validation 3501000~3501005 |
| 시드 | 161·263·397. 24개 장면을 세 번 사용하므로 72개의 서로 다른 배치는 아니다. |
| 정책 입력 | 동일한 13개 관절·기구학·관측 특징. 장면 정답은 채점에만 사용 |
| 관측 시점 | 하강 전·폐쇄 전 각 한 번. 이전 단계에서 보류하면 정책에 행동 기회가 없다. |
| 행동 | 관측 폐쇄축을 따른 중심 보정 ±0.45mm, 마지막 조임 완화량 0~0.014rad |
| 보상 | 엄격한 인양 유지 성공 $10-2\min(t/30,1)$, 일반 실패 −2, 실제 사고 −100. 추가 힘 비용 0 |
| 시간 | 30Hz 명령과 600Hz 감독. 훈련은 인양 유지에서 종료하고 전체 검증은 HOME에서 시작해 30초 내 복귀까지 확인 |
| 최적화 | 배치마다 장면 6개, 총 4배치, 배치당 정책 갱신 5회. Adam 학습률 0.007, 기울기 노름 0.5 |
| 통제 | 원안과 보정안의 경로·관절 한계·차분 속도·가속도·jerk, 파지와 안착 검사 유지. 모델 전환 복구 없음 |

`R`은 시간 비용만 넣은 PPO다. 이전 힘 비용 후보 W는 v2 재현성 대조만 수행한다. 저장 버전 v3은 v1·v2의 PPO 훈련 기록 144개와 R의 모델 해시를 다시 확인하고 v2의 `residual.pt`와 `residual_gate.json`을 보존한다. 이 안전 확인 파일은 R에만 해당한다. S는 별도 `S.pt`에 저장한다. 첫 배치 6장면 × 3개 시드에서 R과 S의 저장된 전체 적용 명령·센서·관절·물체 상태 해시가 모두 일치해야 하고 훈련 중 오접근·충돌·낙하·재접촉·과부하가 없어야 Validation에 들어간다. 같은 평가를 다시 보고 매개변수를 조정하지 않는다. S는 외란 및 최종 독립 평가에 투입하지 않는다.

## 왜 두 개의 Q 함수를 쓰나

$z=\mu_\theta(x)+0.65\epsilon$에서 $\epsilon$은 표준 정규 난수, $a=\tanh z$는 무차원 잔차다. 원래 PPO와 같은 13→16→1 정책과 0으로 초기화한 출력층을 사용한다. 열림량은 $0.007(1+a)$ rad로 계산한다. 고정 표준편차로 탐색 폭 차이를 줄였다. 평균 위치가 바뀌면 tanh 포화 때문에 실제 행동의 엔트로피도 바뀐다. 포화된 곳에서도 로그 확률을 계산할 수 있게 다음 항등식을 쓴다.

$$
\log\pi(a|x)=\log \mathcal{N}(z;\mu_\theta(x),0.65^2)
-2(\log 2-z-\operatorname{softplus}(-2z)).
$$

Q 함수 두 개는 각자 관측과 정규화된 행동 1개를 연결한 14→16→1 네트워크다. 각각의 과대 추정이 정책을 한 방향으로 유도할 위험을 줄이기 위해 두 예측 중 더 작은 값을 사용한다. 상태–행동–보상–다음 상태 전이 수를 $n$이라 두면, 입력은 각각 $[n,13]$, $[n]$, $[n]$, $[n,13]$이며 두 예측값은 $[2,n]$에 담긴다. 의사결정이 두 번이면 하강 보상은 0, 마지막 폐쇄 결정은 종료 점수를 받는다. 결정이 한 번뿐이면 해당 행동에 종료 점수를 연결한다. 결정이 없으면 성적표에만 기록한다. 한 에피소드의 마지막 상태를 다음 배치의 시작 상태와 연결하지 않는다.

$$
y=r+(1-d)\left[\min_i\bar Q_i(x',a')-\alpha\log\pi(a'|x')\right],
\quad
L_Q=\operatorname{mean}_{i,j}(Q_i(x_j,a_j)-y_j)^2 ,
$$

$$
L_\pi=\operatorname{mean}_j\left[\alpha\log\pi(a_j|x_j)-\min_i Q_i(x_j,a_j)\right].
$$

$d$는 과제 종료 여부다. $\gamma=1$로 실제 행동 경과 시간은 성공 시 시간 비용으로 반영한다. 첫 행동 뒤 살아 있는 경우에만 목표 Q 함수가 적용된다. 목표망은 초기 Q의 복사본에서 시작해 매 갱신 때 $\bar Q \leftarrow 0.95\bar Q+0.05Q$로 천천히 추종한다. 고정 $\alpha=0.2$는 로그 밀도 1단위의 가중치를 부분 성공과 일반 실패의 차이보다 작게 두려는 초기값이다. 자동 온도 조절과 탐색 분산 학습은 이 소규모 비교에서 제외했다.

PPO는 직전 수집 배치의 이득을 사용한다. SAC는 현재까지 수집한 같은 학습 시드의 모든 전이에서, 방금 추가된 수만큼 각 갱신마다 비복원 추출한다. 학습 자료의 총 노출량과 정책 갱신 횟수를 맞추면서 이전 상태를 다시 사용할 수 있다. 두 Q 함수와 목표망 계산 때문에 같은 연산량을 보장하지 않는다. 검증에서는 세 시드의 평균 $\mu$를 tanh에 통과시켜 명령을 생성하고 무작위 탐색을 중단한다. S의 `lower_value`와 `close_value`는 모델별 평균 행동의 최소 Q를 세 시드에서 평균한 값으로 PPO의 상태 가치와 의미가 다르다.

## 결과와 판단

[공통 조건과 동결 결과](../results/phase10-residual-v1/sac_protocol.json) · [환경과 버전 해시](../results/phase10-residual-v1/sac_run.json) · [SAC 훈련](../results/phase10-residual-v1/sac_train.csv) · [정책과 Q 손실](../results/phase10-residual-v1/sac_updates.csv) · [시드별 곡선](../results/phase10-residual-v1/sac_curves.csv)

v3에서 PPO 144회가 원본과 일치했다. SAC와 PPO의 첫 배치 18쌍도 전체 물리 기록의 해시가 일치했다. 두 방식 모두 총 72건 중 하강 직전까지 60건이 도달했다. 시드별 40회씩 총 120개 결정을 수집했고 12회는 대상 확인 단계에서 멈췄다. 대응하는 모든 장면의 초기 상태와 하강 진입 전 명령이 일치했다.

| 훈련 중 지표 | PPO R | SAC S |
|---|---:|---:|
| 전체 중 엄격한 부분 성공 | 59/72 | 57/72 |
| 진입 후 엄격한 부분 성공 | 59/60 | 57/60 |
| 학습 시드별 성공 수 | 20·20·19 | 19·20·18 |
| 장면당 보상, 시드 평균 ± 표본 표준편차 | 7.271 ± 0.272 | 6.956 ± 0.471 |
| 진입 시 평균 최대 패드 힘 | 2.056N | 1.991N |
| 진입 시 평균 조임 완화량 | 6.731mrad | 7.018mrad |
| 한쪽 접촉 경보 | 1 | 3 |
| 사고 | 0 | 0 |

초기 장면 3500000의 학습 시드 397에서는 두 방식 모두 한쪽 접촉 경보로 중단했다. SAC는 3500006의 시드 161과 3500019의 시드 397에서도 같은 사유로 실패했다. 해당 두 건에서 SAC는 PPO보다 마지막 조임을 각각 1.284mrad와 0.375mrad 더 약하게 조절했다. 하강 중심 보정도 함께 바뀌므로 조임 하나를 원인으로 확정할 수 없다. 훈련에서 추가 실패가 두 건 발생했으나 SAC가 새로 회복한 사례는 없었다.

![학습 시드 3개의 평균과 표준편차](../figures/phase10/residual/sac_training.png)

마지막 두 수집 배치는 대상 확인에 실패한 장면을 각 두 개 포함한다. 하강에 들어간 건수가 감소한 효과가 있으므로 곡선만으로 성능 퇴보나 수렴을 판단하지 않았다. 훈련 시드 간 변동은 세 시드의 표본 표준편차로 나타냈으며 72개가 독립 장면이라고 가정한 구간은 적용하지 않았다.

### 동결 후 전체 과제의 개발 검증

[검증 6회](../results/phase10-residual-v1/sac_validation.csv) · [FSM 전이](../results/phase10-residual-v1/sac_events.csv) · [동일 조건별 SAC−PPO 차이](../results/phase10-residual-v1/sac_pairs.csv) · [전체 및 조건부 지표](../results/phase10-residual-v1/sac_metrics.csv)

| 지표 | PPO R | SAC S |
|---|---:|---:|
| 전체 완료 및 Strict | 각 4/6 | 각 4/6 |
| 진입 후 인양 유지 및 완료 | 각 4/4 | 각 4/4 |
| 하강 중심 보정 | +0.00944mm | −0.03131mm |
| 조임 완화 | 6.871mrad | 6.688mrad |
| 최대 패드 힘 | 2.069N | 2.104N |
| 인양 전 최대 밀림 | 1.087mm | 1.088mm |
| 최대 상대 이동 | 0.533mm | 0.532mm |
| 시뮬레이션 완료 시간 | 28.433초 | 28.433초 |
| 하강 결정 / 폐쇄 결정 시간 | 2.47 / 1.29ms | 3.74 / 2.52ms |
| 전체 과제 보상 | 102.984 | 102.988 |

표의 물리량과 시간·보상은 정책 진입이 가능했던 같은 4건의 평균이다. 두 방식 모두 3501004와 3501005에서 명령 없이 출발을 보류했다. 전체 완료의 Wilson 95% 구간은 30.0~90.3%이며, 진입 후 완료는 51.0~100%다. 두 조건 모두 충돌·낙하·오접근·재접촉은 없었다. SAC가 적용한 보정량에 따른 비용이 작아 평균 보상은 약 0.004점 높았으나 실제 완료나 Strict를 추가로 얻지 못했다. 최대 힘은 네 배치 모두 SAC에서 0.034~0.035N 높았다. 초기 평균 7mrad와 가까운 값들이어서 환경에 따라 조임을 강하게 바꿀 수 있는지 추가 검증이 필요하다.

관측 벡터와 가치 계산을 포함하는 결정 시간은 같은 CPU 구성의 두 실행에서 측정했다. SAC가 동결 후에도 Q 함수 두 개를 계산하는 비용이 포함되며 호스트 차이도 남는다. 이 시간에는 물리 적분과 충돌 검사가 포함되지 않는다. v3 전체 경과 848.13초 중 PPO 두 조건을 복원하는 데 493.03초, SAC 훈련에는 263.53초가 걸렸다. 나머지 91.57초는 검증과 저장 등이다. PPO 시간에는 두 후보가 들어 있어 직접적인 속도비로 해석하지 않는다.

**이번 비교에서 SAC는 미채택이다.** 훈련에서 잔차 학습에 도달한 후의 부분 성공이 3.3%p 낮았고, 소규모 개발 검증에서 실제 완주 개선이 없었다. 작은 표본과 20회 정책 갱신으로 두 알고리즘의 일반적 우열을 정할 수 없다. S 가중치는 개발 검증까지 보존하되 위험 조건 전체 시험과 신규 120개 장면에는 사용하지 않는다. 다른 물체·다른 파지 범위·실기 제어와 독립적인 실패 복구 학습은 이번 결과로 검증되지 않았다.

## 재현과 보관

[Notebook 준비](../research/phase10_residual_sac_notebook.py) · [저장본 대조](../research/phase10_residual_sac_archive.py) · [요약과 그림](../research/phase10_residual_sac_report.py) · [검증 코드](../tests/test_phase10_residual_sac.py)

기존 PPO 버전과 가중치를 유지한다. `/kaggle/working/S.pt`에 세 SAC 모델이 있으며 `phase10_residual_sac.restore(path)`로 읽는다. `checkpoint_S_{0,1,2}_{0,1,2,3}.pt`에는 대상 Q 함수, 네트워크, Adam, 탐색 난수 상태, 전이 자료를 함께 저장한다. 원안과 보정안은 `proposals.zip`, 실적용 600Hz 명령은 `full.zip`, 30Hz 상태는 `replay.zip`에 있다. 가중치와 원자료는 비공개 Kaggle에 보존한다. 저장본 대조는 [10d 재현 절차](phase10_residual.md)로 기본 템플릿을 확보한 다음 아래 명령을 사용한다.

```bash
python3 research/phase10_residual_sac_notebook.py /tmp/sores/base /tmp/sores/sac
mkdir -p /tmp/sores/sacout
kaggle kernels pull geekdele/so101-phase10-residual/3 -m -p /tmp/sores/sacsrc
kaggle kernels files geekdele/so101-phase10-residual/3 --page-size 200 > /tmp/sores/sacout/files.txt
kaggle kernels output geekdele/so101-phase10-residual/3 -p /tmp/sores/sacout --page-size 200 --file-pattern '^(runtime[.]json|residual_gate[.]json|train[.]csv|updates[.]csv|sac_.*[.](csv|json)|replay[.]zip)$'
.venv/bin/python research/phase10_residual_sac_archive.py /tmp/sores/sac 3
.venv/bin/python research/phase10_residual_sac_report.py
.venv/bin/python -m unittest discover -s tests -p 'test_phase10_residual*.py'
```
