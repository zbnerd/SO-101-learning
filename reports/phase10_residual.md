# Phase 10d · 하강과 집게 폐쇄의 연속 잔차 PPO

[구간 제어](../research/phase10_residual.py) · [규약과 보상](../research/phase10_residual_spec.py) · [Kaggle 실행](../research/phase10_residual_run.py) · [외란과 복구](phase10_residual_fault.md)

## 어떤 오차를 줄일 수 있나

[9q-g 잔차 BC](phase09_payload_goal.md)는 하강에 도달한 59건에서 인양 유지 59건을 기록했지만 120건 중 전체 완료는 37건이었다. 인식·접근 전에 멈춘 장면은 하강이나 폐쇄 명령을 바꿔도 개선할 수 없다. 이번에는 **상위 계층이 이미 내려갈 위치를 결정한 다음**, 기존 9q-g E가 생성하는 동작의 두 매개변수를 조금만 바꿔도 밀림과 접촉력이 줄어드는지 검토한다. 전체 완료, 인양 유지, 힘, 거부 횟수를 따로 본다.

### 관측과 행동

- `DESCEND`와 `GRASP`에 진입했을 때 각각 한 번씩 결정한다. 최초 HOME부터 동일한 MuJoCo 장면을 사용한다. 접근 전에 멈추면 학습에 쓰이는 정책 전이는 0개다. 동일 시드의 출발 보류도 성적표에 남긴다.
- 13차원 관측은 엔코더 각도 6개(rad), 추정 큐브 중심 XY와 FK 패드 중심의 차이 2개(5mm로 나눔), 패드 높이(43mm 중심, 25mm 단위), 관측 폭(28mm 중심, 3mm 단위), 상대 축각의 두 배에 대한 사인과 코사인, 폐쇄 단계 여부다. 축의 π 회전 대칭을 반영한다. 사전 고정한 공학 단위를 사용하며 Test 평균·분산을 적합하지 않는다. 정답 위치나 접촉 상대 ID는 행동을 결정할 때 입력하지 않는다.
- 축을 정하는 팔 5관절과 집게 각도에 대해 고전 명령 $u^0$와 보정 명령 $u$를 별도로 생성한다. 하강은 원래 집게 축 중심 보정 1.4mm에 $\Delta b=0.45\tanh z$ mm를 더해 IK를 다시 푼다. 이때 $\Delta u=u-u^0$는 IK와 정지 프레임을 포함하는 48×6 행렬이다. 팔의 자세를 유지하고 목표 중심만 바꾸므로 가동 범위 한계에서 작은 위치 차이도 관절별로 다른 결과를 낼 수 있다.
- 폐쇄는 같은 상태에서 50×6 고전 명령을 다시 계산한다. 첫 32프레임과 팔 5축은 그대로 둔다. 마지막 조임의 목표 개구각에 $\Delta q=0.007(1+\tanh z)$ rad를 더한다. 다항식 보간과 정지 구간을 유지하며 조임을 약화하는 방향만 허용한다. 기존 조임보다 보정량이 크면 멈춘다. 마찰이 작은 물체를 놓치는 비용이 커질 수 있다.
- 원안과 보정안 모두 `arm.preview`에서 관절 범위, 30Hz 차분 속도·가속도·jerk와 관측 기반 충돌 검사를 통과해야 한다. 팔 5축의 각 상한은 2.01rad/s, 6.1rad/s², 80rad/s³이다. 6번째 축은 원안 대비 최대 차분량이 각 차수에서 증가하면 거부한다. 허가 이후에도 600Hz 물리 적분마다 기존 감독기가 계속 감시한다. 보정 전후와 실제 전달 명령을 저장하고 동일 적분 구간인지 검사한다. 보정 거부 시 고전 동작을 대신 실행하지 않는다.

### 학습

연속 행동 1개의 분포를 $\mathcal{N}(\mu_\theta(x),0.65^2)$로 정의한다. 행동을 제안하는 네트워크와 상태 가치를 예측하는 네트워크는 각각 13→16→1의 독립 MLP이고 은닉층은 tanh다. 마지막 행동층을 0으로 초기화하므로 초기 평균 명령의 하강 보정은 0mm, 폐쇄 보정은 0.007rad다. 이 비대칭 초기값도 고전 방식과의 차이에 들어 있다. 배치마다 6개 시드의 에피소드를 종료까지 수집한다. $\gamma=\lambda=1$로 각 결정의 실제 종료 점수 $R$에서 예측 가치 $V(x)$를 빼고 배치 내 표준화하여 $A$를 얻는다.

$$
\rho=\exp(\log\pi_\theta(z|x)-\log\pi_{\rm old}(z|x)),\qquad
L=-\operatorname{mean}\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)
+0.5\operatorname{mean}(V-R)^2 .
$$

동일 단계에서 고정한 단조 변환을 거치므로 확률비에서 야코비안이 상쇄된다. Adam 학습률은 0.007, 배치당 5회 최적화, 기울기 노름 상한은 0.5다. PPO는 길이가 최대 두 단계인 에피소드에서 직전 정책의 확률비를 직접 점검할 수 있다. SAC는 별도 경험 버퍼와 가치망 추정이 필요해 이번 소량 비교에서 제외했다. PPO의 우월성을 입증하는 비교가 아니다.

학습은 인양·유지 확인 후 운반 직전에 끝낸다. 9i 자격, 센서 기반 파지 승인, 양쪽 접촉, 인양 유지와 9j의 엄격한 유지 판정을 모두 통과해야 성공이다. 실패는 −2점, 사고는 −100점, 성공은 $10-2\min(t/30,1)-w\min(F_{\rm peak}/12,1)$점이다. $t$는 HOME부터 부분 과제 종료까지의 시뮬레이션 초, $F_{\rm peak}$는 최대 패드 힘(N)이다. 12N은 기존 모의 감시 상한이다. $w=0$과 $0.5$를 같은 시드에서 비교해 힘이 작은 행동의 이득과 유지 실패 위험을 함께 본다. 최대 보상 차이 0.5는 성공과 일반 실패 간 격차보다 작다. 학습 로그의 `segment_end`는 이 부분 과제의 의도된 중단이다. 전체 작업 평가에서는 기존 30초 제한과 Strict를 유지하고 부분 보상을 제거한다.

### 분할과 동결

| 용도 | 시작 시드 | 구성 |
|---|---:|---|
| Train | 3500000 | 좁은 범위 16개와 큐브 위치 변경 8개를 같은 순서로 반복 |
| Validation | 3501000 | 좁은 범위 4개, 큐브 위치 변경 2개 |
| 별도 외란 | 3502000 | 12개 조건 각 2개, 모두 좁은 범위 |
| 소규모 Test | 3503000 | 좁은 범위 6개, 큐브·통·양쪽 위치 변경 각 2개 |

통은 조건별 두 시드를 묶어 원형·사각으로 균형을 맞춘다. 학습 시드 161·263·397에서 각각 독립 학습한 모델의 평균 $\mu$로 평가하며 평가 시 무작위 탐색은 없다. 검증에서 E는 9q-g 고전 방식, G는 기존 잔차 BC, R은 시간 비용만 사용하는 잔차 PPO, W는 힘 비용도 포함한 잔차 PPO다. 전체 성공이 하나 이상이고 잘못된 접근·충돌·낙하·재접촉이 없을 때 후보가 된다. R과 W 중 전체 성공 수, Strict 완료 수, 유지 수, 낮은 평균 최대 힘 순서로 하나를 고른다. 이후 외란에서 위험한 진행이나 사고가 확인되면 잔차 PPO의 독립 평가를 차단한다. Test와 외란의 R은 동결한 후보를 뜻한다. 회귀 자료와 이번 시드·장면 지문이 겹치는지 따로 확인한다.

## 개발 검증과 선택

[Validation 24회](../results/phase10-residual-v1/validation.csv) · [상태 전이](../results/phase10-residual-v1/validation_events.csv)

| 정책 | 전체 완료 | Strict | 6개 장면 평균 최대 패드 힘 |
|---|---:|---:|---:|
| E 고전 제어 | 4/6 | 4/6 | 2.244 N |
| G 잔차 BC | 4/6 | 4/6 | 2.243 N |
| R 시간 비용 PPO | 4/6 | 4/6 | 1.380 N |
| W 시간·힘 비용 PPO | 4/6 | 4/6 | 1.426 N |

네 방식 모두 좁은 범위 4개 장면을 완료했고, 큐브 위치를 변경한 3501004와 3501005에서는 대상 확인 단계에서 명령 없이 멈췄다. 표의 평균은 이 두 건의 0N도 포함한 사전 동결 순위 지표다. 완료·Strict·인양 유지 횟수가 같아 평균 최대 힘이 가장 낮은 R을 골랐다. 3501003은 E와 G가 16,960 적분, R과 W가 17,260 적분으로 마쳤다. 같은 단계에 제어권을 줘도 잔차가 실제 후속 경로와 소요 시간에 영향을 줄 수 있으므로 완료 시각을 재측정한다.

### 정책이 실제로 바꾼 양

같은 물체를 잡은 4건에서 최대 패드 힘의 평균은 E 3.365N, G 3.365N, R 2.069N, W 2.139N이었다. E에서 R로 바꾸면 1.296N(38.5%) 감소한다. 인양 전 밀림은 평균 1.143→1.087mm로 4.9% 감소했지만, 집게 기준 변위는 0.505→0.533mm로 5.5% 증가했다. 시뮬레이션 시간은 28.308→28.433초다. R의 하강·폐쇄 결정은 각 1회로 관측 벡터 계산을 포함해 평균 2.47·1.29ms였다. IK와 충돌 검사는 따로 수행하므로 이 두 시간은 전체 제어 주기와 다르다.

R의 실제 폐쇄 보정은 평균 +0.00687rad다. 초기 평균인 +0.007rad에 가깝고, W의 평균은 +0.00650rad다. 힘을 줄이는 효과에는 폐쇄를 약하게만 조절할 수 있는 설계 자체가 포함된다. **동일한 상수 보정 대비 학습의 추가 효과는 미검증**이다. 힘을 줄인 대가로 마찰 여유도 작아질 수 있다. 4/6의 Wilson 95% 구간은 30.0~90.3%로 넓다.

### 학습량과 실패

[전체 Train](../results/phase10-residual-v1/train.csv) · [시드별 요약](../results/phase10-residual-v1/population.csv) · [배치별 보상](../results/phase10-residual-v1/curves.csv) · [손실과 PPO 확률비](../results/phase10-residual-v1/updates.csv)

| 후보 | 전체 부분 성공 | 하강 진입 후 성공 | 학습 시드별 성공 수 | 인양 전 중단 |
|---|---:|---:|---|---|
| R | 59/72 | 59/60 | 20·20·19 | 대상 확인 12, 한쪽 접촉 경보 1 |
| W | 57/72 | 57/60 | 19·20·18 | 대상 확인 12, 한쪽 접촉 경보 2, 불안정 1 |

24개 장면을 정책과 학습 시드만 바꿔 반복한 144회다. 24개 수집 배치에서 240개 정책 결정을 얻고 120회 최적화했다. 마지막 두 배치는 여섯 배정 중 네 건만 하강에 진입하여 보상이 떨어졌다. 동일한 검증 세트는 학습 종료 후에만 평가했으므로 곡선의 감소를 과적합으로 단정할 수 없다. 힘 비용을 추가했을 때 부분 성공은 2건 줄었고 완주율 이득이 없어 W를 채택하지 않았다.

![세 시드의 배치별 보상과 부분 성공 수 및 힘](../figures/phase10/residual/train.png)

### v1의 독립 평가

[개별 결과](../results/phase10-residual-v1/trials.csv) · [FSM 기록](../results/phase10-residual-v1/events.csv) · [동일 배치 전환](../results/phase10-residual-v1/paired.csv) · [전체와 조건부 비율](../results/phase10-residual-v1/rates.csv) · [측정 분포](../results/phase10-residual-v1/metrics.csv)

[외란 검증](phase10_residual_fault.md)에서 저마찰 1건이 기존 정지 기준을 통과하지 못해 v1의 독립 평가에는 E와 G만 진입했다. R은 이 시험을 수행하지 않았다.

| 범위 | 최초 완료 | 복구 포함 완료 | Strict | 하강 진입 후 유지 | 유지 후 완료 |
|---|---:|---:|---:|---:|---:|
| E | 2/12 | 4/12 | 4/12 | 5/5 | 4/5 |
| G | 2/12 | 4/12 | 4/12 | 5/5 | 4/5 |

양쪽 모두 3503000·2·3·4에서만 완료해 성공·실패 전환은 각각 0건이었다. 양쪽 전체 33.3%의 Wilson 95% 구간은 13.8~60.9%다. 8건의 중단 사유는 최초 관측 사각 3, 대상 확인 3, 재관측 장애물 1, 운반 전 하강 가능성 검사 거부 1이다. 12건 중 7건에는 하강 보정 기회가 없었다. 시험 전체에서 충돌·낙하·재접촉은 관측되지 않았다. 이 시험은 좁은 배치 6건을 포함한 소수 회귀용 기준선이며 별도 대규모 통합 평가에 합산하지 않는다.

![모든 시도를 분모로 계산한 v1 단계별 성공과 Wilson 95% 구간](../figures/phase10/residual/paired.png)

[실행 환경과 소스 해시](../results/phase10-residual-v1/run.json) · [학습 설정](../results/phase10-residual-v1/runtime.json) · [벽시계](../results/phase10-residual-v1/elapsed.json). MuJoCo 3.3.7, PyTorch 2.11.0+cpu, Python 3.13.18, 워커 3개에서 훈련 144회·검증 24회·외란 48회·시험 24회를 묶어 1,140.39초가 걸렸다. 이 240회에는 반복 시드가 포함된다.

## 재현과 자료 경계

[비공개 Kaggle CPU v1](https://www.kaggle.com/code/geekdele/so101-phase10-residual/versions/1)에서 실행한다. 먼저 저장된 [goal-viewer v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-viewer/versions/1) 템플릿을 `/tmp/sores/base`로 가져온다. 다음 명령에서 첫 두 줄은 소스 준비이고 나머지는 이미 저장된 출력과 코드를 검증하고 그림을 다시 만드는 과정이다. 기존 버전을 덮어쓰지 않도록 제출 동작을 포함하지 않았다.

```bash
kaggle kernels pull geekdele/so101-phase09-goal-viewer/1 -m -p /tmp/sores/base
python3 research/phase10_residual_notebook.py /tmp/sores/base /tmp/sores/train
mkdir -p /tmp/sores/trainout
kaggle kernels pull geekdele/so101-phase10-residual/1 -m -p /tmp/sores/trainsrc
kaggle kernels files geekdele/so101-phase10-residual/1 --page-size 200 > /tmp/sores/trainout/files.txt
kaggle kernels output geekdele/so101-phase10-residual/1 -p /tmp/sores/trainout --page-size 200 --file-pattern '^(runtime[.]json|elapsed[.]json|freeze[.]json|train[.]csv|updates[.]csv|validation[.]csv|validation_events[.]csv|fault[.]csv|fault_events[.]csv|trials[.]csv|events[.]csv|replay[.]zip)$'
.venv/bin/python research/phase10_residual_archive.py /tmp/sores/train 1
.venv/bin/python research/phase10_residual_report.py
.venv/bin/python -m unittest discover -s tests -p test_phase10_residual.py
```

[Kaggle 준비](../research/phase10_residual_notebook.py) · [버전 및 추적 검증](../research/phase10_residual_archive.py) · [요약 및 그래프](../research/phase10_residual_report.py) · [회귀 테스트](../tests/test_phase10_residual.py)

실험 원본 `/kaggle/working/full.zip`에는 600Hz 명령과 30Hz 상태가 있다. `proposals.zip`에는 고전 원안과 승인한 보정안이 있고 실행기는 승인된 각 명령을 실제로 전송한 모든 하위 시점과 대조한다. `checkpoint_{R,W}_{0,1,2}_{0,1,2,3}.pt`는 매 업데이트의 가중치·옵티마이저·난수 상태다. `R.pt`와 `W.pt`는 각각 세 모델을 포함하며 승인 후보 `residual.pt`는 `load_ppo(path)`로 읽는다. 파일 존재만으로 채택을 결정하지 않고 [동결 기록](../results/phase10-residual-v1/freeze.json)의 `eligible`을 확인한다. 가중치와 600Hz 원본은 비공개 Kaggle에만 보존한다. 저장된 [휴대용 재생본](../figures/phase10/residual/replay.zip)은 [장면별 해시](../results/phase10-residual-v1/replay.csv)를 확인한 30Hz 관절·물체·힘의 기록이다.
