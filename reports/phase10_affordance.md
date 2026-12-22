# Phase 10.4 확장 · 10.5 행동별 성공 예측 · 10.6 능동 관측

2026-12-22 · `phase10-affordance-v1` · [전체 산출물 및 비공개 버전](phase10_affordance_index.md) · [실험 계획](phase10_rpl.md) · [결정](../DECISIONS.md)

**관측이 부족한 상태에서 다음에 어디를 보면 큐브와 통을 모두 확인할 수 있을까?** 시점을 추가하는 효과, 첫 요청 순위를 학습하는 효과, 한 번 더 기회를 주는 효과, 실패 이력으로 순서를 바꾸는 효과를 분리했다. 판정은 정적 단독 큐브와 빈 통의 동시 확인까지다. 이 연구의 성공 횟수로 파지·경로 승인·작업 완료·Strict를 추정하지 않는다.

## 근거와 사용 경계

요청 기준 [fe1e291](https://github.com/zbnerd/SO-101-learning/commit/fe1e291) 다음 커밋 [901557a](https://github.com/zbnerd/SO-101-learning/commit/901557a)가 착수 시 main이었다. [과거 원장 집계와 SHA-256](../results/phase10-affordance-v1/analysis/archives.json)을 먼저 확인했다.

|자료|입력과 측정 대상|사용 범위|
|---|---|---|
|[10b](../results/phase10-observation-v1/options.csv) 788행|30차원 관측, 이산 행동, 보상, 확인, 스텝, 거부 이유. Train 432, Validation 136, Test 220행|고정 4개 행동에 한해 80장면 320행으로 학습하고 24장면 96행으로 검증. Test 제외|
|[기존 10.4](../results/phase10-rpl-v1/paths/paths.csv) 80건|관측·적용 명령 참조, 결과, Strict. 물리 성공 42, 미완료 2, 미실행 20, 계획 거부 10, 안전 정지·예산 각 3|실행 여부별 라벨 설계. 관측 정책의 훈련 표본에서 제외|
|[9y 경로](../results/phase09-redesign-v1/route_candidates.csv) 420건|순위, 차수, 기각. 운반 외곽 282, 안착 링크 90, HOME 48|사후 분석. 물리 실패로 변환하지 않음|
|[Whole-Mix](../results/phase10-loop-v1/analysis/cases.csv) 480회|종료 사유 중 target_scene 91, blind_zone 38, blind_sweep 2, bin_occluded 55, destination_lost 8|사후 집계만 허용. 마지막 사유는 인양 후 재인식 문제라 이번 HOME 평가에서 관측할 수 없음|
|[실물 사전학습](../results/phase10-rpl-v1/reuse/reuse.json)|4,367개, 2,465,943프레임, 상단·손목 RGB와 관절·명령·지시. BC·ACT·Diffusion 1 epoch, 9,793 step|기존 BC 인코더만 동결해 상단 RGB 비교군에 사용. 전처리 캐시를 다시 복제하지 않음|
|[Whole-Mix 가중치](phase10_loop.md)|통 한 클래스 마스크와 신뢰도|기존 YOLO와 FSM·TAMP는 그대로 보존. 이번 분기에서 YOLO를 호출하지 않아 그 특징은 학습에서 제외|
|[PPO](../research/phase10_ppo.py)와 [Contextual Bandit](../research/phase10_choice.py)|관측 1회 후 종료하는 PPO와 GRASP 단계의 이산 제어기 선택|10b Validation의 기존 PPO 선택을 대조. 과거 파지 선택기의 라벨과 관측 라벨을 섞지 않음|

## 10b 재현과 행동의 차이

제공받은 `/home/rokey/Downloads/SO101_Phase10_ViewPolicy.ipynb`의 내장 표를 원본과 행별로 대조했다. [실행본의 입력 지문](../results/phase10-affordance-v1/aff-pilot/runtime.json)과 [조건별 점수](../results/phase10-affordance-v1/aff-pilot/selection.csv)를 보존했다. 첫 비교와 병행해 신규 수집 코드를 작성했고 두 학습 표본은 합치지 않았다.

|검증 24장면|Top-1|상단 대비 신규 / 손실|
|---|---:|---:|
|상단, 융합, 기존 상태 규칙 각각|14|0 / 0|
|Y −170 mm 우선|14|1 / 1|
|Y +170 mm 우선|12|1 / 3|
|기존 sparse PPO seed 43, 로지스틱 회귀 각각|15|1 / 0|
|MLP 43·101·269와 세 모델 평균 각각|14|1 / 1|
|ExtraTrees 256개, 최소 잎 2|13|0 / 1|

네 행동 중 최선도 16/24다. 8장면은 순위를 바꿔도 복구할 수 없었다. [예측표](../results/phase10-affordance-v1/aff-pilot/forecast.csv)에서 3402002는 −170 mm만 성공했고 회귀가 맞혔다. 3402023은 +170 mm만 성공했고 회귀는 융합을 골라 실패했다. [96건의 ROC-AUC](../results/phase10-affordance-v1/aff-pilot/quality.csv)는 ExtraTrees 0.958, 회귀 0.950이지만 한 장면 내 최선의 관측을 찾는 지표는 다른 순서를 보였다. 기존 팔 분기 48건 중 초기 거부 34, 회전 경로 거부 8, 실제 분기 6건에서 확인 4, target_scene 1, target_not_observed 1이다.

## 새 장면, 저장과 복제

[할당](../results/phase10-affordance-v1/allocation.json)에서 2,339개 결과 파일의 시드와 장면 지문을 대조했다. 기존 위치·큐브·통·양쪽 무작위화 각 125장면을 Train 100, Validation 25로 나눴다. Train의 원형·사각은 각각 200, Validation은 각각 50이다. 홀수인 군별 검증 표본은 12대 13의 방향을 교차했다. 개발 8장면, 난조건 12종 각 2장면은 별개다. [독립군 동결](../results/phase10-affordance-v1/freeze.json) 시 2,399개 파일과 예약 범위를 대조했다. 4641~4644 계열은 조건별 30장면, 통별 15장면이다. 10.14의 예약은 사용하지 않았다.

첫 8장면은 노트북 내부 61.51초, 28,613,234바이트였다. 이어 3개 비공개 CPU 작업으로 500장면 4,500개 관측 분기, 팔 사전 검사 2,000건과 9y G 500회를 얻었다. [작업별 계측](../results/phase10-affordance-v1/analysis/collection.csv)에서 분당 23.85~28.17장면, 압축 원장 1,780,335,533바이트(장면당 약 3.56 MB)다. 노트북 대기·저장 시간은 별도다.

- [수집 코드](../research/phase10_aff_capture.py)는 동일 장면에서 초기 mjSTATE_INTEGRATION을 저장하고 복제본마다 완전 일치를 확인한다. 배치 지문과 부모 상태 해시 쌍으로 식별한다. 통 위치 등 모델 속성이 달라 동일 적분 상태 해시만으로 장면을 식별할 수 없다. 독립 대안은 단일 실행 도중 되감지 않는다.
- `branches/<seed>/record.npz`에 로봇 상태, RGB, 깊이, 빈 작업대 기준, 카메라 원점·회전·수직 화각, 사건과 복원 상태를 압축한다. 정지 상태의 공통 RGB와 기준 영상은 참조한다. 깊이 프레임은 노이즈까지 따로 남긴다. 참값은 별도 teacher 키, 적분 상태는 restore 키다. 학습은 features와 허용된 관측 응답 및 top_rgb만 읽는다. 교사용 좌표·시드·정답 ID는 특징에서 배제한다.
- 정지 관측의 시뮬레이션 시각은 0초이며 계산 시간은 ms다. actions.csv의 episode, scene, parent, action, state_id, before, features, after, selected와 단계별 steps.csv의 next_state를 연결한다. 같은 시각의 대안이라 다음 상태는 관측만 바뀐다. 부모와 행동을 함께 조인한다. 확장 요청, 실제 선택된 영상과 중단 사유는 구분한다.
- 9y G는 별도 복제본에서 ESTIMATE_POSE 진입까지 수행한다. 500장면 중 5장면에서 LOOK으로 3,800 물리 스텝을 적분했다. 600 Hz 물리, 30 Hz 명령, 30초 제한과 기존 감독기를 유지한다. 293건 확인, target_scene 117, blind_zone 74, blind_sweep 2, 나머지 14건이다. 거부와 미실행에 물리 실패 라벨을 붙이지 않는다.
- 장면별 임시 디렉터리에 기록하고 재개방 후 원자적으로 이름을 변경한다. 같은 작업 공간에 남은 정상본은 설정·파일 해시 확인 후 재사용한다. 모델은 서명과 파일 지문을 검증해 복원한다. 세션 자체가 사라지면 저장 출력의 재연결이 필요하다. 학습 중간의 개별 나무나 L-BFGS 반복은 복원하지 않는다.

## 10.5 관측 행동별 확률과 비용

[관측 벡터](../research/phase10_aff_views.py) 한 행은 6관절 위치(rad), 6속도(rad/s), TCP 3위치(m), 그리퍼 쿼터니언 4성분, clear 여부, 기준 영상의 60 mm 이상 차폐 비율, 두 높이층(43~55, 24~32 mm)의 점 수/1,000 및 평균 X·Y(m)×4 각 3개, occluded·uncertain·거부 표시 3개다. 빈 층의 좌표는 0, 개수로 결측을 구분한다. HOME은 고정돼 관절별 일반화는 판정할 수 없다.

[학습기](../research/phase10_aff_train.py)는 X(400×30)를 Train 평균과 표준편차로 표준화한다. Y(400×9)는 행동별 이진 결과 두 종류다. 목적지는 승인된 통 형상 일치와 XY 오차 10 mm 이하, 동시 확인은 대상 확인에 더해 큐브 XY 오차 10 mm 이하까지 요구한다. 3차원 전체 정확도나 안전한 접근을 뜻하지 않는다. 한 행에서 여러 행동이 성공할 수 있어 독립 확률을 사용한다.

- 로지스틱 회귀는 행동 j의 확률을 σ(wⱼᵀx+bⱼ)로 둔다. 관측된 y의 음의 로그 가능도 −y log p−(1−y)log(1−p)에 L2 정규화를 더한다. 기본 C=1, 최대 1,500회다. 단일 클래스면 상수로 둔다.
- ExtraTrees는 무작위 분할의 잎별 양성 비율을 192개 나무로 평균한다. 작은 잎에 의한 극단 확률을 줄이기 위해 최소 3표본으로 고정했다. 비용은 별도 회귀 128개 나무, 최소 잎 5로 행동별 실제 관측 계산 ms를 예측한다. 기본 위치와 계산량이 다른 장면을 섞은 오차도 보고한다.
- MLP는 30→16(tanh)→9(sigmoid), 다중 이진 교차 엔트로피, L-BFGS, α=1, 최대 1,000회, seed 43이다. 영상 결합은 실제 BC의 상단 RGB를 128×96으로 축소하고 (RGB/255−0.5)/0.25를 적용한다. 동결된 [BC 인코더](../research/phase09_real_models.py)의 64차원을 더해 94→16→9로 비교했다. 기존 resume의 1,081개 작업 구조를 엄격히 복원하고 인코더만 사용했다.
- 행동마다 첫 요청과 후속 기회의 순위를 평가한다. 모델별 확률 표준편차는 모델 간 차이다. 보장된 불확실성 한계로 쓰지 않는다. 반복 epoch 학습 곡선은 없다. L-BFGS 중간 곡선과 학습 오차는 저장하지 않아 과적합의 크기를 단정하지 않는다.

## 10.6 관측 순서와 안전 경계

[정책](../research/phase10_aff_decide.py)에서 행동은 관측 방법의 요청이다. 상단, 상단 및 Y ±170 mm 융합, 좌우 우선 두 개를 기본으로 두고 ±85, ±230 mm 및 손목 보조 융합을 추가한다. 보조 방법도 공통 시점의 충돌 증거를 확인하며 요청한 카메라와 실제 선택된 카메라가 다를 수 있다. 손목 단독 인식의 실험은 아니다. 관측 방법 3회는 영상 3장보다 많을 수 있다. 외부 가상 카메라 위치를 실제 팔의 도달점으로 간주하지 않는다.

|정책|요청 한도|판단 기준|
|---|---:|---|
|A|9y G 원래 한도|실제 OBSERVE, 보조 시야, 필요한 경우 감독기가 허용한 LOOK을 포함|
|rule4 / B|1|clear면 상단, 아니면 융합 / 기본 4개 중 학습 순위|
|C / D|1|clear면 상단, 아니면 테두리 중심의 Y 부호와 크기로 선택 / 확장 9개 중 학습 순위|
|rule_repeat|3|C 이후 상단·융합·좌우 순서, 사용한 방법 제외|
|repeat|3|D의 초기 확률 순서 유지|
|E|3|D와 같은 첫 요청 후 최근 실패 응답으로 미사용 행동 재정렬|

초기 점수는 예비 비교에서 Top-1이 가장 높았고 입력 비용이 낮은 로지스틱 회귀로 정했다. 후속 모델은 실제 Train 비거부 실패 1,554행에서 학습한 행동별 ExtraTrees 64개(잎 최소 5, seed 43+j)다. 30차원 상태, 직전 요청 one-hot 9개와 목적지 발견 여부, target_scene·bin_occluded, 위치 불확실성, 차폐율로 총 44차원이다. 해당 행동을 이미 쓴 행은 그 행동의 학습에서 제외한다. 더 긴 이력의 효과는 사용 이력 마스크와 중심 일치 확인에 한정된다. 동점은 인덱스 순이다.

동시 확인, 거부, 4 mm 초과 중심 모순, 예산 소진으로 멈춘다. 사용하지 않은 응답은 콜백을 거치기 전까지 접근하지 않는다. [실시간 E](../research/phase10_aff_live.py)는 관측을 요청할 때만 필요한 영상을 취득하고 기취득 영상은 재사용한다. 전체 분기 생성 전에 완료하고 적분 상태 동일성을 확인한다. 나머지 학습 비교군은 측정된 분기의 응답을 순서대로 조회한다. 학습기는 승인이나 명령 API를 갖지 않는다. 추가 관측 후 TAMP 재계획·파지·복구 명령은 승인하지 않았다.

### 팔을 옮겨야 보이는 경우

[별도 LOOK 대조](../research/phase10_aff_turn.py)에서는 초기 통 상태가 가림 또는 불확실한 Train 90, Validation 24장면만 골랐다. [456개 시도](../results/phase10-affordance-v1/aff-turn/turns.csv)에서 416개는 시작 자세, 11개는 이동 구간의 간격 검사에서 중단했다. 승인된 29개는 독립 복제본에서 동일 경로를 다시 검사하고 기존 motion.turn과 감독기를 거쳐 21,160 스텝을 적분했다. 양쪽 ±1.4 rad, 관측 림 방향과 이동량으로 고른 절반 각도, 어깨 −0.18 rad를 비교했다. 제어 주기마다 20스텝을 적분하고 접촉·하중·관절 상태를 확인한다. 실제 움직인 후 상단으로 재확인했다.

- [장면별 대조](../results/phase10-affordance-v1/analysis/turn_scenes.csv)에서 114장면 중 104장면은 네 후보 모두 blind_zone이었다. 9개 정지 관측 방법 중 하나라도 성공한 장면은 7개다. 팔을 이동해 추가로 6장면(Train 5, Validation 1)을 확인했다. 각 장면에서 사후 가장 좋은 행동을 고른 상한이다.
- Validation 4624122는 정지 시점 9개가 전부 실패했다. −1.4 rad는 blind_sweep, +1.4 rad는 940스텝 후 target_scene, 어깨는 540스텝 후 bin_occluded였다. +0.7 rad는 640스텝 후 두 물체를 확인했다. 이 사례를 정책에 하드코딩하지 않았다.
- 실제 동작 29건 중 확인 9, target_scene 9, bin_occluded 11이다. [행동별 결과](../results/phase10-affordance-v1/analysis/turns.csv)에서 미실행의 성공 여부는 공란이다. 회전한 뒤 목적지와 큐브가 보여도 이후 접근·복귀·작업 완료를 보장할 수 없다. 이 소수의 표본으로 팔 제어기를 학습하거나 독립 평가에 혼합하지 않았다.

![초기 자세 거부와 이동 후 결과](../figures/phase10/affordance/turns.png)

## 검증 100장면과 난조건 24장면

[Top-K](../results/phase10-affordance-v1/aff-fit/validation_selection.csv)는 순위 k 안에 성공 응답이 있는 장면 수다. 같은 응답을 반복했거나 안전 거부가 발생해도 K번 실행한 것으로 해석할 수 없다. [확률 품질](../results/phase10-affordance-v1/aff-fit/validation_quality.csv)은 100×9건을 묶었다. ROC-AUC는 양성이 음성보다 높은 순위를 받을 확률(동점 절반), PR은 계단식 recall 증가량으로 가중한 평균 정밀도(AP), Brier는 (p−y)² 평균, ECE는 0.1 간격 10구간의 예측 평균과 실제 빈도 간 절대 차이의 표본 가중 평균이다. 단일 클래스의 ROC와 AP는 공란이다. 행동 간 상관이 있으므로 신뢰구간과 대응 비교의 단위는 장면이다.

|동시 확인|Top-1 / 2 / 3|ROC-AUC|AP|Brier ↓|ECE ↓|
|---|---:|---:|---:|---:|---:|
|로지스틱 회귀|63 / 66 / 66|.950|.943|.091|.058|
|ExtraTrees|59 / 65 / 66|.948|.951|.121|.153|
|MLP|62 / 65 / 66|.950|.949|.083|.032|
|동결 실물 BC + MLP|62 / 66 / 66|.961|.954|.066|.032|

상단 55건 대비 첫 요청의 로지스틱 회귀는 +10, −2로 8%p 증가했다. 통 자체는 상단 76건, 회귀 85건으로 사후 최댓값에 도달했다. 9가지 방법에서 동시 확인 결과가 달라진 장면은 38개, 사후 상한은 기본 4개 66건, 확장 9개 67건이다. [카메라별 확률과 실측](../figures/phase10/affordance/validation_actions.png)에서 선택에 의미가 있는 장면만 표시했다.

[정책 비교](../results/phase10-affordance-v1/analysis/validation_pairs.csv)에서 A 56건, 기본 규칙 56건, B 61건, C 56건, D 63건, 규칙 재시도 65건, 초기 순위 재시도 66건, E 65건이었다. E는 A 대비 10건을 얻고 1건을 잃었다. [기존 사유별](../results/phase10-affordance-v1/analysis/validation_causes.csv) target_scene 26건 중 10건을 복구했다. blind_zone 16건 중 정지 방법의 사후 상한도 0이었다. 실시간 연결 확인 8장면에서는 E 5건, 오확인·팔 명령 각 0건이다.

![검증 결과 및 대응 비교](../figures/phase10/affordance/validation_paired.png)

[난조건](../results/phase10-affordance-v1/analysis/hard.csv)은 각 2장면에 9개 분기를 적용했다. 통 부재, 점유, 부분 가림과 외부 보정 오차 35 mm는 각각 확인 0/18이었다. 미등록 물체, 접근 부근 캔, 작업 경계, 자기 가림, 깊이 누락과 잡음도 각각 0/18이다. 조명과 재질 변형은 18/18이었다. 색상을 입력받지 않는 방식이 포함돼 외관 일반화의 증거는 제한적이다. 운반 방향 캔은 12/18에서 두 물체를 확인했다. 관측만으로 실제 통과할 공간이 있는지 확인할 수 없어 조작을 허가하지 않았다. 해당 캔이 실제 경로와 교차하는지는 미측정이다. [후보 순위](../results/phase10-affordance-v1/aff-fit/diagnostic_selection.csv)에서 회귀 Top-1은 2/24로 상단 4/24보다 낮았다. 적은 표본과 음성 대조를 포함한 집단이므로 일반 분포와 구분한다.

## 보상과 시간

[10b](../research/phase10_env.py)는 위험 −100, 성공 10에서 이동 시간 비용을 차감하며 미완료 −2다. 이번에는 적절한 보호 정지를 0으로 둔다. [항목별 계산](../research/phase10_aff_decide.py)과 [검증 평균](../results/phase10-affordance-v1/analysis/validation_rewards.csv)을 보존했다. 관측 성공 10과 오확인 또는 위험 −100이 sparse다. dense는 성공 10에 신규 통 0.4, 대상 0.6, 재요청 복구 0.3, 최소 불확실성 개선량/14 mm와 최저 차폐율 개선량 각 ×0.1을 더한다. 소요 초와 이동량 각 ×0.1, 중복 요청당 0.25, 오확인·위험 각 100을 뺀다. 조건 달성 보상은 최초 한 번만 주고 같은 방법의 반복을 막는다. 서로 다른 방법이 같은 카메라를 사용하는 중복은 남는다. E의 검증 평균은 sparse 6.500, dense 6.838, 초기 순위 재시도는 6.600과 6.949였다. 사후 보상 비교만 수행했다.

[전체 작업 보상](phase10_reward.md)의 경로 확보, 파지 유지, 운반, 안착, HOME, Strict, 충돌 및 낙하 항목은 이번 종료점에서 실측할 수 없다. 해당 라벨은 미상으로 두고 후속 실제 단계의 원장과 연결할 때만 계산한다. 모델은 보상이나 감독기 결과를 근거로 안전 거부를 변경할 수 없다.

학습과 검증 노트북 내부 120.52초에는 파일 검증·동결 인코더 적용을 포함한다. 비용 예측 MAE는 Validation 124.44 ms, 난조건 201.39 ms다. request_ms는 독립 분기별 영상 처리와 판정 벽시계 시간의 합으로 공통 영상 비용도 반복된다. decision_ms는 초기 배치 예측 후 콜백 호출, 조건부 추론과 순위 결정을 포함한다. E 평균 29.56 ms, 초기 순위 재시도 0.12 ms다. 전체 관측이 30 Hz 이내에 끝난다는 뜻은 아니다.

## [2026-12-22] 트러블: 검증 지표 저장 직후 경고 내역 조회 실패

- 증상은 [pilot v1](https://www.kaggle.com/code/geekdele/so101-rpl-aff-pilot/versions/1)의 `KeyError: 'warnings'`다.
- ① 문제 인식. 예측·선택·품질 CSV가 이미 만들어졌는데 실행 정보 기록이 완료되지 않았다.
- ② 기술 탐색. 경고 무시, 모델 재설계, 노트북 출력의 실제 JSON 경로 조회를 검토했다.
- ③ 의사 결정. 오류 위치가 학습 후이며 metrics 파일에 meta가 있어 중첩 키를 사용했다. 경고 자체는 남겨야 재현성을 판단할 수 있다.
- ④ 적용. [감사 코드](../research/phase10_aff_pilot.py)가 meta 내부의 warnings를 읽는다.
- ⑤ 검증. 같은 416건·분할·시드로 [v2](https://www.kaggle.com/code/geekdele/so101-rpl-aff-pilot/versions/2)를 실행했다.
- ⑥ 정량 측정. 버전별 단일 실행에서 정상 종료 0/1 → 1/1, [세 CSV의 지문](../results/phase10-affordance-v1/pilot-repair.json)은 3/3 일치했다.
- ⑦ 한계와 향후 과제. 동일 환경 재실행이다. 라이브러리 버전 간 경고 형식은 별도 검증이 필요하다.
- 새로 배운 점은 수치 결과와 부가 정보 저장의 성공을 분리해서 확인해야 한다는 것이다.

## [2026-12-22] 트러블: 예약 시드 검사에서 집합 연산 오류

- 증상은 최초 할당 시 집합과 range의 교집합 연산에서 발생한 TypeError다.
- ① 문제 인식. 실행 전에 예약 범위 확인이 멈췄다.
- ② 기술 탐색. 범위를 집합으로 변환하거나 각 시드가 범위에 속하는지 검사할 수 있다.
- ③ 의사 결정. [예약 범위](../research/phase09_randomized.py)를 보존하고 정수 소속 여부를 검사하기로 했다.
- ④ 적용. [배정 코드](../research/phase10_aff_cpu.py)의 check에서 int(v) in RESERVED를 사용했다.
- ⑤ 검증. 개발 배정과 독립군 동결에서 중복 및 예약 범위를 확인했다.
- ⑥ 정량 측정. 최초 할당 0/1 → 수정 후 1/1, 후속 동결 1/1. 532+120개 시드 및 지문 중복 0건이다.
- ⑦ 한계와 향후 과제. 저장된 파일에 없는 외부 배치와의 중복까지 증명할 수 없다.
- 새로 배운 점은 저장 해시뿐 아니라 예약 객체의 자료형도 검사해야 한다는 것이다.

## 재현 방법

1. [설계](../DESIGN.md)와 [센서 경계](../PIPELINE.md)를 확인한다. [10.4~10.6 색인](phase10_affordance_index.md)에 작업별 Kaggle 버전과 모든 코드·지표 경로가 있다. 이 저장본은 읽기 전용이다. 원래 피험 장면과 동결 모델을 유지할 때는 새로 배정하거나 재학습하지 않는다.
2. 작업 디렉터리 W는 빈 비공개 임시 폴더, BASE는 기존 `geekdele/so101-phase09-goal-viewer`의 소스와 kernel-metadata.json을 받은 폴더다. 이번 준비 경로는 `/tmp/so101-aff.p9xOD5td`와 `/home/rokey/.local/state/so101/av1-4367/pair/base`다. 아래 명령은 저장본을 사용하는 예다. 노트북 실행은 비공개 Kaggle CPU 전용이다. 중복 실행하지 않는다.
3. 예비 실험은 [pilot v2](https://www.kaggle.com/code/geekdele/so101-rpl-aff-pilot/versions/2)에 원본 입력과 계산 셀이 포함돼 있다. 동일한 원본 노트북을 보유한 경우 `research/phase10_aff_book.py`에 W와 노트북 경로를 순서대로 전달해 구성할 수 있다. 수집은 probe → data-a,b,c 및 hard → fit → live → test-a,b,c → score 순서다. turn은 개발 자료의 별도 대조다. [동결 모델](https://www.kaggle.com/code/geekdele/so101-rpl-aff-fit/versions/1)과 실행본 입력의 SHA-256을 확인한다. Python 3.13.18, MuJoCo 3.3.7, NumPy 2.1.3, scikit-learn 1.6.1, PyTorch 2.11.0+cpu를 사용했다.

```bash
# 저장된 할당과 모델로 비공개 Notebook 소스 만들기
python research/phase10_aff_cpu.py "$BASE" "$W" aff-probe
python research/phase10_aff_cpu.py "$BASE" "$W" aff-data-a
python research/phase10_aff_cpu.py "$BASE" "$W" aff-turn
python research/phase10_aff_study.py "$W" aff-fit
python research/phase10_aff_cpu.py "$BASE" "$W" aff-live
python research/phase10_aff_cpu.py "$BASE" "$W" aff-test-a
python research/phase10_aff_study.py "$W" aff-score
# 버전별 출력에서 지표만 회수하고 실행 소스 및 지문 검사
python research/phase10_loop_fetch.py "$W" aff-data-a 1
python research/phase10_aff_collect.py "$W" aff-data-a 1
# 저장소의 사후 집계와 화면 점검
.venv/bin/python research/phase10_aff_report.py
.venv/bin/python research/phase10_aff_viewer.py --validation --seed 4624122
.venv/bin/python research/phase10_aff_viewer.py --check
```

원격 복원은 신뢰할 수 있는 고정 버전의 `/kaggle/working/affordance.joblib`만 사용한다. SHA-256은 `eea0f44613c96167124bae075d49687485529c8868e776700eb5fe7a9bea998d`다. 모델과 설정을 바꿀 때는 별도 실험과 새 장면을 배정한다.

[Ubuntu Viewer](../research/phase10_aff_viewer.py)는 실제 초기 관절 상태와 등록한 장면을 재구성한다. 정답은 이 사후 화면과 채점에서만 사용한다. 영상·물리 궤적 재생 없이 후보 확률, 관측 분기 결과, 요청 순서를 비교한다. 화면 우측 Outcome은 사후 표기다. 규칙 정책의 Initial LR은 비교용 예측이다. 1~8로 A, B, C, D, E, 초기 순위 재시도, 기본 규칙, 규칙 재시도를 전환한다. A/S는 배치, J는 다음 요청, I는 D 실패 후 E 성공, M은 검증군의 팔 관측 복구, T/W/F는 카메라다. 별도 LOOK 결과의 steps는 실제 적분 횟수다.

## 분석상의 주의점

분모에는 관측을 시도했지만 출발하지 못한 장면도 포함한다. 전체 성공률은 k/n, 절대 변화는 (신규−손실)/n, 상대 변화는 (신규−손실)/기준 성공 수다. 기준 0건은 상대 변화 없이 건수를 보고한다. 양측 95% Wilson 구간과, 서로 다른 결과를 낸 쌍에서 두 방향이 같은 확률이라는 귀무가설의 이항 정확 McNemar 검정을 사용한다. 동결한 전체 장면 8대조에 한해 추가로 Holm 보정값을 제시한다. 사후 하위 집단과 난조건 결과는 탐색적이다. 8대조는 동결했지만 Holm 보정은 보고 단계에 추가한 민감도 분석이다.

여기서 9개 방법은 한 대씩 독립적인 9개 카메라를 뜻하지 않는다. 융합에 공통으로 쓰는 영상과 후보별 우선 시점이 겹친다. 학습된 상단 영상 특징을 읽는 비교군도 큐브·통 분리 자체는 기존 인식기를 사용한다. [Validation 신뢰도 곡선](../figures/phase10/affordance/validation_curves.png)은 관측 확률을 구간별로 보여준다. 일부 구간의 표본 수가 적으므로 [빈도](../results/phase10-affordance-v1/analysis/validation_curves.csv)도 함께 본다.

[검증군 4624122의 Viewer](../research/phase10_aff_viewer.py)는 촬영 지점 후보별 동시 확인 여부와 각 단계의 점수를 대응시킨다. 3번째 요청까지 확장해도 전부 실패한 때 승인된 팔 움직임의 진단 결과를 옆에서 확인할 수 있다. 이 시험은 행동 집합을 넓힐 가능성을 보며 팔 이동 필요성을 증명하지 않는다.

## 2026-12-22 중간 저장

개발 500장면과 난조건 24장면의 수집 및 검증을 마쳤다. 독립군은 [동결 목록](../results/phase10-affordance-v1/freeze.json)에 따라 3개로 분리했다. test-a, test-b 80장면을 확인한 시점에서 미완료 블록과 전체 동결 모델 채점은 보류 중이다. 위 검증군 성적을 독립 결과로 인용하지 않는다.

## 2026-12-22 독립 평가 완료

[동결 모델](https://www.kaggle.com/code/geekdele/so101-rpl-aff-fit/versions/1)을 [읽기 전용 채점](https://www.kaggle.com/code/geekdele/so101-rpl-aff-score/versions/1)에 연결했다. fit 0건과 모델 파일 지문을 확인했다. 독립 120장면에서 9가지 관측 행동 1,080건, 팔 경로 사전 검사 480건을 확보했다. [온라인 관측](../results/phase10-affordance-v1/analysis/live.json)은 120장면 모두 기록 기반 채점과 행동 순서·확인 결과가 같고, 각 단계의 예측 확률은 절대 오차 10⁻⁷ 이내였다. 이 정책은 팔에 명령을 보내지 않았다. 별도 기준선 9y G는 한 장면에서 LOOK 이동 940스텝을 수행했다.

|정책|동시 확인 /120|요청 수|비교 의미|
|---|---:|---:|---|
|A 기존 9y G|72|121|기존 FSM의 관측 결과|
|고정 4개 규칙|67|120|규칙 기준|
|B 고정 4개 학습|70|120|첫 요청 순위|
|C 확장 9개 규칙|67|120|후보만 확장|
|D 확장 9개 학습|80|120|후보 확장과 순위|
|규칙 재시도|79|225|최대 3회|
|초기 학습 순위 재시도|83|199|실패한 후보만 제거|
|E 최근 응답 기반 재순위|83|198|최대 3회, 최근 실패 반영|

![독립군 대응 비교](../figures/phase10/affordance/test_paired.png)

[배치별 대조](../results/phase10-affordance-v1/analysis/test_pairs.csv)에서 E의 확인율은 69.2%(Wilson 95% 60.4~76.7%)였다. A의 60.0% 대비 +9.17%p, 상대 +15.3%다. 70건 유지, 13건 추가, 2건 손실, 35건 양쪽 미확인으로 양측 정확 p=0.00739, 8대조 Holm 보정 p=0.0517이다. 구성 전체의 차이를 이력 모델 단독 효과로 해석할 수 없다.

- C→D는 추가 15건과 손실 2건, +10.83%p, Holm p=0.0188이다. 고정 4개에서 9개로 확장한 B→D는 추가 12건과 손실 2건, Holm p=0.0776이다. 규칙 선택을 유지하면 후보만 늘려도 67건으로 같다.
- D 이후 초기 순위로 최대 3번 시도해 3건을 얻었다. E는 초기 순위 재시도 대비 4644015에서 얻고 4644007에서 잃었다. 요청은 1회 줄었다. 사후 9개 행동 상한은 84건이다. 학습된 재순위로 해결할 수 있는 여지가 제한적이었다. 상한은 관측 방법을 추가하면 달라질 수 있다.
- [원인별 분석](../results/phase10-affordance-v1/analysis/test_causes.csv)에서 E는 target_scene 26건 중 10건, target_unconfirmed 3건 중 3건을 확인했다. blind_zone 19건은 9개 행동 모두 미확인이었다. A의 기존 성공 손실 2건은 모두 양쪽 랜덤에서 발생했다. 4644023은 모든 정지 시점에서 실패했다. [4643013](../results/phase10-affordance-v1/aff-score/test_steps.csv)은 far_plus에서 target_scene을 받고 far_minus에서 확인했다.
- [위치별 결과](../results/phase10-affordance-v1/analysis/test_rates.csv)에서 A→E는 기준 27→30, 큐브 20→24, 통 16→21, 양쪽 9→8이다. 각 30개다. 둘 다 이동한 조건에서는 회귀가 관찰돼 기본 정책 교체를 보류한다.
- 실시간 E는 요청 198회와 공유 시점 포함 영상 조회 488회였다. 잘못된 선택 0건, 평균 889.2 ms, p95 1,695.1 ms로 33.3 ms 내에 완료한 장면이 없었다. 관측 요청 전체 계산 시간과 30 Hz 제어 시간은 다르다. [보상](../results/phase10-affordance-v1/analysis/test_rewards.csv)은 초기 순위 재시도와 E 모두 sparse 6.9167, dense는 각각 7.2856과 7.2871이다. 보상 학습은 수행하지 않았다.

### 동결 예측 비교

[확률 품질](../results/phase10-affordance-v1/aff-score/test_quality.csv)은 동일 부모에서 파생된 9가지 응답을 모은 기술통계다. [Top-K](../results/phase10-affordance-v1/aff-score/test_selection.csv)는 한 장면에서 k개 중 하나라도 확인한 수다.

|동시 확인|Top-1 / 2 / 3|ROC-AUC|AP|Brier|ECE|
|---|---:|---:|---:|---:|---:|
|로지스틱|80 / 81 / 83|.877|.874|.135|.029|
|ExtraTrees|79 / 82 / 83|.891|.891|.139|.111|
|MLP|79 / 79 / 81|.909|.898|.115|.054|
|동결 BC + MLP|79 / 81 / 83|.910|.904|.123|.090|

실물 인코더를 붙였을 때의 판별 순위와 장면별 첫 선택 성공 순위는 달랐다. Validation과 비교해 로지스틱 Brier는 .091→.135로 악화됐다. 새 시드에서 행동별 일반화 차이가 관측됐지만 원인은 확정할 수 없다. 비용 예측 MAE는 131.14 ms다. 독립 결과를 보고 가중치나 모델을 재선정하지 않았다.

![독립군 확률 보정](../figures/phase10/affordance/test_curves.png)

[시점별 성공 분포](../figures/phase10/affordance/test_actions.png)와 [관측 기록](../results/phase10-affordance-v1/analysis/test_scenes.csv)을 보존했다. Ubuntu MuJoCo 3.3.7 Viewer로 120장면 × 8정책의 960개 초기 자세와 선택 기록을 확인했다. 표시되는 자세는 초기 상태를 재구성한 것이다. 별도 팔 이동 진단은 단계 수와 결과를 표시한다. 이 실행으로 실제 작업 완료나 실물 전이를 평가하지 않았다.

## [2026-12-22] 트러블: 독립군 데이터 수집과 채점 작업의 제출 제한

- 증상은 SaveKernel HTTP 429였다. 이미 완료한 데이터 블록은 유효했다.
- ① 문제 인식. 제출 거부와 학습 또는 시뮬레이션 오류를 분리했다.
- ② 기술 탐색. 버전 조회, 실행 목록과 파일 검증, 대기 후 재시도를 비교했다.
- ③ 의사 결정. 동결된 비교를 보존하기 위해 기존 작업의 등록 여부를 우선 확인했다.
- ④ 적용. 신규 블록에만 점진적으로 대기 시간을 늘리고 기존 저장본을 읽기 전용으로 연결했다.
- ⑤ 검증. 같은 독립 배정표로 세 블록과 최종 채점의 설정 지문을 대조했다.
- ⑥ 정량 측정. 독립 장면 80/120에서 120/120으로 회수했고 순서·확률 검증은 120/120이었다.
- ⑦ 한계와 향후 과제. 서버 대기는 상황별로 다르다. 평가 계산 시간과 제출 대기 시간을 분리한다.
- 새로 배운 점. 실시간 관측 로그를 별도로 남겨 두면 채점이 늦어져도 행동 선택 이력을 독립적으로 검증할 수 있다.

전체 636개 자동 검사가 통과했다. 독립군의 모델 파일과 동결 지문, fit 0, 정책별 순서와 예측, 교차표의 네 셀을 포함한다. [실행 환경과 테스트 명령](phase10_k5_repro.md)의 전체 검사 명령과 같으며, 5×5 보고서 작성 당시 635개에서 독립 관측 검사 1개를 추가했다.
