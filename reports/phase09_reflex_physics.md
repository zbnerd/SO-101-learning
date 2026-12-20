# Phase 9r-m · 실물 집게 명령과 모의 접촉

고정한 모델이 내는 위치 목표를 같은 수치로 적용해도 접촉이 같을까. 명령의 의미, 실물 기록에서 확인할 수 있는 범위, 같은 명령에서 물리 계수만 바꾼 결과를 분리했다. 공식 환경의 파라미터와 9r-g 판정은 그대로 뒀다. [실험 색인](phase09_reflex_files.md)과 [제어 비교](phase09_reflex.md)에 연결한다.

## 신호의 의미와 확인할 수 없는 값

[SO-101 Bench 데이터 카드](https://huggingface.co/datasets/5hadytru/so101_bench_real)는 두 6차원 필드를 팔로워 관절 위치로 기술한다. 실험에서 사용한 리비전은 `4ab389c6f485606b44f48c01a6ab7db1906d1feb`이다. [LeRobot 리더](https://github.com/huggingface/lerobot/blob/main/src/lerobot/teleoperators/so_leader/so_leader.py)는 현재 위치를 읽는다. [팔로워](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py)는 현재 위치를 관측하고 위치 목표를 보낸다. [기록 코드](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_record.py)는 설정에 따라 처리된 조작 신호 또는 팔로워가 반환한 명령을 저장할 수 있다. 공개 구현은 참조용이다. 이 데이터 수집 당시의 코드 버전, 제한 전 원시 리더 신호와 전송 직후의 팔로워 신호를 별도로 확인하지 못했다. 아래에서는 action을 관측과 쌍을 이루는 위치 목표로 취급한다. 실제 리더와 팔로워의 독립 계측 오차는 미확인이다.

- [공식 조립 자료](https://github.com/TheRobotStudio/SO-ARM100#sourcing-the-parts)에는 STS3215 팔로워의 전원별 사양이 있다. 6 V에서 16.5 kgf·cm, 12 V형 30 kgf·cm의 정지 토크 표기가 있다. 해당 시연에 쓴 전압과 기어비, 지속 허용 토크는 알 수 없다.
- [팔로워 기본 설정](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/config_so_follower.py)의 P/I/D 레지스터 값은 16/0/32다. 팔로워 코드의 집게 설정은 Max_Torque_Limit 500, Protection_Current 250, Overload_Torque 25다. 이 수치와 MuJoCo의 SI 계수 사이에 직접 변환을 가정하지 않았다. 실측 접촉력과 전류, 명령 전송 시간, 모터 응답 시간, 백래시, 유격, 마찰·접촉 강성은 미확인이다.
- 집게는 0~100 정규화 채널이다. [기존 변환](../research/phase09_trajectory.py)에서 0, 50, 100은 각각 −0.22251, 0.89666, 2.01584 rad이다. 시뮬레이터 명령 범위는 −0.1~1.7 rad이다. 모든 시연에서 목표 최소값이 하한보다 작았다. 이 비교는 투영된 원본 위치 목표의 범위다. 네트워크의 실제 범위 위반 빈도는 이 비교로 알 수 없다. 센서 영점과 개구폭은 실측이 필요하다.

## 실물 데이터 분석

[비공개 CPU joints v1](https://www.kaggle.com/code/geekdele/so101-reflex-joints/versions/1)에서 [기존 관절 테이블만](../research/phase09_reflex_real.py) 읽었다. 4,367개 2,465,943시점 안에 기존 Train 34개 23,289시점이 포함된다. 양쪽은 종속된 기술 통계다. 변환은 분포의 양끝까지 그대로 적용했다. 위치 목표를 u, 관측을 q라 하면 e(t) = u(t) − q(t)이다. 30 Hz에서 연속 시점의 Δu < −0.001 rad를 폐쇄 명령으로 정의했다. 관측 변화 절댓값이 3구간 연속 0.001 rad 미만인 직후의 추가 폐쇄를 따로 세었다. 정지에는 제어 지연과 양자화도 포함될 수 있다.

| [집계](../results/phase09-reflex-v1/joints/joint.csv) | 기존 34개 | 전체 4,367개 |
|---|---:|---:|
| 평균 절대 위치 오차 rad | 0.03510 | 0.04040 |
| 부호 있는 평균 오차 rad | −0.01282 | −0.01734 |
| 폐쇄 프레임 수 | 2,958 | 301,177 |
| 평균 폐쇄 변화량 rad/주기 | 0.02303 | 0.02411 |
| 연속 폐쇄 횟수 | 913 | 94,984 |
| 평균 연속 시간 ms | 108.0 | 105.7 |
| 정지 직후 추가 폐쇄 프레임 수 | 1,091 | 127,565 |
| 해당 평균 변화량 rad | 0.01476 | 0.01686 |
| 명령 속도·가속도·저크 절댓값의 99백분위 | 2.45 / 26.18 / 834.61 | 2.51 / 29.08 / 834.61 |

각 시연 안에서 u(t)와 q(t+k)의 평균 절대 차이를 k=0~8까지 계산했다. 두 집단 모두 4프레임에서 최소였다. 각각 0.01955, 0.02319 rad이다. 각 시차에 유효한 쌍만 세었고 짧은 시연도 보존했다. 약 133 ms라는 통계적 정렬값으로 모든 시연의 행동을 이동시키지 않았다.

[기존 육안 판독](../results/phase09-multi-v1/observations.csv)에서 물체 후보가 보인 시연을 [에피소드별 기록](../results/phase09-reflex-v1/joints/runs.csv)에 연결했다. [동시 등장별 집계](../results/phase09-reflex-v1/joints/cooccurrence.csv)에서 안경 후보 35개, 펜 후보 14개, 공구 후보 6개의 시연당 누적 폐쇄 이동 평균은 각각 2.14, 1.48, 2.62 rad였다. 한 시연에 여러 물체가 있으며 집합이 겹친다. 시연 길이도 다르다. 실제로 잡은 물체별 명령과 물성은 분리할 수 없다.

## 복제 환경에서 같은 명령 적용

[실제 로드한 모델의 계수 및 FK](../results/phase09-reflex-v1/joints/params.json)는 MuJoCo 3.3.7의 해당 실행에서 읽었다. 집게는 위치 오차에 20, 관절 속도에 −1.1을 곱해 합산하며 액추에이터 힘은 ±0.6으로 제한된다. 집게 DOF의 damping 0.60, armature 0.028, frictionloss 0.052다. 패드 사이 표면 최단 거리는 0.26 rad에서 25.57 mm, 0.62 rad에서 48.02 mm였다. 실물 영점 및 패드 변형에 대한 보정은 하지 않았다.

| geometry | 크기 | 마찰 3계수 | solref | solimp |
|---|---|---|---|---|
| 고정·이동 패드 | 반치수 2, 9, 8 mm 및 2, 8, 9 mm | 1.55, 0.003, 0.0001 | 0.005, 1 | 0.93, 0.98, 0.002, 0.5, 2 |
| 큐브 | 변 28 mm, 26 g | 0.95, 0.003, 0.0001 | 0.006, 1 | 0.9, 0.95, 0.001, 0.5, 2 |

[MuJoCo 제약 모델](https://mujoco.readthedocs.io/en/3.3.7/modeling.html#solver-parameters)의 양수 solref는 시간 상수와 감쇠비에 해당하며 solimp는 임피던스 함수의 파라미터다. 실제 고무 강성은 이 값으로 특정할 수 없다.

[비공개 CPU plant v1](https://www.kaggle.com/code/geekdele/so101-reflex-plant/versions/1)의 [명령 재현 코드](../research/phase09_reflex_physics.py)는 매회 HOME에서 시작했다. 개발 6개 × BC·ACT·FSM × 계수 6조건으로 108회다. 폐쇄 직전에만 별도 복제 모델에서 한 요소를 바꿨다. 각 회차의 모든 600 Hz 적용 명령이 원본을 처음부터 같은 길이로 자른 명령 구간과 일치하는지 확인했다. 안전 정지 또는 기존 폐쇄 기록 끝에서 검사를 종료했다. 기준 모델의 18개 최대 힘은 기존 센서 기록과 1e−7 N 이내에서 재현됐다.

| [결과](../results/phase09-reflex-v1/plant/summary.csv) | BC 평균 피크 N | ACT 평균 피크 N | BC·ACT 각각 과부하 / 양쪽 접촉 건수 | FSM 평균 피크 N |
|---|---:|---:|---:|---:|
| 기준 | 12.19 | 12.07 | 6 / 6 | 2.92 |
| 위치 비례 이득 ×0.5 | 5.37 | 6.53 | 0 / 3 | 1.49 |
| 관절 감쇠 ×2 | 2.28 | 2.36 | 0 / 0 | 2.88 |
| 최대 토크 ×0.5 | 1.36 | 1.36 | 0 / 0 | 2.92 |
| 패드 미끄럼 마찰 ×0.75 | 11.52 | 11.87 | 4 / 6 | 2.92 |
| 패드 접촉 시간 상수 ×2 | 5.56 | 6.07 | 0 / 6 | 1.47 |

![실물 시차와 복제 물리 민감도](../figures/phase09/reflex/plant.png)

[개별 기록](../results/phase09-reflex-v1/plant/physics.csv)에서 패드 마찰 변경은 BC·ACT 각 3건, 시간 상수 변경은 BC 1건이 기준 길이보다 먼저 끝났다. 모두 분모에 남겼다. 기준 BC·ACT가 과부하에 도달했던 짧은 구간까지만 비교되므로 이후의 지연 과부하나 파지 안정성은 미확인이다. **모의 물리에 대한 민감성은 확인, 실제 장비와의 차이가 원인이라는 가설은 미확인**이다. 물리 변경은 공식 제어기에 채택하지 않는다.
