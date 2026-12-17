# Phase 9c · MuJoCo 실패 기록과 재생 CSV

[폐루프 실험과 실패 기준](phase09_simulation.md) · [재생기](../research/phase09_player.py) · [실험 기록](../EXPERIMENTS.md) · [결정 기록](../DECISIONS.md)

## 사용 방법

```sh
./.venv/bin/python research/phase09_player.py
```

모델과 시드를 선택하고 **재생**을 누른다. 화면 아래 **CSV 폴더**를 누르면 모든 재생 파일이 모이는 `results/phase09_playback/`이 열린다. 파일명은 `playback_<모델>_<조건>_seed_<번호>_<날짜>_<시각>_<마이크로초>.csv`다. 최초 측정 표는 기존 `results/phase09_telemetry/<모델>/seed_<번호>/`에서 읽는다. 재생 도중 기록을 즉시 파일로 내보낸다. 가속 재생 때도 지나간 모든 제어 시점을 기록한다. 시점 탐색으로 건너뛴 구간을 채워 넣지 않는다. 기존 파일을 덮어쓰지 않는다. 모델별 기록과 압축 파일은 사용자 소유 Kaggle에서 관리한다.

| 전체 측정표 | 시드당 행 | 값 |
|---|---:|---|
| `joints.csv` | 1,441 | 원본 단위로 변환한 관절 위치, rad, rad/s, rad/s², 구동 토크와 액추에이터 힘 |
| `actions.csv` | 1,440 | 모델 출력, 잔차, 복원한 절대 목표, 기록 범위 적용 후 값, 모의 한계 적용 전후 각도와 축별 제한 여부 |
| `contacts.csv` | 접촉별 한 행 | 두 물체와 형상 ID, 위치, 접촉 좌표계의 힘·토크와 월드 기준 세 축 |
| `objects.csv` | 5,764 | 네 물체의 월드 좌표·자세·선속도·각속도와 손끝까지의 거리 |
| `gripper.csv` | 1,441 | 열림 각도, 고정·이동 턱의 물체 법선력 합, 패드 중점과 손목 끝 그리퍼 자세 |
| `frames.csv` | 1,440 | 상단·손목 영상 번호와 공통 시각 |

`run.json`은 배치, 관절과 물체 순서, 모델 해시, 잡음 시드, 혼합 비율과 원본 제어 배열의 해시를 담는다. 표를 합칠 때는 `model, seed, frame, bag_time_ns`를 사용한다. 물체와 접촉은 한 시점에 여러 행이 있다. 재생 CSV는 관절·명령·그리퍼와 물체 자세를 한 행으로 표시한다. 재생의 물체 회전 열은 MuJoCo 순서 wxyz이고 ROS 자세와 원본 측정 CSV의 자세 열은 xyzw다. 위치 단위는 m다. 마지막 48초에는 상태만 기록되며 다음 제어 입력은 없다.

## 비공개 rosbag2 보관 위치

| 정책 | Kaggle 출력 | 지표와 파일별 SHA-256 |
|---|---|---|
| BC 8 epoch | [Bag BC v1](https://www.kaggle.com/code/geekdele/so101-phase09-bag-bc/versions/1) | [검증 결과](../results/phase09_telemetry/bc_telemetry.json) |
| Diffusion 29 epoch | [Bag Diffusion v1](https://www.kaggle.com/code/geekdele/so101-phase09-bag-diffusion/versions/1) | [검증 결과](../results/phase09_telemetry/diffusion_telemetry.json) |
| BC 80% + Diffusion 20% | [Bag Hybrid v2](https://www.kaggle.com/code/geekdele/so101-phase09-bag-hybrid/versions/2) | [검증 결과](../results/phase09_telemetry/hybrid_telemetry.json) |
| 초기 ACT 14 epoch | [Bag ACT v1](https://www.kaggle.com/code/geekdele/so101-phase09-bag-act/versions/1) | [검증 결과](../results/phase09_telemetry/act_telemetry.json) |

각 출력에서 `<모델>_seed_<시드>.zip`에 MCAP과 metadata.yaml이 있다. [변환 결과](https://www.kaggle.com/code/geekdele/so101-phase09-bag-report/versions/1)의 같은 이름 뒤에 `_csv`를 붙인 ZIP은 표, `_video`를 붙인 ZIP은 두 카메라 MP4와 시간표다. MP4는 열람용으로 재압축한 영상이다. 픽셀 비교에는 MCAP의 무손실 PNG를 사용한다.

사용자가 저장한 파일의 예시다. ROS 네트워크에 메시지를 발행하지 않고 MuJoCo 창에서 볼 때는 `--bag`을 쓴다. 기존 비교 화면에서 해당 모델과 시드를 자동으로 선택한다. 다른 모델·시드로 바꾸면 저장된 그래프 재생으로 돌아간다.

```sh
unzip bc_seed_11.zip
source /opt/ros/jazzy/setup.bash
ros2 bag info bc/seed_11
./.venv/bin/python research/phase09_player.py --bag bc/seed_11
```

ROS 2 소비자에서 확인할 경우 실기와 분리된 ROS 도메인에서 재생한다. 모든 토픽의 접두사는 `/so101_sim/`이다. 실기 드라이버로 리매핑하지 않는다.

```sh
ROS_DOMAIN_ID=83 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ros2 bag play bc/seed_11 --clock 30
```

## 기록과 검증

[기록 코드](../research/phase09_telemetry.py) · [ROS 메시지 작성](../research/phase09_rosbag.py) · [CSV 변환](../research/phase09_csv.py) · [영상과 평가 그래프](../research/phase09_bag_report.py) · [호환성 테스트](../tests/test_phase09_rosbag.py)

검증 가설은 초기 궤적 이탈이 어떤 명령·움직임·접촉 순서로 나타났는지 기존 명령으로 복원할 수 있다는 것이다. 원본은 `phase09-roll-bc/1`과 `phase09-roll-diffusion/1`의 4개 정책 × 5개 시드 × [1440,6] 적용 명령이다. 기존 [1441,34] 자세 그래프는 관절 6개와 자유 물체 4개의 7성분 자세를 담는다. 최초 실행에 없던 센서와 모델 출력을 초기 자세 및 명령에서 다시 계산했다. 실물 센서값은 포함하지 않는다.

Kaggle CPU에서 [동일한 물리 자산](https://www.kaggle.com/code/geekdele/so101-phase09-scene-check/versions/1)과 [오프라인 설치 파일](https://www.kaggle.com/code/geekdele/so101-phase09-bag-wheels/versions/1)을 연결했다. MuJoCo 3.3.7, NumPy 2.1.3, PyTorch 2.11.0+cpu와 [rosbags 0.11.11](https://ternaris.gitlab.io/rosbags/api/rosbags.rosbag2.html)의 Jazzy 타입 저장소와 MCAP v9 메타데이터를 사용했다. Kaggle 각 노트북은 가중치와 입력 관계를 보존한다. `hybrid.json`이 두 입력에 있어서 혼합 v1이 중단됐다. v2는 원본 폐루프 실행의 SHA-256으로 선택했다.

- 30Hz 시점 $i$에서 상태·관측을 읽고 당시 적용한 $u_i$로 600Hz에서 20번 적분해 $q_{i+1}$을 얻는다. ROS의 시간 0과 구분하도록 기록 시각은 $10^9+\mathrm{round}(10^9 i/30)$ ns다. 표시 시간은 $i/30$초다. 상태는 0~1440, 명령·카메라는 0~1439다.
- `joint_states`는 위치·속도와 관절 구동 토크다. `actuator_force`는 액추에이터 좌표의 스칼라 출력이다. `mujoco/integration`은 MuJoCo의 적분 상태를 저장하며 같은 모델과 빌드 조건이 필요하다. `tcp/pose`는 양 패드 중점과 그리퍼 방향이다. 물체의 원점 속도는 해당 물체 자코비안과 일반화 속도의 곱이다. `contacts`에는 [mj_contactForce](https://mujoco.readthedocs.io/en/3.3.7/APIreference/APIfunctions.html#mj-contactforce)로 얻은 접촉 좌표계의 힘과 토크를 저장한다. `gripper`는 물체와 턱 사이 법선력만 더한다. 30Hz 표본 사이의 순간 최대 충격은 알 수 없다.
- `policy/<모델>/raw`는 BC의 6차원 표준화 잔차 또는 ACT·Diffusion의 [8,6] 출력이다. Diffusion은 8회 역확산을 마친 출력이다. 첫 명령의 역정규화 잔차에 현재 자세를 더해 `native/target`을 만든다. `native/bounded`, `targets/before_sim_limits`, `targets/applied`를 순서대로 비교한다. 마지막 값은 원본 저장 명령이다. `limit_mask` 앞 6개는 기록 단위 제한, 뒤 6개는 변환 뒤 모의 한계 제한이다.
- 제어 전 관측과 두 카메라의 시간은 동일하다. `camera/top/image_raw/compressed`와 `camera/wrist/image_raw/compressed`에는 각각 128×96 PNG를 저장했다. ROS 주제와 센서값은 [ROS 2 Jazzy 기록 방식](https://docs.ros.org/en/jazzy/Tutorials/Advanced/Recording-A-Bag-From-Your-Own-Node-Py.html)에 맞춰 CDR로 저장한다.

## 측정 결과와 해석

[종합 수치](../results/phase09_telemetry/analysis.json) · [분포 비교](../figures/phase09/telemetry/distributions.png) · 시드 11의 [BC](../figures/phase09/telemetry/bc_11.png) · [Diffusion](../figures/phase09/telemetry/diffusion_11.png) · [혼합](../figures/phase09/telemetry/hybrid_11.png) · [ACT](../figures/phase09/telemetry/act_11.png)

20개 기록의 총 763,580개 메시지를 다시 읽어 토픽별 개수와 시각을 검사했다. 압축한 기록 694,673,554바이트를 Kaggle에 보존했다. 28,800개 제어 시점에서 재계산한 적용 명령의 최대 절대 차이는 4.49×10⁻⁷rad였다. 원본과 비교한 자세 성분의 최대 절대 차이는 5×10⁻⁷ 이내였다. 원본 자세가 소수점 여섯 자리로 반올림되므로 이 범위보다 작은 물리 상태의 동일성까지 확인할 수 없다.

| 정책 | 7,200시점 중 양 턱에 동시에 물체 법선력이 측정된 시점 | 고정 턱 최대 N | 이동 턱 최대 N | 기록 경과 초 |
|---|---:|---:|---:|---:|
| BC | 2 | 5.71 | 18.81 | 312.73 |
| Diffusion | 1 | 29.11 | 5.60 | 402.22 |
| 혼합 | 1 | 51.63 | 25.81 | 418.09 |
| 초기 ACT | 0 | 21.68 | 17.13 | 354.11 |

두 턱의 최대치는 서로 다른 시각에 나올 수 있다. 두 턱에 힘이 있어도 같은 물체인지, 25mm 이상 들렸는지, 3표본 연속인지는 별도 판정이다. 전체에서 양 턱 동시 하중이 4시점뿐이므로 각 정책이 힘을 지속해서 전달하지 못했다. 접근 경로, 마찰 설정, 닫힘 명령 중 어느 요인이 결정적이었는지는 분리되지 않았다. 실기 힘의 추정치로 사용할 수 없다. CSV·영상·그래프 변환에는 Kaggle CPU 132.34초가 걸렸다. 독립적인 학습·모델 비교를 추가하지 않았다.

![시드 11의 BC 명령과 관측](../figures/phase09/telemetry/bc_11.png)


## 제어 실험 재생

- 원래 정책과 BC의 B·C·D·E·G·F·J는 48초다. H8 유지와 변위 제거는 각각 3초, 첫 명령 0·25·50·75·100%는 각 4구간이다. 짧은 진단은 파지 성공률을 표시하지 않는다. 같은 길이의 조건을 바꾸면 선택한 프레임에서 멈춘다. 시드는 11·23·37·53·71이다.
- [재구성 코드](../research/phase09_control_replay.py)는 저장된 명령만 MuJoCo 3.3.7에서 다시 적분한다. 10자리로 기록된 최종 제어각을 그대로 적분하면 장시간 접촉 궤적이 달라졌다. 원래 float32 모델 출력을 복원한 뒤 보정식과 지연·제한을 적용했고, 저장된 관절 자세와 물체 중심 거리를 CSV 정밀도에 맞춰 대조했다. 자세와 거리 검사를 통과한 35가지 추가 조건 × 5개 배치를 재생한다. 4개 원래 정책도 계속 제공한다.
- 새 환경에서는 [응답 실험](phase09_response.md)의 MuJoCo 자산과 의존성을 준비한다. 한 입력 폴더에 Kaggle ablation-ab·c·d·e·f·g에서 받은 B~G 시드별 CSV 압축 파일, match의 pad.csv와 scene-check의 lerobot_calibration.py를 모은다. J는 로컬 실험의 `results/phase09-pulse-v1/J_seed_*.csv.gz`를 쓴다. `python research/phase09_control_replay.py 입력폴더`로 `figures/phase09/control_replay/`를 만든다. 임시 재생 파일과 원본 센서 로그는 Git에서 제외한다.
- 보정·이력·첫 명령 조건은 해당 실험의 자세, 관절 속도·가속도·토크, TCP, 물체 거리, 양 턱 하중, 테이블·통 접촉, 패드 간격, 제한 전 목표와 적용 명령을 기록한다. 상태는 해당 시점, 명령은 그때부터 다음 시점까지의 값이다. 마지막 상태에는 다음 명령을 비워 둔다. MCAP이 없는 실험에서는 bag_time_ns도 비어 있다. 원래 정책의 센서를 다른 조건의 CSV에 붙이지 않는다.
