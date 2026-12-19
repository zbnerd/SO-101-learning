# Ubuntu에서 9o·9r·10 비교 기록 재생

저장소 루트에서 기존 MuJoCo 환경으로 실행한다. Kaggle에서 측정한 상태 기록을 MuJoCo에 복원해 카메라를 자유롭게 돌려 볼 수 있다. MP4, 정책 체크포인트, 학습 데이터는 필요 없다. **실시간 추론·모터 제어 기능은 없다.** 같은 작업의 연속성을 확인하는 데 쓰고, 새로운 장면의 결과로 합산하지 않는다.

```bash
cd /home/rokey/SO101-Robot-Learning/
.venv/bin/python research/phase10_viewer.py
.venv/bin/python research/phase10_viewer.py --seed 3172005 --policy K
.venv/bin/python research/phase10_viewer.py --group dose --seed 3303000 --policy full_17
.venv/bin/python research/phase10_viewer.py --seed 3502000 --policy R
.venv/bin/python research/phase09_fleet_viewer.py --seed 3204200
```

시뮬레이션 자산은 기존 [9o·9p 재생기](../research/phase09_range_viewer.py)의 `ASSETS`를 사용한다. 다른 폴더는 `--assets`에 전달한다. 선택한 정책·배치가 실제로 저장된 경우에만 실행한다. `--play`로 자동 시작할 수 있으며 기본은 첫 프레임 정지다. 처음 여는 동안 압축과 지문 검증을 마칠 때까지 기다린다.

## 비교 방법

1. `O`로 대표 사례를 고르고 `Space`로 시작한다. `X`로 마지막 장면과 종료 원인, HOME 및 점수를 볼 수 있다. `/`는 해당 기록 첫 프레임에서 정지한다.
2. `Z`로 같은 배치에서 제어기를 바꾼다. 하단에 표시되는 키와 [정책 기호표](phase10_protocol.md)를 참고한다. 없는 정책에는 다른 궤적을 대입하지 않는다. 명령이 한 건도 없는 보류 사례는 정지 화면으로 보인다.
3. `Q`는 잔차 PPO의 외란 시험으로 이동한다. 첫 장면 3502000에는 계획 실패가 주입됐다. `Z`로 같은 조건의 고전 제어와 대조한다. 다시 `O`를 누르면 대표 사례로 돌아간다.
4. `M`으로 [물체별 재생 창](../research/phase09_fleet_viewer.py)을 연다. 이 창에서는 `B`가 형상 전환, `M`이 복수 물체, `Q`가 두 물체 선행 검증이다. 3203000은 기존 물체가 있는 통에 다음 물체를 넣기 전, 3203105는 하강 중 조기 접촉에서 멈춘다. `Y`의 성공은 해당 배치의 첫 과제 기준이다.
5. `--group dose`에서 `Z`로 [같은 24개 배치](phase09_adapt_matched.md)의 고전 E, 실물 초기화 Diffusion 17개, 재현한 5개 미세조정과 5개 혼합을 전환한다. `matched`, `matched_repeat`, `matched_seeds`는 각각 v3~5의 개발용 재생 묶음이다. 같은 개발 시드여도 저장 버전은 분리한다.
6. 3172001·3172005에서는 `1`로 예전 A가 왜 움직이지 않았는지 확인하고 `O`로 대표 성공에 돌아갈 수 있다. K와 U는 같은 시드에서 실행 궤적이 같다. 상단과 좌우 카메라의 교차 확인에는 시뮬레이션의 물리 시간이 흐르지 않아, 영상에서 팔이 움직이기 전에 끝난 확인 절차는 `Recheck`로 읽는다. 53에서는 P와 K로 운반 시간을 비교한다.

|통합 창 키|기능|
|---|---|
|Space, R, /, [ 및 ]|재생·일시 정지, 처음부터 재생, 처음에서 정지, 배속 조절|
|B, A/S, Y/N|분포 전환, 앞뒤 시드, 같은 정책의 성공·실패|
|G, L, V, P, J, H|파지, 인양, 운반, 배치, 안착 확인, HOME 직전으로 이동|
|F, T, W, I, − 및 =|자유, 상단, 손목, 정면, 두 보조 카메라|
|K|저장된 경로·이동 궤적 표시 전환|
|U, C, D, .|인양 유지 후 촬영 장면으로 이동, 저장된 깊이·점군 오버레이, 시점 전환|
|Esc|창 닫기|

화면의 `Audit`와 정답 큐브·목적지 위치, 동일 시드 비교 결과는 사후 채점용이다. 선택된 관측, 확률과 가치 추정치, 하강·폐쇄 보정량은 기록이 있는 정책에만 표시한다. 600 Hz 제어 기록의 30 Hz 요약에 상태 사이의 순간 전이가 빠질 수 있다. 이때 보상 변화는 다음 가시 단계에 귀속하고, 정지 보상은 마지막 프레임에서 표시한다. 카메라 전환은 저장한 관절 상태에서 렌더링한 영상이다. 인양 후 깊이·분리 마스크는 그 시점에 따로 저장한 자료가 있는 경우에만 볼 수 있다.

[재생 코드](../research/phase10_viewer.py) · [지문과 명령 확인](../research/phase10_archive.py) · [검증 테스트](../tests/test_phase10_control.py) · [9o 재생 검증](phase09_fleet_files.md)

## 9r 전이 비교

신규 독립 평가의 3304004에서 `5`는 무작위 Diffusion, `6`은 전이 Diffusion이다. 3304003에서 `1`로 고전 제어의 하강 경로 거부를, `7`로 전이 BC 30의 성공을 확인할 수 있다. `gpu_dev`의 번호 순서는 다르다.

```bash
.venv/bin/python research/phase10_viewer.py --group gpu_test --seed 3304004 --policy diffusion_full_17_43_jaw
.venv/bin/python research/phase10_viewer.py --group gpu_test --seed 3304003 --policy bc_vision_30_43_jaw
```

[실험 보고서](phase09_adapt_grid.md)의 `gpu_dev`와 `gpu_test`에서 GPU는 학습 출처를 뜻한다. 기록은 Kaggle CPU MuJoCo에서 생성했고 로컬에서 정책 추론을 실행하지 않는다. 3302000에서 ACT가 접촉 뒤 다시 열리는 상황과 3302002에서 유지하는 상황을 비교한다.

```bash
.venv/bin/python research/phase10_viewer.py --group gpu_dev --seed 3302000 --policy act_full_17_43_jaw
.venv/bin/python research/phase10_viewer.py --group gpu_dev --seed 3302002 --policy act_full_17_43_jaw
```

`G`로 파지 구간에 맞추고 `Space`로 재생한다. `Z`는 동일 배치의 다음 제어기, `1`은 고전 기준이다. 제어기를 교체하면 첫 프레임에서 정지한다. `A/S`는 같은 정책으로 배치를 바꾼다. `jaw`는 그리퍼 한 축, `close`는 폐쇄 6축, `lower_only`는 하강 6축, `both`는 두 구간 모두 6축이다. `applied frames`는 에피소드 전체에서 학습 정책 명령이 끝까지 적용된 프레임 수다. 개발 기준 미달 정책은 독립 평가에서 선택할 수 없다.
