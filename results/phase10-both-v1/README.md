# 양쪽 무작위 30장면 · 90회 MuJoCo 작업 평가

[결과와 판정](../../reports/phase10_both.md) · [사전 동결](lock.json) · [실행 환경과 파일 해시](execution.json)

## 읽는 순서

1. [추첨](draws.csv)의 slot은 목표 배치 번호, retry는 초기 접촉으로 다시 뽑은 횟수다. draws는 내부 작업대·간격 검사의 시도 횟수다. 시작 XY는 m다. [동결한 배치](fixtures.json)에는 시드와 배치·초기 상태 지문을 기록한다. 정책 입력에는 지문과 정답 좌표를 넣지 않는다.
2. [요약](summary.csv)의 n은 배치 수다. base는 동결한 10.9 재관측, geometry는 관측 면적, learned는 CNN·PointNet 시점 선택이다. recovered가 최종 완료다. moved는 600 Hz 물리 스텝이 하나라도 있는 경우다. 한 번도 움직이지 않은 실패도 분모에 남긴다. [완료율 그림](completion.png)과 [개별 배치 그림](scenes.png)도 이 자료에서 구했다.
3. [시드별 대응](paired.csv)과 [차이](changes.csv)는 앞 방식에서 뒤 방식으로 바꿨을 때의 결과다. delta는 뒤에서 앞을 뺀 값이다. same_ctrl과 same_q는 동작 전체의 명령과 실제 관절값 SHA-256 일치다. 둘 다 미출발이면 두 해시가 각각 같다. [진단군](pilot.csv)은 별도이고 30건에 더하지 않는다.
4. [실제 실행](trials.csv)에는 미출발·중단·성공과 해당 단계의 플래그를 담았다. sim_s는 600 Hz 가상 시간, wall_s는 제어기 평가 시간, total_s는 장면 구성·원본 저장과 검산을 포함한 시도별 경과시간이다. 여러 프로세스의 시간을 합쳐 실제 경과시간으로 해석하지 않는다.
5. [상태 전이](stages.csv) · [관측 판정](sensing.csv) · [후보 및 거부](options.csv) · [HOME 계획](returns.csv) · [600 Hz 검산](audit.csv) · [압축 원본 확인](receipts.csv). method는 이번 관측 조건이다. sensing과 returns의 source_method는 각각 기존 경로 검사와 복귀 계획이 기록한 방식이다. 사각 통에는 원형 어깨 간격을 보고하지 않는다. robot_bin_contacts와 robot_wall은 실제 해당 통과 로봇의 접촉 표본 수다. receipts.csv의 path는 각 작업 디렉터리 기준 비공개 상대 경로다.
6. [선택 경과](effect.csv)에서 scored는 시점 후보를 채점한 경우, changed는 상단에서 이동한 경우다. agreement_changed는 같은 중심으로 집계한 표면점 순위가 두 신경망 점수의 일치도를 곱한 뒤 바뀐 경우다. stock은 10.9의 원래 선택을 유지했다는 뜻이다. [중단 이유](stops.csv)와 [사각 통의 첫 판독](square.csv)을 함께 본다. 후자는 세 번째 프레임의 상태와 로봇 가림 검사 픽셀 수를 기록하며, 있으면 이후 재시도까지의 최종 중단 코드도 표시한다.

## 재현

기존 저장소의 Linux CPU 가상환경, EGL, [장면 자산](../phase09-scene-check-v1/scene_check.json), [10.10 가중치](../phase10-perception-v1/README.md)가 필요하다. `.venv/so101-assets`는 보존된 XML과 STL의 루트다. Python 3.12 환경에서 scikit-learn 1.6.1만 별도 경로에 설치했다. 이번에 허용된 외부 작업은 사용자 소유 `geekdele/so101-phase09-region-test/1`의 `depth.joblib` 읽기 1건뿐이다. 아래 실행은 이미 확보한 파일만 사용한다.

- 이 실행의 비공개 원본 루트는 `/workspace/scratch/loop110`다. `weights/depth.joblib`과 기존 로컬 [regions.json](../phase09-multi-v1/regions.json) 및 [locations.csv](../phase09-multi-v1/locations.csv)를 해시 검증한 뒤 연다.
- 비공개 가중치는 이 루트의 형제 디렉터리 `/workspace/scratch/p110`에 있다. `pan_cnn`, `top_fourier`, `dual_fourier`에 각각 `_110.pt`와 `_2110.pt`를 붙인 여섯 파일이다. [동결 파일](../phase10-perception-v1/freeze.json)의 SHA-256과 일치해야 한다.
- 아래 명령은 과거 산출물과 겹치지 않는 복제 트리에서 실행한다. 기존 실행을 그대로 검산하려면 첫 네 번의 실행을 건너뛰고 기존 루트에서 outcomes부터 실행한다. 완료 시드마다 lock이 같아야 건너뛰며, 최종 검산에서 원장 해시를 대조한다. 재개 시 워커 수와 루트는 같아야 한다.

```bash
source .venv/bin/activate
p=/workspace/scratch/loop110
export PYTHONPATH="$p/compat:$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase110_layouts.py "$p"
python research/phase110_roll.py "$p" lock
python research/phase110_roll.py "$p" pilot --arms base learned
python research/phase110_roll.py "$p" run --workers 4
python research/phase110_outcomes.py "$p"
python research/phase110_effect.py "$p"
python research/phase110_both_plot.py
python -m unittest discover -s tests -p 'test_phase110_both.py' -v
```

원본 실행에서 개발 시드 6251006의 기존 방식은 환경 호환성 확인용으로 먼저 실행해 `pilot0`에 저장했다. 재현용 pilot 명령은 두 방식을 한 번에 실행한다. 이 두 건은 주 평가에 합치지 않는다. 4개 CPU 작업 중 먼저 끝난 작업이 22·26·28번 슬롯의 일부 실행을 분담했다. 완주한 작업은 해시를 검증하고 다시 실행하지 않았다. 기기 부하와 순서에 따라 시간값은 달라진다.

비공개 가중치·원본 센서·카메라·행동 파일은 저장소에 포함하지 않았다. 공개된 수치 파일로도 pairs, aggregate, effect 및 compare를 다시 계산할 수 있다. 원본의 해시와 표본을 처음부터 검산하려면 비공개 블록이 필요하다.
