# Phase 10.9 · 안착 직전 바닥 관측 원장

[보고서](../../reports/phase10_floor.md) · [판정 기록](../../DECISIONS.md) · [기준선](../phase10-views-v1/README.md)

## 장면과 분모

[paired.csv](paired.csv) 한 행은 같은 초기 상태에서 두 방식을 비교한 한 장면이다. 기존 39건의 기준선은 직전 연구의 추가 관측 방식인 [viewpair](../phase10-views-v1/viewpair/trials.csv) 19건과 [viewnew](../phase10-views-v1/viewnew/trials.csv) 20건이다. 신규 24건은 양쪽을 모두 실행했다. 63쌍의 전체 작업 중 새로 실행한 횟수는 87회다. 거부와 미완료도 분모에 남긴다.

- [집계](totals.csv)의 prior는 focus·other_floor·success·other_stop의 합계, new는 random·positive의 합계다. 합계와 하위 집단을 더하지 않는다. [종료 사유](stops.json)는 성공적으로 재시도한 경우 완료를 우선한다. 이전 거부 이유는 원본 trials.csv의 reason과 상태 전이의 event에 남는다.
- [고정 배치](fixtures.json)의 random은 무작위 12건, positive는 첫 정지 관측에서 Y가 150 mm 이상이고 어깨 검사를 통과한 12건이다. [선별 기록](screen.csv)에는 연속 69건을 모두 남겼다. include가 0인 57건은 선별에만 썼다. 기존 독립 평가군과 분리한 시뮬레이션 진단군이다.
- before_로 시작하는 열은 기준선이다. requested는 바닥만 미확인이라 경사 관측을 요청한 횟수, activated는 추가 점군을 실제 검사기에 전달한 횟수다. single_pass는 8방향 중 기존 5시점에 한 방향을 더해 후보 검사를 통과한 수다. floor_ms는 해당 시점들의 렌더링과 검사를 합친 CPU 경과 시간이다.
- transfer는 운반 도착, fresh는 바닥 확인, lower는 지지 확인 후 하강 단계 완료, opened는 해제, verified는 안착 확인, seated60과 home15는 각각 마지막 60·15프레임 판정이다. recovered는 기존 Strict, 안착, 복귀가 모두 통과한 경우다. elapsed_s는 모의 시간, residual_mm은 운반 예측에서 기존 보호 여유를 반영하고 남은 최소 여유다. steps는 600 Hz 물리 스텝, same_trajectory는 저장된 궤적 해시 일치 여부다.

## 바닥 거리와 카메라

- [기존 점군](original.csv)은 두 방식에서 같은 값임을 확인한 관측이다. index 2와 12는 최초 검사와 기존 1회 재시도다. x·y와 center_x·center_y는 각각 재측정 및 선행 통 중심(m)이다.
- [시점별 기록](cameras.csv)은 매 장면의 8개 방향과 전체 결합 1개, 추가 관측이 실행된 경우 원래 점군 1개를 포함한다. not_run은 미실행이다. pass는 거리 및 기하 조건 통과, used는 실제로 기존 검사기에 넘긴 조합이다. 후보별 작업 완료는 실행한 조합만 알 수 있다. 하나라도 통 형상이나 돌출 검사에 모순이 있으면 해당 장면에서 채택하지 않는다.
- camera는 +Y 쪽의 방위각(도), all은 8개 모두, original은 기존 5시점이다. side가 −1일 때 카메라 배치를 Y축 방향으로 반전한다. x_mm·y_mm·z_mm은 베이스 좌표계의 광학 중심이다. hole_mm은 매번 다시 맞춘 통 격자, locked_mm은 원래 재시도 격자에서의 최대 거리다. unseen은 원래 격자에서 4.5 mm를 넘은 지점 수다. worst_x_mm·worst_y_mm은 이 격자의 최대 지점 오프셋이다.
- grid_um은 원래 격자의 최근접 거리 289개를 µm 단위로 반올림해 공백으로 구분한 값이다. X가 바깥쪽, Y가 안쪽 순서인 17×17 배열이다. 두 축 모두 −40~40 mm, 간격 5 mm다. 승인에는 반올림 전 거리를 쓴다.
- [시야 범위](fov.csv)는 관측한 통 형상과 보정값으로 각 경사 카메라의 화면과 통 입구를 통과할 수 있는 격자점 수를 계산한다. 로봇 가림과 실제 깊이 측정을 반영하지 않은 기하 예측이다. [정지 대조](controls.csv)는 기존 5시점에서 중앙 반경 24 mm의 점을 인위적으로 누락시킨 진단이다. 실제 조작 횟수와 분리한다.
- [격자 지도](grid.png) · [시점별 비교](candidates.png) · [작업 단계별 결과](completion.png)

## 실행 위치와 버전

[버전과 해시](runs.json)에 소스 묶음, 입력 버전, 이미지 및 출력별 SHA-256을 기록했다. 각 비공개 CPU Notebook의 인터넷과 가속기는 껐다. 수치 결과는 각 버전의 `/kaggle/working/`, 비공개 원본은 `/kaggle/working/all-stock-normal/blocks/`에 보존한다. Git에는 수치 원장, 코드, 도표만 포함한다.

| 실행 | 목적 | 수치 원장 |
|---|---|---|
| [floorbase v1](https://www.kaggle.com/code/geekdele/so101-phase109-floorbase?version=1) | 신규 24건 기준선 | [trials.csv](floorbase/trials.csv) |
| [floorold v1](https://www.kaggle.com/code/geekdele/so101-phase109-floorold?version=1) | 기존 19건 | [trials.csv](floorold/trials.csv) |
| [floorpair v1](https://www.kaggle.com/code/geekdele/so101-phase109-floorpair?version=1) | 두 요청 장면을 포함한 직전 20건 | [trials.csv](floorpair/trials.csv) |
| [floornew v1](https://www.kaggle.com/code/geekdele/so101-phase109-floornew?version=1) | 신규 24건 추가 관측 | [trials.csv](floornew/trials.csv) |

네 하위 폴더에 같은 구조의 원장을 보존한다. setup.json은 실행 환경과 소스, mounts.json은 입력 검증, proof.json과 offsets.csv는 이전 7건과 운반 후보 234개를 대조한 증거다. 이 과거 기록은 새 시도에 포함하지 않는다. trials.csv는 최종 판정, stages.csv는 상태 전이, sensing.csv는 센서 검사와 추가 관측, options.csv는 파지·운반 계획, returns.csv는 HOME 계획, receipts.csv는 물리 스텝과 영상 대조 기록이다.

## 재현

저장소 루트의 Python 환경에서 실행한다. 수치 검산과 그림 작성에는 원본 블록이나 모델이 필요 없다.

```bash
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_floorscore.py
python research/phase109_floorfov.py
python research/phase109_floorplot.py
python -m unittest discover -s tests -p 'test_phase109_floor.py'
```

Cloud CPU에서 사용한 정지 대조와 선별 재현에는 기존 `.venv/so101-assets`의 [동일 버전 XML과 STL](../phase09-scene-check-v1/scene_check.json), MuJoCo 3.3.7과 EGL이 필요하다. 아래 명령은 해당 원장을 다시 쓴다.

```bash
work=$(mktemp -d)
python research/phase109_flooralloc.py "$work/alloc"
python research/phase109_floorchecks.py "$work/checks"
```

[실행 묶음 생성기](../../research/phase109_book.py)에 위 네 job 이름을 하나씩 지정해 `python research/phase109_book.py "$work/$job" "$job"`으로 만든다. 등록된 입력 5개의 비공개 출력과 동결한 depth.joblib을 읽기 전용으로 사용한다. 각 job의 등록본과 pull-job의 회수본, job-v1의 status·files 및 수치 파일을 확보한 경우 `python research/phase109_floorscore.py "$work"`는 기존 대조 규칙을 통과한 실행만 가져온다.
