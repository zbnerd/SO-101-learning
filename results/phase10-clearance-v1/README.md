# phase10-clearance-v1 · 어깨와 통 사이의 여유

[판정과 범위](../../reports/phase10_clearance.md) · [개발군의 기존 원장](../phase10-paired-v1/README.md) · [기준 결정 기록](../../DECISIONS.md)

무작위 큐브와 원형 통 한 개, 가림판 없음. 10.9 Span의 센서 기반 폐루프 실행이다. 131 mm 및 122 mm는 관측 불확실성이 4 mm이고 등록 통 반경이 적용될 때의 어깨 기본 필요 거리다. 시뮬레이션 진단용이며 실기 제어에 적용하지 않는다.

## 먼저 볼 파일

| 원장 | 내용 |
|---|---|
| [design.json](design.json) · [freeze.json](freeze.json) | 측정 규칙, 순서, 시드 구간과 정한 여유, 소스·입력 해시 |
| [quantiles.csv](quantiles.csv) · [allowance.png](allowance.png) | 관측 오차 분포와 각 장면의 최대 추종 오차 상한 |
| [results.csv](results.csv) · [outcome.png](outcome.png) | 개발과 새 시드의 전체·통과 가능·기존 통과 가능·추가 통과 가능 분모별 실측 |
| [paired.csv](paired.csv) | 한 시드당 두 정책의 도달 단계, 원인, 부하, 초기 접촉과 움직인 뒤 접촉, 위치·장면 해시 |
| [contrasts.csv](contrasts.csv) · [stops.csv](stops.csv) | 같은 시드의 획득·상실, 양측 대응 검정, 종료 사유 변화 |
| [geometry.csv](geometry.csv) | 방위각 근사로 131, 122, 117, 104.5 mm에서 재분류한 결과. 아래 두 거리는 물리 실행하지 않았다 |
| [dev_static.csv](dev_static.csv) · [test_static.csv](test_static.csv) | 무명령 상태의 실제 접촉점 수, 접촉 시 최소 부호 거리, 어깨와 통 외접원 간 거리 하한 |
| [fk.json](fk.json) · [scope.json](scope.json) | 정기구학 검산과 어깨 외 다른 거리 항목 불변 검사 |
| [visibility.csv](visibility.csv) · [frames.csv](frames.csv) · [pixels.png](pixels.png) | 과거 관측 거부 14건의 픽셀 근거와 전체 516프레임의 가림·분류 대조 |
| [gapcontact/contact.csv](gapcontact/contact.csv) · [contact_map.csv](contact_map.csv) | 새 시드 충돌 직전까지의 명령·관절각 해시와 마지막 물리 스텝의 형상·몸체 이름 |
| [attempt.json](attempt.json) | 0스텝 원장에서 관절 배열을 조회한 첫 실패와 수정 내역 |

`all`은 60건, `passable`은 122 mm 기준을 두 방식에 공통 적용한 분모, `old_passable`은 131 mm 기준의 공통 분모다. `added`는 122 mm에서만 통과 가능하다고 분류된 부분집합이다. 방위각 근사는 정책 입력이나 안전 승인이 아니다. `geometry.csv`의 각 행은 집단을 나누는 기준만 바꾼다. 열 `baseline`, `candidate`는 언제나 각각 131 mm와 122 mm 실행 결과다. `oracle_prior`는 개발군에서만 존재하는 과거 정답 인식 결과다.

`recovered`는 엄격한 완료, `arrival_home`은 인양 유지와 안정 안착 60프레임, HOME 15프레임 및 복귀 판정이다. 0스텝은 집계상 미완료이며 추종 오차는 공란이다. `initial_overlap`은 0시점 접촉 장면 수, `initial_contacts`는 접촉점 수다. `collision`은 실행 원장의 충돌 플래그다. `robot_bin_contacts`는 600 Hz로 적분하면서 직접 모은 로봇·통 접촉점 수다. `min_moving_wall_mm`은 움직인 에피소드에서 시작 자세와 모든 적분 시점에 계산한 해당 어깨 상자와 물리 통 외접원 사이의 최솟값이다. 다른 부위의 실제 최단 거리와 구분한다. 개발군의 기존 131 mm 원장에는 추가 접촉점·거리 집계가 없어 공란으로 두었다.

## 원본 수치와 실행 조건

- [panlogs](panlogs/run.json)에서 고정된 과거 5개 실행의 120개 블록을 검증했다. [tracking.csv](panlogs/tracking.csv)에서 `calibration`은 60개 선별 장면, `development`는 과거 무작위 60건의 대조 자료다. [pixels.csv](panlogs/pixels.csv)는 상단 분할 마스크와 실제 모델의 겹침, 종류, 상태, 신뢰도다.
- [pancamera](pancamera/run.json)는 같은 블록에 저장된 자세와 카메라 보정, 깊이 영상을 이용한다. [coverage.csv](pancamera/coverage.csv)는 가림 없는 큐브의 투영과 실제 픽셀 수, [front.csv](pancamera/front.csv)는 전면 재관측 시점의 높은 점과 통 벽 범위 안의 점 수다.
- [개발 A](gapdeva/run.json), [B](gapdevb/run.json), [C](gapdevc/run.json), [D](gapdevd/run.json)는 각각 15건이다. 기존 131 mm는 이전 실측을 재검산했다. 새 시드는 [131 mm A](gapbasea/run.json), [B](gapbaseb/run.json), [122 mm A](gapnewa/run.json), [B](gapnewb/run.json) 각 30건이다. 동명의 JSON에 배치와 정책을 기록했다.
- 각 실행 디렉터리에는 `setup.json`과 `mounts.json`의 실행·입력 정보, `run.json`의 버전과 원장 SHA-256, `trials.csv` 전체 결과, `stages.csv` 상태 전이, `sensing.csv` 관측과 검사, `options.csv` 후보와 기각, `returns.csv` 복귀 계획, `receipts.csv` 센서·블록 대조, `audit.csv` 사후 추종과 접촉 검사가 있다. `sweep` 행에 원래의 공용 외곽 반경과 참조 상한이 남는다. 어깨에만 적용한 좁은 범위의 거리 보정은 [실행 코드](../../research/phase109_gaprun.py)의 `allowance`와 [적용 검산](scope.json)에서 확인할 수 있다.
- [gapcontact](gapcontact/run.json)에서 [신규 기준선과 후보의 두 출력](gapcontact/inputs.json)을 읽기 전용으로 연결했다. 충돌 시드의 두 기록을 추출했다. 마지막 스텝의 표본은 접촉점당 한 행이다. 같은 두 형상에 접촉점이 여러 개일 수 있다. [모델 대조](../../research/phase109_gapmap.py)는 전체 형상별 몸체 ID 배열 해시가 일치해야 실행된다.
- 기존 가중치와 원본 영상, 복원용 블록, 모든 센서 배열은 비공개 입력과 출력에 남겼다. 저장소에는 검산에 필요한 수치와 코드만 포함했다.

## 로컬 재계산

저장소 루트에서 기존 프로젝트 가상환경을 사용한다. 원본 센서나 가중치를 받지 않고 수치·그림을 검증할 수 있다.

```bash
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD" MPLBACKEND=Agg
python so101_shoulder_check.py
python research/phase109_gapset.py
python research/phase109_gapscore.py
python research/phase109_gapplot.py
python -m unittest discover -s tests -p 'test_phase109_clearance.py'
```

MuJoCo 3.3.7과 `.venv/so101-assets`가 있는 경우 다음 명령으로 초기 상태와 어깨 보정 범위를 검증한다. 실기 명령은 발행하지 않는다.

```bash
python research/phase109_gapstatic.py dev /tmp/so101-gap-dev
python research/phase109_gapstatic.py test /tmp/so101-gap-test
python research/phase109_gapcheck.py /tmp/so101-gap-check
python research/phase109_gapmap.py /tmp/so101-gap-map
```

[실행 묶음](../../research/phase109_book.py)은 `python research/phase109_book.py /tmp/gapdeva gapdeva` 형태로 재구성한다. 이 명령은 실행 파일 생성만 한다. 제출본과 회수본을 별도로 보유한 경우 [수집기](../../research/phase109_gapset.py)로 `python research/phase109_gapset.py <수집폴더> gapdeva`처럼 수치와 메타데이터를 검증한다. 비공개 CPU 환경에서의 원본 실행에는 지정한 입력 버전과 권한이 필요하다.
