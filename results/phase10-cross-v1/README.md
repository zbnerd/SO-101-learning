# Phase 10.9 · 가림판 뒤의 블록과 측면 깊이 검사

[연구 보고서](../../reports/phase10_cross.md) · [결정](../../DECISIONS.md) · [이전 단계](../phase10-span-v1/README.md)

## 원장 읽기

| 파일 | 내용 |
|---|---|
| [fixtures.json](fixtures.json) · [screen.csv](screen.csv) | 신규 연속 12건과 첫 관측으로 선별한 12건이다. 선별에서 탈락한 37건은 전체 작업 미실행으로 남겼다. |
| [control.json](control.json) · [sidefirst](sidefirst.json) · [sidenext](sidenext.json) · [sidelast](sidelast.json) | 단일 블록 128건의 초기 상태 목록, 실제 작업과 관측 대조의 배정이다. 신규 작업은 별도 실행이다. |
| [기존 가림](../phase10-span-v1/hidden.json) · [grid.csv](grid.csv) · [more.json](more.json) | 기존 두 블록 60건과 신규 72개 후보 중 56개 적격 배치다. 제외한 16건도 사유를 남겼다. |
| [previous.csv](previous.csv) · [more.csv](more.csv) · [예시](example.png) | 정지 상태에서 두 블록의 가시 픽셀 수, 시점별 남은 격자와 깊이 해시다. 실제 위치와 물체 마스크는 사후 검산에만 썼다. |
| [negative.csv](negative.csv) · [그림](negative.png) | 같은 두 블록 배치에서 기존 Span, 차폐 시 정지 Lock, 측면 검사 Cross가 파지 계획 직전까지 잘못 진행했는지 표시한다. |
| [single.csv](single.csv) · [low.csv](low.csv) · [shadow.csv](shadow.csv) · [views.csv](views.csv) · [그림](views.png) | 단일 블록 정지 관측, 낮은 카메라 예비 실험, 추가 카메라에서 팔만 지운 대조, 시점별 집계다. pilot 두 행군은 기존 장면의 부분집합이다. |
| [margin.csv](margin.csv) · [bin.csv](bin.csv) | 실제 배치와 측정 중심 간 거리 검산, 통 미확인 22건의 상단 카메라 이동 진단이다. 후자는 로봇을 정지한 채 원래 세 시점에 네 번째 시점 하나만 추가한다. |
| [paired.csv](paired.csv) · [changes.csv](changes.csv) · [tasks.csv](tasks.csv) · [그림](completion.png) | 작업 128쌍, 성공 여부가 바뀌거나 같은 가림판에서 계획 진입이 달라진 장면, 장면군별 단계 합계다. |
| [latency.csv](latency.csv) | prepare는 두 블록 관측 시작부터 중단까지, side_check는 정면 기준 광선 계산부터 마지막 측면 깊이 확인까지의 시간이다. 후자는 촬영과 비공개 센서 기록을 포함한다. |
| [summary.json](summary.json) · [excluded.csv](excluded.csv) · [제외한 소스](rejected/phase109_cross.py.txt) | 재실행한 작업 수, 안전 기록, 승인·거부 이유, 추가 깊이 대조와 실패한 초기 설정이다. |

거리는 이름에 mm가 붙으면 mm, 그 외 좌표는 m다. steps는 600 Hz 적분 횟수다. 미측정값은 빈칸이다. hidden_original과 hidden_added는 각각 해당 블록이 상단과 정면에서 모두 0픽셀일 때 1이다. 둘 중 하나만 가려져도 단일 블록으로 오인할 수 있다. 오승인에는 두 블록 중 어느 쪽을 선택했는지와 관계없이 계획 직전까지 도달한 경우를 모두 넣었다. 실제 파지 명령은 이 시험에서 불가능하다.

base는 원래 상단·정면, a와 각도는 해당 시점 한 대 추가, both는 270°와 90°를 모두 추가한 결과다. cells는 블록 중심이 남을 수 있는 4 mm 격자 수다. upper_mm는 이 격자를 감싸는 직사각형 대각선이다. continue_checks는 다음 검사를 허용한다. 숨은 블록이 없다는 일반적인 증명이나 이동 승인이 아니다. margin의 min_cover_margin_mm는 실제 블록에서 측정한 통 중심까지의 최소 거리에서 110 mm와 격자 반대각선을 뺀 값이다.

단일 블록의 clean_은 가림판 없는 기존 방식의 전체 작업, 접두어 없는 물리 지표는 고정 30 mm 가림판을 둔 Cross의 전체 작업이다. clear_plan은 가림판 없는 Cross, plate_plan은 같은 가림판의 Span, lock_plan은 같은 가림판의 Lock을 파지 계획 직전에 중단한 대조다. cross_plan은 실제 Cross가 해당 단계에 진입했는지 표시한다. 이 네 값과 접근 경로가 생성된 plan을 구분한다. recovered는 엄격한 성공, arrival_home은 인양 유지와 안착 60프레임, HOME 15프레임 및 복귀를 뜻한다. same은 물리·제어 궤적 해시의 일치 여부다. local_sigma_mm와 run_sigma_mm는 로컬 정지 상태와 실제 작업의 통 불확실성이다. 4 mm 경계에서 판단이 달라지면 sigma_changed가 1이다. gate는 실제 검사에서 관측 회전 전에 적용한 조건이다. views는 추가 촬영 횟수, identical은 정지 재현과 해시가 일치한 횟수다.

## 실행별 근거

| 비공개 CPU v1 | 대상 | 수치 원본 |
|---|---|---|
| [sidehide](sidehide/run.json) | 기존 두 블록 60 × 3 | [관측](sidehide/boundary.csv) |
| [sidemore](sidemore/run.json) | 신규 두 블록 56 × 3 | [관측](sidemore/boundary.csv) |
| [crossbase](crossbase/run.json) | 신규 24, 가림판 없는 Span | [작업](crossbase/trials.csv) |
| [sidenew](sidenew/run.json) | 신규 24, 고정 가림판과 Cross | [작업](sidenew/trials.csv) |
| [sidefirst](sidefirst/run.json) | 기존 A·B 48, 대조 48 × 3 | [작업](sidefirst/trials.csv) · [관측](sidefirst/boundary.csv) |
| [sidenext](sidenext/run.json) | 기존 C와 가림 선별 32, 신규 포함 대조 56 × 3 | [작업](sidenext/trials.csv) · [관측](sidenext/boundary.csv) |
| [sidelast](sidelast/run.json) | 직전 단계 신규였던 24, 대조 24 × 3 | [작업](sidelast/trials.csv) · [관측](sidelast/boundary.csv) |

기존 104건의 가림판 없는 작업은 [이전 원장](../phase10-span-v1/paired.csv)과 그 실행별 원본을 사용했다. 실행별 run.json에 기기·비공개 여부와 수치 출력 해시, [mounts.json](sidenew/mounts.json)에 읽기 전용 원본 버전 및 해시, [setup.json](sidenew/setup.json)에 소스와 실행 설정을 기록했다. proof.json과 offsets.csv는 원본 검산, options.csv는 계획 후보·기각 사유, sensing.csv는 관측·판정, returns.csv는 복귀, stages.csv는 상태 전이, receipts.csv는 적분·센서 검산이다. 센서와 모델은 비공개로 보존한다. 블록 원본은 각 작업의 `/kaggle/working/all-stock-normal/blocks/`, 로컬 수치는 `/workspace/SO-101-learning/results/phase10-cross-v1/`에 있다.

초기 여섯 실행 [crosshide](crosshide/run.json), [crossmore](crossmore/run.json), [crossa](crossa/run.json), [crossb](crossb/run.json), [crossc](crossc/run.json), [crossnew](crossnew/run.json)는 센서가 실행되지 않아 비교에서 전부 제외했다. 초기 소스와 수치 기록의 해시도 검증한다.

## 재현 방법

저장소 루트에서 아래 명령으로 수치 검산과 그래프를 재생한다. 원래 비공개 모델은 이 과정에 필요하지 않다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_crossscore.py
python research/phase109_crossplot.py
python -m unittest discover -s tests -p 'test_phase109_cross.py'
```

배정과 정지 진단을 다시 만들려면 MuJoCo 3.3.7과 [검증된 자산](../phase09-scene-check-v1/scene_check.json)이 필요하다. 아래 명령은 기존 진단 원장을 다시 쓴다. 로봇 명령과 목표 분류기 실행은 없다.

```bash
python research/phase109_crossalloc.py ../scratch/cross-alloc
python research/phase109_crosspairs.py
python research/phase109_crosssplit.py
for part in audit height shadow margin bin example; do
    python "research/phase109_cross${part}.py" "../scratch/cross-${part}"
done
```

[생성기](../../research/phase109_book.py)에 유효 실행 이름을 전달하면 비공개 CPU용 코드 묶음을 생성한다. 예를 들어 `python research/phase109_book.py ../scratch/sidenew sidenew`를 쓴다. 원본 모델이 필요한 작업은 사용자가 허용한 비공개 CPU에서만 고정 버전 입력을 읽기 전용으로 연결했다. 전송본, 회수한 코드, 상태·파일 목록과 수치 파일은 각각 실행이름, pull-실행이름, 실행이름-v1 디렉터리에 둔다. [수집기](../../research/phase109_crossrecord.py)를 `python research/phase109_crossrecord.py ../scratch sidenew`처럼 호출해 코드·입력·출력과 센서 검산 기록을 검증한다.
