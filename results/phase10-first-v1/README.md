# Phase 10.9 · 첫 유효 관측과 HOME 검사 원장

[보고서](../../reports/phase10_first.md) · [결정](../../DECISIONS.md) · [요약](summary.json) · [검증 코드](../../research/phase109_firstscore.py)

기준은 9d623b9의 [postbase](../phase10-posture-v1/postbase/trials.csv)다. `seed`와 초기 상태 해시가 같은 장면을 한 쌍으로 비교한다. 좌표는 m, 각도는 rad, `_mm`는 mm, `tick`과 `steps`는 600 Hz 물리 스텝이다. `issued`는 파지 단계 명령 수다. LOOK은 `steps`와 단계 기록을 따로 확인한다.

| 원장 | 범위와 판독 방법 |
|---|---|
| [dependencies.json](dependencies.json) | 사전 확인한 입력과 기존 324개 예측의 수식 검산. 기존 관측 3개는 2장면에서 나왔다. |
| [first19.csv](first19.csv) · [paired.csv](paired.csv) | 19건의 정지 관측 및 실제 재실행 전후. first_tick은 첫 통 판정 시점이다. unknown은 여유 미상이다. |
| [failure_trace.csv](failure_trace.csv) · [visibility.csv](visibility.csv) | 관측 실패 3건의 실행 중 기록과 초기 시점의 별도 정답 렌더링. shift는 상단 카메라 Y 이동, idx는 전경 연결 영역, high_px는 5×5 확장 안에서 기준 높이가 50 mm를 넘는 픽셀 수다. hidden은 로봇에 가린 면적 비율이다. |
| [oracle19.csv](oracle19.csv) | 사후에 중심만 바꾼 민감도. frozen은 관측 당시의 반경과 여유를 쓴다. minimum은 통 추정이 없는 5942202에 한해 131 mm로 비교하며 관측 열은 비운다. |
| [alloc.csv](alloc.csv) · [observations.csv](observations.csv) · [look.csv](look.csv) | 신규 진단 300건 고정 배정과 명령 없는 정지 관측, 그중 미확인 72건의 기존 관측 절차. 두 분할은 각각 그룹별 50건이고 짝수 시드만 쓴다. |
| [errors.csv](errors.csv) · [counts.csv](counts.csv) · [quantiles.csv](quantiles.csv) | 최초 유효 관측 1건 또는 결측을 장면별로 기록한다. reference_change는 측정 가능할 때만 채점한 동일 여유 기준의 배제 여부 변화다. outside_mm은 중심 오차에서 부호 있는 반경 오차를 뺀 값이다. prior_outside_mm은 105 mm 등록 하한 적용 후의 값이다. |
| [missingness.csv](missingness.csv) | 정답 중심으로 공통 최소 요구 거리 131 mm에서 계산한 사후 결측률. 미확인을 제어 성공이나 거부로 바꾸지 않는다. |
| [placement.png](placement.png) · [errors.png](errors.png) | 0 rad 배치 경계 확대, 정지와 시야 변경 후 최초 측정의 오차 누적분포 |
| [runs.json](runs.json) · [setup.json](firstobs/setup.json) · [mounts.json](firstobs/mounts.json) | 비공개 CPU 버전, 런타임, 입력·코드·수치 결과 SHA-256 |
| [trials.csv](firstobs/trials.csv) · [options.csv](firstobs/options.csv) · [stages.csv](firstobs/stages.csv) | 19건의 종료·독립 채점, 파지 후보와 오프셋, 상태 전이. options의 행 수와 고유 후보 수는 다르다. |
| [sensing.csv](firstobs/sensing.csv) · [returns.csv](firstobs/returns.csv) · [receipts.csv](firstobs/receipts.csv) | 관측·어깨 검사·운반 예측, HOME 계획, 원본 블록 해시와 영상 대조 |
| [proof.json](firstobs/proof.json) · [offsets.csv](firstobs/offsets.csv) | 과거 7개 블록 검증과 원래 기각 234건의 대조본. 이번 실행 횟수에 합산하지 않는다. |

## 로컬 재검산

저장소 루트에서 연구용 Python 환경을 사용한다. 첫 명령 묶음은 저장한 원장만으로 실행된다. 그림에는 Noto Sans CJK KR이 필요하다.

```bash
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_firstscore.py --preflight
python research/phase109_firstscore.py
python research/phase109_firstplot.py
python -m unittest discover -s tests -p 'test_phase109_first.py'
```

## 관측 수집 재현

Cloud CPU, Linux x86_64, Python 3.12.14, MuJoCo 3.3.7, NumPy 2.2.6, SciPy 1.18.1, OpenCV 4.12.0, Matplotlib 3.11.2, EGL을 사용했다. 기존 `.venv/so101-assets` 아래 XML·STL은 [장면 해시](../phase09-scene-check-v1/scene_check.json)로 검증한다. 아래 명령은 이 폴더의 관측 원장을 다시 쓴다. 첫 명령은 [배정](../../research/phase109_observations.py)만 먼저 고정한다.

```bash
work=$(mktemp -d)
python research/phase109_observations.py
python research/phase109_observations.py "$work/fixed"
python research/phase109_lookerrors.py "$work/look"
python research/phase109_failure_views.py "$work/views"
python research/phase109_firstscore.py
python research/phase109_firstplot.py
```

[시야 변경](../../research/phase109_lookerrors.py)은 첫 유효 통 관측까지만 수행한다. 로컬에 없는 분류기가 필요하면 중단하도록 했다. 이번에는 해당 분기 0건이다. [가림 검산](../../research/phase109_failure_views.py)은 정답 ID를 오프라인에서만 읽는다. 실험의 제어 분기에는 정답이나 집계 파일이 들어가지 않는다.

## 19장면 재실행의 출처

[비공개 firstobs v1](https://www.kaggle.com/code/geekdele/so101-phase109-firstobs?version=1)은 CPU 전용, 인터넷·가속기 비활성, [기존 출력 5개](runs.json) 읽기 전용이다. 원본은 `/kaggle/working/all-stock-normal/blocks/`와 같은 모드의 NPZ에 있다. 입력 모델, 센서 원본과 블록은 Git에 포함하지 않는다.

[생성 코드](../../research/phase109_book.py)의 `python research/phase109_book.py "$work/firstobs" firstobs`로 동일 코드 묶음을 로컬에서 생성할 수 있다. [실행 진입점](../../research/phase109_firstobs.py)은 고정 19건에서 [어깨 검사](../../research/phase109_firstgate.py)를 호출한다. 기존과 동일한 비공개 입력이 필요하며 임의의 대체 모델을 허용하지 않는다. 검산기에 작업 폴더를 인자로 주는 경우에는 `firstobs`의 원본과 `pull-firstobs`의 등록본, `firstobs-v1`의 상태(status), 목록(files), 위 CSV 7개와 JSON 3개가 필요하다. 소스와 입력 해시가 맞을 때만 원장을 가져온다.
