# Phase 10.9 · 통과 블록 동시 관측 원장

[보고서](../../reports/phase10_views.md) · [결정 기록](../../DECISIONS.md) · [기준선 원장](../phase10-first-v1/firstobs/trials.csv)

## 비교 단위

[paired.csv](paired.csv)의 행은 `seed`당 1개다. `before_`는 기준선, 접두어가 없는 값은 추가 관측 방식이다. 기존 19건은 [firstobs v1](../phase10-first-v1/runs.json)을 재사용하고 새 방식을 같은 19건에서 실행했다. 신규 20건은 두 조건 모두 새로 실행했다. 총 39쌍 중 이번에 실행한 전체 작업은 59회다. [집계](totals.csv)의 prior는 success·focus·veto의 합계, new는 random·occlusion의 합계다. 서로 겹치는 행을 더하지 않는다.

| 파일 | 내용 |
|---|---|
| [grid.csv](grid.csv) | 두 개발 장면의 HOME 고정 카메라 탐색. dx와 dy는 기본 위치 대비 mm다. large와 small은 픽셀 수 순서다. necessary는 단일 깊이 관측의 기하 후보 여부다. |
| [pan.csv](pan.csv) · [refined.csv](refined.csv) | 단일 시점 점유 영역의 LOOK 출발 거부 대조, 기존 다중 시점 C와 승인 동작 후의 각 Y 시점. goal은 rad, min_mm은 LOOK 검사 거리, steps는 물리 스텝이다. 같은 회전에서 얻은 13행은 한 번의 동작이다. |
| [screen.csv](screen.csv) · [fixtures.json](fixtures.json) | 가림군을 고른 첫 정지 관측과 신규 두 집단의 고정 목록. 43건을 순서대로 살펴 조건을 충족한 첫 8건에만 include=1이다. 이외의 35건은 이 선별 단계에서만 관측했다. |
| [attempts.csv](attempts.csv) | 추가 관측을 요청한 장면의 카메라별 센서 판정, 승인과 거부 내역. 원본 영상과 정답은 없다. |
| [cameras.csv](cameras.csv) | 39건 각각의 5개 확인 쌍. not_run은 요청 조건 미충족, 선행 정지 또는 앞선 쌍의 성공으로 미실행한 후보로 결과가 미상이다. images는 블록 검출기에 들어간 이미지 수다. 통 확인부터 거부되면 0이다. |
| [visibility.csv](visibility.csv) | 확인이 성립한 장면만 별도 재현한 정답 마스크 채점. before는 최초 선택 시점, after는 동작 후 승인된 두 시점에서 각 5프레임이다. hidden은 로봇에 가려진 면적 비율, high_px는 기준 높이 50 mm 초과 픽셀 수다. |
| [outcomes.json](outcomes.json) | 각 집단의 실제 종료 사유. COMPLETE와 안전 정지를 구분한다. |
| [candidates.png](candidates.png) · [visibility.png](visibility.png) · [outcomes.png](outcomes.png) | 탐색 조건, 두 장면의 사후 시야 비교, 코호트별 단계 통과 수 |

`goal_rad`는 제안한 회전각, `approved_rad`와 `actual_rad`는 승인 목표와 실제 도달 각도다. `attempts`는 쌍 확인이 반환된 횟수다. 미확인 픽셀로 도중에 정지한 시도는 cameras.csv에서 확인한다. `confirmed`는 2×5프레임 검증, `selected`는 목표 위치 사후 채점, `verified`는 제어기 안착 확인, `recovered`는 안착과 HOME을 포함한 엄격한 작업 완료다. `issued`는 파지 단계 명령 프레임 수다. `look_ticks`와 `steps`는 600 Hz 물리 스텝, `pair_ms`는 요청부터 쌍 확인까지의 경과 시간이다. 동작을 포함하며 30초 모의 시간과 다르다.

## 실제 실행과 검증

[버전과 SHA-256](runs.json)에 등록한 [신규 기준선](viewbase/trials.csv), [기존 재실행](viewpair/trials.csv), [신규 재실행](viewnew/trials.csv) 각각의 하위 폴더에 같은 형식의 파일이 있다.

- trials.csv는 종료 사유와 물리 채점, stages.csv는 상태 전이, options.csv는 파지·운반 후보, returns.csv는 복귀 계획, sensing.csv는 관측과 분기 기록이다. receipts.csv는 물리 표본과 영상 재현 검증 영수증이다.
- setup.json은 버전과 소스 해시, mounts.json은 읽기 전용 입력 대조, proof.json과 offsets.csv는 이전 7개 블록과 거부 234건 대조본이다. 이 234건을 새 실행 수에 포함하지 않는다.
- 비공개 CPU Notebook [viewbase v1](https://www.kaggle.com/code/geekdele/so101-phase109-viewbase?version=1), [viewpair v1](https://www.kaggle.com/code/geekdele/so101-phase109-viewpair?version=1), [viewnew v1](https://www.kaggle.com/code/geekdele/so101-phase109-viewnew?version=1)의 인터넷과 가속기를 껐다. 출력은 각 `/kaggle/working/`의 수치 원장과 `all-stock-normal/blocks/`의 원본 블록으로 구분한다. 원본 센서, 블록 및 모델은 Git 배포에서 제외한다.

## 재현

저장소 루트의 Python 환경에서 원장 검산과 그림 두 개를 다시 생성한다. 첫 그룹에는 비공개 입력이 필요 없다.

```bash
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_viewscore.py
python research/phase109_viewplot.py
python -m unittest discover -s tests -p 'test_phase109_views.py'
```

로컬 진단은 Cloud CPU, Linux x86_64, Python 3.12.14, NumPy 2.2.6, SciPy 1.18.1, OpenCV 4.12.0, MuJoCo 3.3.7 EGL, Matplotlib 3.11.2, Noto Sans CJK KR을 썼다. 아래 명령은 저장된 로컬 진단 원장과 그림을 다시 쓴다. 기존 `.venv/so101-assets`의 XML·STL은 [장면 해시](../phase09-scene-check-v1/scene_check.json)와 일치해야 한다. 단일 시점 대조는 출발점에만 의존하므로 과거 기록 재현이 필요한 경우에만 viewlook에 `--single-audit`을 붙인다.

```bash
work=$(mktemp -d)
python research/phase109_viewgrid.py "$work/grid"
python research/phase109_viewlook.py "$work/look"
python research/phase109_viewalloc.py "$work/fixtures"
python research/phase109_viewaudit.py "$work/visibility"
```

[기준선](../../research/phase109_viewbase.py), [기존 장면 검증](../../research/phase109_viewpair.py), [신규 장면 검증](../../research/phase109_viewnew.py)의 비공개 실행 코드 묶음은 각각 `python research/phase109_book.py "$work/$job" "$job"`으로 생성한다. job은 viewbase, viewpair, viewnew 중 하나다. 원본 실행에는 이전에 고정한 다섯 입력과 동결된 depth.joblib이 필요하다. `python research/phase109_viewscore.py "$work"`는 등록 전후 코드와 메타데이터가 담긴 각 job, pull-job 폴더 및 job-v1의 status, files와 10개 수치 원장을 대조한 뒤에만 결과를 가져온다.
