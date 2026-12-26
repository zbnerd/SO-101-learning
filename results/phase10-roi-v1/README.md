# Phase 10.9 · 전체 화면과 통 주변 관심 영역의 비교

[보고서](../../reports/phase10_roi.md) · [직전 고해상도 검사](../phase10-rays-v1/README.md) · [판정 기록](../../DECISIONS.md)

## 원장 찾기

| 자료 | 쓰임 |
|---|---|
| [작업 비교](paired.csv), [집단별 작업](tasks.csv), [종료 사유](stops.json) | 새 24장면의 전체 화면과 관심 영역 폐루프 결과. base_는 전체 화면이다. same은 궤적 SHA-256 일치다. |
| [선별 원장](screen.csv), [고정한 24장면](fixtures.json) | 무선별 6071000~6071022와 초기 관측으로 고른 +Y 진단군. 6073000~6073112의 짝수 시드 57개를 확인하고 통 중심 Y가 150 mm 이상이며 어깨 검사를 통과한 첫 12개를 사용했다. 선별로 끝난 45건은 작업 미실행이다. |
| [기존 검사 통과 후 장애물 판정](triggers.csv) | 5시점과 저해상도 8시점으로 발견하지 못해 고해상도 검사까지 넘어온 배치다. 이전 28건과 신규 사례를 포함한다. |
| [전체 집계](totals.csv) | empty에서 값 1은 올바른 승인이다. 장애물이 있는 나머지 조건에서는 오승인이다. small은 stress와 jitter만 합친 값이다. |
| [자세별 비용](by_scene.csv), [경과 시간](timing.csv) | 한 자세당 실행 순서를 바꾼 3회 중앙값과 자세 간 분포다. closed는 신규 실제 폐루프의 고해상도 검사 구간이다. |
| [로컬 정지 대조](controls.csv) | 실제 검사 함수에 빈 통 1건, 처음부터 장애물이 있는 static 14건, 추가 검사에서만 보이는 late 14건을 넣었다. 하강 명령은 없다. |
| [시점별 관심 영역](coverage.png), [시간 분포](timing.png), [판정과 작업](outcomes.png) | 수치 원장에서 다시 생성한 그림이다. |

## 측정값 읽기

- **cases.csv**의 한 행은 도착 자세 하나와 장애물 배치 하나다. empty는 빈 통, stress는 기존 고정 14곳의 2×2×4 mm 상자, jitter는 그 중심을 X·Y 방향으로 각각 최대 2 mm 이동한 조건이다. edge는 (±88, 0), (0, ±88), (±62, ±62) mm 8곳이다. standard 56건과 targeted 27건은 [기존 규격](../phase10-precheck-v1/README.md)이다. 원점은 실제 통 중심이고 축은 베이스 좌표계다. 위치 정보는 사후 채점에만 썼다.
- combined는 f4baa77에서 도입한 기본 5시점과 저해상도 8방향까지의 승인이다. full은 기존 512×384 추가 검사, roi는 같은 투영에서 통 주변 사각형만 읽기, tile은 그 사각형만 다시 렌더링한 별도 비교다. 모든 방식은 기존 거부를 보존한다. diagnostic이 1이면 앞에서 거부한 벽 근처 사례를 사후 검사한 것이다. combined와 diagnostic이 모두 0이면 이후의 세부 검사 결과를 공란으로 남긴다.
- guard는 거부·통과 사유, peak는 개별 방향과 결합 평가의 돌출점 최댓값, raised는 5+8시점 전체 결합의 돌출점 수, rim은 통 테두리 점 수다. pooled_mm와 locked_mm는 재추정 및 기존 격자의 최근접 바닥까지의 최대 수평 거리다. 승인에 두 값 모두 4.5 mm 이하를 요구한다.
- **views.csv**는 추가 검사 또는 별도 벽 진단에 사용된 8개 경사 시점의 기록이다. angle은 +Y 통 기준 각도이며 −Y 통이면 부호를 반전한다. left, top은 포함, right, bottom은 제외하는 512×384 영상 좌표다. original은 기존 200 mm 주변 점군의 점 수, needed는 안전 판정에 영향을 줄 수 있는 부피 안의 점 수, kept는 관심 영역 방식으로 확보한 해당 점 수다. depth_delta_m과 delta_m은 전체 화면과 대조한 최대 깊이 및 점 좌표 오차다. tile_changed는 부분 렌더링에서 깊이가 달라진 픽셀 수, tile_over_50um은 차이가 0.05 mm를 넘긴 수다. tile_delta_m은 최대 깊이 차이다.
- **times.csv**에는 세 방식별 촬영과 점군 생성 시간 capture_ms, 판정 시간 check_ms, 합계 ms를 기록했다. 미리 준비한 렌더러를 썼다. rep은 반복 번호, position은 한 반복 안에서 측정한 순서다. 각 방식이 각 순서에 한 번씩 온다. saved_pct는 자세별 두 중앙값으로 계산한 절감률이다. fraction은 읽은 픽셀 수를 8×512×384로 나눈 값이다.
- **paired.csv**의 base_ms는 전체 화면용 렌더러 준비와 정리를 포함한 시간, base_scan_ms는 촬영·판정 시간이다. wall_ms와 scan_ms는 기존 렌더러를 재사용하는 관심 영역 검사 시간이다. pre_ms는 해당 실행에서 직전 저해상도 8시점을 처리한 시간이다. arrival_home은 인양 유지와 60프레임 안착·15프레임 HOME 및 복귀를 요구한다. recovered는 기존 파지·운반부터 안착과 복귀까지 모든 엄격한 기준을 적용한다.

## 실행과 보관

각 실행의 원본은 인터넷과 가속기를 끈 비공개 CPU Notebook의 `/kaggle/working/`에 있다. 작업 실행의 원시 블록은 `/kaggle/working/all-stock-normal/blocks/`에 보존했다. 수치 원장의 로컬 위치는 `/workspace/SO-101-learning/results/phase10-roi-v1/`이다. 원본 영상·센서·모델·복원용 전체 물리 상태는 Git에 포함하지 않았다.

| 실행 | 읽기 전용 입력과 범위 | 주요 결과 | 검증 |
|---|---|---|---|
| [roibase v1](https://www.kaggle.com/code/geekdele/so101-phase109-roibase?version=1) | 신규 24건 전체 화면 | [작업](roibase/trials.csv) | [해시](roibase/run.json) |
| [roinew v1](https://www.kaggle.com/code/geekdele/so101-phase109-roinew?version=1) | 신규 24건 관심 영역 | [작업](roinew/trials.csv) | [해시](roinew/run.json) |
| [roia v1](https://www.kaggle.com/code/geekdele/so101-phase109-roia?version=1) | preold, presolo v1 | [판정](roia/cases.csv) · [시점](roia/views.csv) · [시간](roia/times.csv) | [해시](roia/run.json) |
| [roib v1](https://www.kaggle.com/code/geekdele/so101-phase109-roib?version=1) | prepair, prenew v1 | [판정](roib/cases.csv) · [시점](roib/views.csv) · [시간](roib/times.csv) | [해시](roib/run.json) |
| [roic v1](https://www.kaggle.com/code/geekdele/so101-phase109-roic?version=1) | preprev, raybase v1 | [판정](roic/cases.csv) · [시점](roic/views.csv) · [시간](roic/times.csv) | [해시](roic/run.json) |
| [roid v1](https://www.kaggle.com/code/geekdele/so101-phase109-roid?version=1) | roibase v1 | [판정](roid/cases.csv) · [시점](roid/views.csv) · [시간](roid/times.csv) | [해시](roid/run.json) |

mounts.json은 공통 입력, setup.json과 probe.json은 실행 환경 또는 원본과 코드, run.json은 버전과 SHA-256 기록이다. restored.csv에는 도착 시각·복원 오차가 있다. 폐루프의 receipts.csv는 원본 및 센서 대조, sensing.csv는 관측, options.csv는 계획, returns.csv는 복귀, stages.csv는 상태 전이다. proof.json과 offsets.csv는 기존 운반 거부의 원본 대조 기록이다.

## 재현

저장소 루트에서 보존한 수치를 검산하고 그림과 테스트를 다시 실행한다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_roiscore.py
python research/phase109_roiplot.py
python -m unittest discover -s tests -p 'test_phase109_roi.py'
```

최초 배치 고정과 정지 대조는 Cloud CPU에서 MuJoCo 3.3.7, EGL과 동일한 .venv/so101-assets를 사용했다.

```bash
work=$(mktemp -d)
python research/phase109_roialloc.py "$work/alloc"
python research/phase109_roicontrol.py "$work/control"
```

[생성기](../../research/phase109_book.py)를 실행별로 `python research/phase109_book.py "$work/$job" "$job"`으로 호출했다. 공통 읽기 전용 입력은 region-test v1, zo-proof v1, zo-bank v1, scale-gpu v2, scene-check v1이다. 사후 검사는 표에 있는 각 작업의 원본 출력도 사용한다. roid는 검증한 roibase 출력에 의존한다. 등록한 실행명 폴더, pull-실행명 폴더, 실행명-v1 폴더의 status·files·수치 출력을 갖추고 `python research/phase109_roirecord.py "$work"`로 검증했다.

## 별도 Cloud CPU 대조

- [경계 픽셀 분석](../../research/phase109_roiborder.py)은 기존 도착 자세의 빈 통에서 tile과 full의 깊이 차이가 0.05 mm를 넘은 20시점을 골랐다. 같은 배치의 HOME에서 재관측하고 [픽셀과 3×3 이웃 깊이](border.csv)를 썼다. 로봇 자세와 물체 위치는 원래 안착 직전과 다르다. 원본 재현 결과와 합산하지 않는다.
- [비용 분리](../../research/phase109_roicost.py)는 합성 빈 통 6개의 HOME 자세에서 네 방법을 4회씩 순서를 바꿔 측정했다. [반복 원장](cost.csv)의 original은 기존 전체 화면, trim은 전체 투영 후 유효 부피로 필터링, cpu_crop은 전체 깊이를 읽은 뒤 CPU에서 사각형을 잘라 투영, roi는 깊이 읽기부터 사각형을 제한한 방식이다. 같은 판정과 같은 유효 점을 요구했다.

```bash
python research/phase109_roiborder.py "$work/border"
python research/phase109_roicost.py "$work/cost"
```
