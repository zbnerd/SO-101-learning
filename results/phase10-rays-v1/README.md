# Phase 10.9 · 2 mm 장애물과 고해상도 추가 검사 원장

[연구 보고서](../../reports/phase10_rays.md) · [직전 8방향 검사](../phase10-precheck-v1/README.md) · [결정 기록](../../DECISIONS.md)

## 어디서 확인할 수 있나

- [신규 24쌍 작업](paired.csv)과 [작업 집계](tasks.csv), [최종 실패 이유](stops.json)를 함께 읽는다. base_는 기존 f4baa77, 접두사 없는 열은 고해상도 추가 조건이다. same은 저장된 궤적 SHA-256 일치, checks는 센서 대조 건수다. arrival_home은 인양 유지 후 마지막 60프레임 안착과 마지막 15프레임 HOME 및 복귀를 독립 판정했다. recovered에는 기존 파지·운반·안착·복귀의 엄격한 성공 기준을 모두 적용했다.
- [선별 기록](screen.csv)과 [고정한 목록](fixtures.json)에는 신규 무선별 12건과 초기 관측에서 통 중심 Y가 150 mm 이상이고 어깨 검사를 통과한 첫 12건이 있다. 무선별은 6041000부터 6041022, 선별은 6043000부터 6043116까지 짝수 시드다. 선별용 59건 중 47건은 작업을 실행하지 않았다.
- [집계](totals.csv), [자세별 결과](by_scene.csv), [기존 오승인](misses.csv)은 사후 판정 결과다. 기존 49자세는 직전 111건 중 통 위에 도착한 자세다. 과거 궤적을 복원했고 과거 작업을 다시 실행하지 않았다. 신규 자세는 raybase에서 취득했다.
- [시간](timing.csv)에서 repeat_ms와 fine_ms는 렌더러를 준비한 상태에서 추가 8방향 촬영·검사를 각각 한 번씩 측정했다. 시드에 따라 측정 순서를 교차했다. 신규 폐루프의 wall_ms에는 추가 렌더러 생성과 해제도 포함하고 scan_ms는 그 안의 촬영과 판정만 측정했다. base_ms와 pre_ms는 두 실행의 기존 8방향 검사 시간이다. 단위는 모두 ms다.
- [정지 대조](controls.csv)는 Cloud CPU에서 수행했다. empty는 빈 통, static은 처음부터 장애물이 있는 통, late는 추가 검사에만 장애물이 나타나는 대조다. prior는 기존 거부를 모두 통과했는지, authorized는 실제 검사 함수가 하강 가능 상태를 기록했는지 나타낸다. 명령은 0건이다.
- [배치별 픽셀 높이](pixels.png) · [오승인 비교](outcomes.png) · [작업과 지연](work.png)

## 사후 판정과 픽셀 열

각 폴더의 cases.csv는 한 배치당 한 행이다. restored.csv로 자세의 물리 시각과 원본 블록 해시, 복원 오차를 확인한다. rays.csv에는 기존 검사가 놓친 2×2×4 mm 배치에서 깊이가 바뀐 픽셀만 저장했다. 판정이 끝나고 수집한 높이·오프셋·정답 정보는 정책 입력에 들어가지 않는다.

| 구분 | 의미 |
|---|---|
| subset | empty는 빈 통, stress는 기존 14위치, jitter는 신규 14위치를 X·Y축별 ±2 mm 범위에서 독립 이동한 별도 시험이다. standard와 targeted는 [기존 규격 83개](../phase10-precheck-v1/README.md)다. |
| combined | 이번 기준선이다. 기존 5시점과 8방향, 첫 돌출 보존을 함께 썼다. baseline·memory·multiview는 직전 실험과 호환하기 위한 중간 열이다. |
| repeat, fine | 기존 검사 통과 후 8방향을 각각 256×192, 512×384로 한 차례 더 촬영한 최종 승인이다. 같은 픽셀의 두 관측을 중복 합산하지 않는다. |
| minus, plus | 고해상도 8시점의 관측 좌표에 각각 높이 −0.5, +0.5 mm 편차를 합성한 사후 민감도 시험이다. 실제 보정 오차 분포를 뜻하지 않는다. |
| examined | 기존 승인을 받아 추가 거부 여부를 비교한 배치다. 기존 거부는 모든 방식에서 거부다. 추가 검사가 호출되지 않으면 해당 guard 열을 비워 둔다. |
| stage, visible, possible | 기존 검사 승인·재시도·복구 단계와 당시 사용한 카메라별 깊이 변화 픽셀 수, 상자만 그렸을 때의 픽셀 수다. |
| lo_, hi_ | 2 mm 시험의 사후 진단에서 기본 5시점에 기존 8방향 또는 고해상도 8방향을 각각 합친 결과다. 기존 거부 건도 이 분석에서는 두 해상도를 관찰했다. |
| visible, top, ideal | 앞에 lo_ 또는 hi_가 붙는다. 빈 통보다 0.05 mm 넘게 가까운 픽셀, 잡음 전 높이가 4 mm에서 ±0.01 mm 안인 픽셀, 잡음 전 높이가 3 mm를 넘는 픽셀이다. |
| outside, above, low, used | 관심 영역·통 안쪽 경계 탈락, 상단 제한 이상, 관측 바닥 위 3 mm 이하, 나머지 유효 돌출점이다. 네 수의 합이 visible이다. |
| lost, gained, pooled | 실제 높이 3 mm 초과점 중 탈락, 그 밖에서 유입, 전체 결합 점군에서 검출한 돌출점 수다. used = ideal − lost + gained다. |
| over25, over20 | 관측 높이 2.5 mm와 2 mm를 각각 초과한 점 개수만 사후 계산했다. 실제 거부 조건은 3 mm 초과로 유지했다. |
| truth_mm, sensed_mm | 깊이 영상에서 보정 광선을 역투영한 잡음 전 표면 높이와 실제 통 바닥의 차이, 잡음 적용 후 관측 높이와 추정 바닥의 차이다. floor_mm는 추정 바닥 오차다. |
| camera, u, v | 0~4는 기본 5시점이다. 5~12는 90°, 0°, 180°, 270°, 45°, 135°, 315°, 225° 순서이고 통 방향에 따라 Y축 부호를 반영한다. u, v는 해당 해상도의 픽셀 인덱스다. |
| totals.csv | empty에서는 1이 올바른 승인이고 장애물이 있으면 1이 오승인이다. misses 집단은 stress 중 기존 오승인만, hidden은 기본 시점에 상자 단독 표본이 있지만 실제 깊이 변화가 없는 경우만 센다. lt2는 표본이 두 개 미만인 배치 수다. |

## 버전과 출력

각 비공개 CPU Notebook은 인터넷과 가속기를 끄고 실행했다. 수치 출력은 각 버전의 `/kaggle/working/`, 원본은 작업 실행의 `/kaggle/working/all-stock-normal/blocks/`에 남겼다. 이 폴더의 로컬 경로는 `/workspace/SO-101-learning/results/phase10-rays-v1/`이다. 원시 센서·영상·모델·전체 물리 상태는 Git에 복사하지 않았다.

| 실행 | 목적·읽기 전용 입력 | 주요 원장 | 버전·해시 |
|---|---|---|---|
| [raybase v1](https://www.kaggle.com/code/geekdele/so101-phase109-raybase?version=1) | 신규 기존 방식 | [작업](raybase/trials.csv) | [검증](raybase/run.json) |
| [raynew v1](https://www.kaggle.com/code/geekdele/so101-phase109-raynew?version=1) | 신규 고해상도 검사 | [작업](raynew/trials.csv) | [검증](raynew/run.json) |
| [raya v1](https://www.kaggle.com/code/geekdele/so101-phase109-raya?version=1) | preold·presolo v1 | [판정](raya/cases.csv) · [광선](raya/rays.csv) | [검증](raya/run.json) |
| [rayb v1](https://www.kaggle.com/code/geekdele/so101-phase109-rayb?version=1) | prepair·prenew v1 | [판정](rayb/cases.csv) · [광선](rayb/rays.csv) | [검증](rayb/run.json) |
| [rayc v1](https://www.kaggle.com/code/geekdele/so101-phase109-rayc?version=1) | preprev v1 | [판정](rayc/cases.csv) · [광선](rayc/rays.csv) | [검증](rayc/run.json) |
| [rayd v1](https://www.kaggle.com/code/geekdele/so101-phase109-rayd?version=1) | raybase v1 | [판정](rayd/cases.csv) · [광선](rayd/rays.csv) | [검증](rayd/run.json) |

mounts.json에는 공통 입력 해시, setup.json 또는 probe.json에는 실행 소스와 장면, run.json에는 메타데이터와 수치 파일 SHA-256이 있다. 작업 폴더의 receipts.csv는 물리 표본과 센서 대조, stages.csv는 상태 전이, sensing.csv는 영상 판정, options.csv와 returns.csv는 경로 후보, proof.json과 offsets.csv는 과거 거부 원본 확인 결과다.

## 재현

저장소 루트에서 보존한 수치 검산과 그림 재생성은 다음과 같이 수행한다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_rayscore.py
python research/phase109_rayplot.py
python -m unittest discover -s tests -p 'test_phase109_rays.py'
```

로컬 신규군 고정과 정지 검사는 MuJoCo 3.3.7, EGL, 동일한 .venv/so101-assets를 사용한다.

```bash
work=$(mktemp -d)
python research/phase109_rayalloc.py "$work/alloc"
python research/phase109_raycontrol.py "$work/control"
```

[생성기](../../research/phase109_book.py)는 실행별로 `python research/phase109_book.py "$work/$job" "$job"`을 사용했다. 이전 입력 region-test v1, zo-proof v1, zo-bank v1, scale-gpu v2, scene-check v1과 표의 추가 출력을 각각 고정했다. rayd에는 먼저 검증한 raybase 결과가 필요하다. 등록한 실행명 폴더, pull-실행명 폴더, 실행명-v1의 status·files·수치 파일을 갖추고 `python research/phase109_rayrecord.py "$work"`로 소스·버전·입력 해시와 비공개 CPU 설정을 확인한다.
