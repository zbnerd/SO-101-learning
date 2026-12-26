# Phase 10.9 · 안착 직전 90° 한 대와 8방향 비교 원장

[연구 보고서](../../reports/phase10_solo.md) · [기준선 원장](../phase10-floor-v1/README.md) · [판정](../../DECISIONS.md)

## 두 종류의 실험

**폐루프 작업** — [paired.csv](paired.csv)는 87장면의 대응 결과다. 8방향 기준선은 기존 floorold 19건, floorpair 20건, floornew 24건과 이번 solobank 24건이다. 한 대 조건에서는 87건을 전부 실행했다. 비교에서 재사용한 63건을 이번 111회에 중복해 세지 않는다. [집계](totals.csv)의 prior는 success·recovered·stop, new는 random·positive의 합이다. [종료 사유](stops.json)에 모든 정지 장면을 남긴다.

- [배치](fixtures.json)의 random은 무선별 12건이다. positive는 첫 정지 관측에서 통 중심 Y가 150 mm 이상이고 어깨 검사를 통과한 첫 12건이다. [선별 기록](screen.csv)의 나머지 33건은 정지 선별만 했다. 두 집단과 기존 성공·실패 집단은 독립 일반화 성능 추정에 쓰지 않는다.
- before_ 열은 8방향이다. request는 추가 관측을 실제 요청한 횟수, same은 궤적 SHA-256 일치다. original_mm은 기본 재시도 최대 거리, fixed_mm과 measured_mm은 90° 관측 추가 후 원래 격자와 재추정 격자에서 잰 최대 거리다. eight_ms와 single_ms는 추가 렌더링과 검사에 걸린 CPU 경과 시간이다.
- transfer는 운반 도착, fresh는 바닥 확인, lower는 하강 단계 완료, opened는 해제, verified는 안착 확인이다. seated60·home15는 마지막 60·15프레임의 안착·복귀 판정이다. recovered 열은 기존 Strict와 안착 및 HOME을 모두 통과한 경우다. 같은 이름의 cohort 값은 직전 실험에서 복구한 11장면을 가리킨다. 중간 거부 후 성공한 경우 reason과 최종 판정이 다를 수 있다.
- [작업 결과와 지연](tasks.png) · [장애물 크기별 비교](obstacles.png) · [카메라별 근거](evidence.png)

**정지한 상태의 깊이 검사** — [empty.csv](empty.csv) 40건은 도착 당시 빈 통에 대한 재현 대조다. [occupied.csv](occupied.csv) 3,320건은 같은 자세에서 한 번에 하나씩 불투명 상자를 추가한 영상 검사다. [false_clear.csv](false_clear.csv)는 어느 한쪽이라도 잘못 승인한 부분집합이다. [장면별 표](by_scene.csv)와 [집계](probe_totals.csv)에서 standard는 고정 14곳 × 4크기, targeted는 빈 통 관측에서 선정한 9곳 × 3크기, combined는 둘의 합이다. group 간에는 중복이 있다. 안착·충돌을 시험하는 물리 실행은 없다.

- x_mm, y_mm은 실제 통 중심에서 베이스 축으로 잰 변위다. width, height는 정사각 단면의 폭과 높이(mm)다. 28·12·6 mm 정육면체와 3×3×5 mm 상자를 썼다. 좌표는 [사후 평가](../../research/phase109_occlude.py)의 렌더링에서만 사용했다. 장면의 기존 추정값과 잡음 규칙을 유지한다.
- stage는 마지막으로 사용한 검사다. first는 기본 5시점, retry는 같은 자세 재시도, extra는 두 번 모두 거리만 초과해 추가 관측한 경우다. single과 eight의 1은 바닥 승인이다. 점유 행에서 1은 오승인이다. verdict의 both는 둘 다 승인, single_only는 한 대만 승인, eight_only는 8방향만 승인, neither는 둘 다 거부다. triggered는 extra 진입 여부다. single_status·eight_status는 추가 판정만 표시하며 not_run은 미실행이다.
- visible은 빈 장면보다 0.05 mm 넘게 가까워진 픽셀 수, possible은 상자만 그렸을 때의 픽셀 수다. 순서는 상단과 기존 경사 4대, 호출 시 고정 90°, 이어서 기존 8방향 중 중복되지 않는 시점이다. +Y의 추가 순서는 90°, 0°, 180°, 270°, 45°, 135°, 315°, 225°다. −Y에서 8방향은 반전하며 한 대는 고정된다. base_px와 base_possible은 처음 5개 합계다. solo_px는 고정 90°의 실제 변화 수다.
- base_hidden은 기본 5시점에서 상자만 그리면 표본이 있으나 장면 안에서 변화가 0인 경우다. no_base_sample은 상자만 그려도 0이다. all_single_hidden은 base_hidden 중 한 대 방식이 사용한 전체 시점에서도 변화가 0이다. 개별 가림 물체는 분류하지 않았다.
- first_raised, retry_raised, solo_raised, raised_all은 기본·재시도·한 대 추가·8방향 결합에서 돌출점 수다. fixed 또는 locked를 포함한 추가 검사 열은 원래 격자 기준이다. post_one과 post_all은 기본 검사에서 이미 승인한 오승인에 한해 사후로 경사 시점을 강제로 더했을 때 돌출점 수다. post_one_veto·post_all_veto는 이 값이 1을 넘은 횟수다. 실제 결정과 분리했다. checked_images와 z_error_m은 사후 검사를 포함한 영상 수와 픽셀별 깊이 대조의 최대 오차(m)다.
- [별도 정지 대조](controls.csv) 57건과 [물체 ID 대조](segid.csv)는 40자세와 분리했다. [제외 기록](excluded.json)은 첫 장애물 렌더링의 식별자와 출력 해시다. occ로 시작하는 네 실험의 v1은 초기화되지 않은 물체 ID 때문에 전량 제외했다. v2에서 ID를 명시하고 모든 혼합 깊이를 픽셀별로 검증했다.

## 실행 위치와 버전

로컬 루트는 `/workspace/SO-101-learning/results/phase10-solo-v1/`이다. 아래 비공개 Kaggle CPU Notebook은 인터넷과 가속기를 끄고 버전을 지정해 기존 출력을 읽기 전용으로 연결했다. 버전별 수치는 `/kaggle/working/`, 작업 실행의 비공개 원본은 `/kaggle/working/all-stock-normal/blocks/`에 있다. 영상, 원시 센서, 가중치는 Git에서 제외한다.

| 폐루프 실행 | 대상 | 해당 도착 자세의 정지 검사 |
|---|---|---|
| [soloold v1](https://www.kaggle.com/code/geekdele/so101-phase109-soloold?version=1) · [trials.csv](soloold/trials.csv) · [해시](soloold/run.json) | 기존 19건 | [occold v2](https://www.kaggle.com/code/geekdele/so101-phase109-occold?version=2) · [obstacles.csv](occold/obstacles.csv) · [해시](occold/run.json) |
| [solopair v1](https://www.kaggle.com/code/geekdele/so101-phase109-solopair?version=1) · [trials.csv](solopair/trials.csv) · [해시](solopair/run.json) | 기존 20건 | [occpair v2](https://www.kaggle.com/code/geekdele/so101-phase109-occpair?version=2) · [obstacles.csv](occpair/obstacles.csv) · [해시](occpair/run.json) |
| [soloprev v1](https://www.kaggle.com/code/geekdele/so101-phase109-soloprev?version=1) · [trials.csv](soloprev/trials.csv) · [해시](soloprev/run.json) | 직전 24건 | [occprev v2](https://www.kaggle.com/code/geekdele/so101-phase109-occprev?version=2) · [obstacles.csv](occprev/obstacles.csv) · [해시](occprev/run.json) |
| [solonew v1](https://www.kaggle.com/code/geekdele/so101-phase109-solonew?version=1) · [trials.csv](solonew/trials.csv) · [해시](solonew/run.json) | 신규 24건 한 대 | [occnew v2](https://www.kaggle.com/code/geekdele/so101-phase109-occnew?version=2) · [obstacles.csv](occnew/obstacles.csv) · [해시](occnew/run.json) |
| [solobank v1](https://www.kaggle.com/code/geekdele/so101-phase109-solobank?version=1) · [trials.csv](solobank/trials.csv) · [해시](solobank/run.json) | 신규 24건 8방향 | 동일 자세로 검증 |

각 폴더의 run.json은 입력 버전·제출 코드·출력 해시, mounts.json은 입력 대조 결과다. 작업 폴더의 setup.json은 실행 환경과 소스, proof.json·offsets.csv는 기존 운반 거부 대조, trials.csv는 종료 결과, stages.csv는 상태 전이, sensing.csv는 관측, options.csv와 returns.csv는 계획, receipts.csv는 센서와 물리 표본 검산이다. 정지 검사 폴더의 probe.json에는 부모 실행과 소스 해시, restored.csv에는 복원 시각과 바닥 거리 재현 오차가 있다.

## 재현

저장소 루트에서 수치 검산과 그림 작성을 수행한다. 아래 과정에는 비공개 모델과 영상이 필요 없다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python research/phase109_soloscore.py
python research/phase109_soloaudit.py
python research/phase109_soloplot.py
python -m unittest discover -s tests -p 'test_phase109_solo.py'
```

선별과 정지 대조를 다시 쓰려면 MuJoCo 3.3.7, EGL과 동일 해시의 .venv/so101-assets가 필요하다.

```bash
work=$(mktemp -d)
python research/phase109_soloalloc.py "$work/alloc"
python research/phase109_solocontrols.py "$work/controls"
```

각 실행의 코드는 `python research/phase109_book.py "$work/$job" "$job"`으로 생성한다. 작업 5개가 먼저다. region-test v1의 depth.joblib·regions.json·locations.csv, zo-proof v1, zo-bank v1, scale-gpu v2, scene-check v1을 연결한다. 이후 정지 검사에는 해당 작업 v1도 연결한다. 등록본과 pull-실행명의 회수본, 실행명-v버전의 status·files와 수치 출력을 갖춘 경우 [수집기](../../research/phase109_solorecord.py)로 검증한다.

```bash
python research/phase109_solorecord.py "$work" soloold solopair soloprev solonew solobank
python research/phase109_solorecord.py "$work" occold/2 occpair/2 occprev/2 occnew/2
```

제외 이력만 다시 작성할 때는 네 정지 검사의 v1 출력으로 `python research/phase109_solorecord.py "$work" excluded`를 사용한다.
