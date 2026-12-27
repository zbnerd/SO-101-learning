# Phase 10.9 · 회전 전 전경 지름과 카메라 가림

[연구 보고서](../../reports/phase10_span.md) · [채택 범위](../../DECISIONS.md) · [직전 연구와 기준선 원장](../phase10-twin-v1/README.md)

## 결과를 읽는 순서

| 원장 | 내용 |
|---|---|
| [dual.csv](dual.csv) · [time.csv](time.csv) · [그림](time.png) | 두 블록 154쌍의 관측 중단점, 시간 및 순서를 바꾼 결과다. [이전 후보 192건](../phase10-twin-v1/grid.csv)과 [적격 배치 154건](../phase10-twin-v1/pairs.json)을 고정했다. |
| [hidden.json](hidden.json) · [blind.csv](blind.csv) · [그림](example.png) | 상단에서 한쪽만 온전히 드러난 12건에 각 5가지 가림 조건을 적용한 배치와 시점별 가시 픽셀 수다. 픽셀 정답은 진단에만 쓴다. |
| [obstruction.csv](obstruction.csv) · [reference.csv](reference.csv) | 두 블록 60건과 단일 블록 104건 × 2조건에서 센서의 빈 작업대 기준을 검사했다. blocked는 작업대 앞에서 막힌 기준 광선 수다. |
| [occluded.csv](occluded.csv) · [conditions.csv](conditions.csv) · [그림](conditions.png) | 60개 조건별 세 방식의 파지 계획 직전 도달 여부, 중단 요인과 집계다. 같은 배치의 반복을 독립 표본으로 취급하지 않는다. |
| [screen.csv](screen.csv) · [fixtures.json](fixtures.json) | 신규 선별 76건 중 include가 1인 12건과 별도 무선별 12건을 배정했다. 나머지 64건은 관측만 했다. |
| [paired.csv](paired.csv) · [tasks.csv](tasks.csv) · [그림](completion.png) | 단일 블록 104쌍의 같은 시작 상태에서 얻은 결과와 단계별 합계다. source가 기준선이고 job이 변경 후 실행이다. |
| [rejected.csv](rejected.csv) | 18개 접근 계획 거부의 후보 수와 기각 이유, 운반 시작 최소 여유의 최댓값, 공통 어깨 각도 및 해당 각도의 최대 여유다. sweep_links는 시작 간섭으로 거부한 후보의 경로 검사에서 기록된 링크다. |
| [summary.json](summary.json) | 전체 작업을 새로 실행한 128회의 물리 스텝 수와 안전 결과, 조건별 정지 사유와 검사 비용이다. |

두 블록 시험은 관측 회전만 실행한다. selected는 자세 추정 진입이고 plan과 각 제어기 이름의 값은 파지 계획 직전 도달 여부다. plan이 1일 때도 실험 중단점에서 정지했다. steps는 600 Hz 적분 횟수다. packets는 상단과 정면을 묶은 관측 기록 수, detections는 원장에 기록된 검출 호출 수다. prepare_ms는 관측 준비 함수 전체의 경과 시간이며 check_ms는 전경 추출과 지름 계산 시간이다. time.csv의 Guard와 Span 행은 각각 그 방식을 먼저 실행한 쌍이다. turn은 기준선에서 회전했고 no_turn은 회전하지 않은 경우다. saved_s는 모의 시간 차이다.

가림 조건 open은 가림판 없음, fixed는 빈 작업대 기준과 현재 장면 양쪽에 있음, new는 현재 장면에만 있음이다. width와 지름, 각 목표 중심까지의 수평 거리는 mm다. both_hidden은 원래 블록이 선택된 상단과 정면 양쪽에서 모두 0픽셀이었음을 뜻한다. 두 블록 모두 보이지 않는다는 뜻으로 해석하면 안 된다. Protected는 Span에서 지름을 통과한 경우 정면 기준 광선을 추가 검사한 진단군이다.

단일 블록 작업 원장의 first는 HOME에서 통 미확인 시 unknown, 통 확인 시 어깨 검사 결과, checked는 지름 계산 여부, final은 목표 중심 검사 횟수다. selected는 기존 10 mm 이내 선택 채점이다. arrival_home은 인양 유지, 마지막 60프레임 안착과 15프레임 HOME 및 복귀다. recovered는 이 조건과 기존 엄격한 성공을 모두 충족한 경우다. same은 물리·제어 궤적 해시 일치, frames는 센서 재현 검산 건수다. base_는 해당 장면의 기준선이다. 검사를 하지 않은 칸은 비워 두었다.

## 비공개 CPU v1 실행

| 이름 | 조건 | 수치 원본 | 버전과 해시 |
|---|---|---|---|
| spanprobe | 두 블록 154건 × 2 | [승인 중단점](spanprobe/boundary.csv) | [실행](spanprobe/run.json) |
| spanhide | 가림 60건 × 3 | [승인 중단점](spanhide/boundary.csv) | [실행](spanhide/run.json) |
| spana | 기존 A 24건 | [작업](spana/trials.csv) · [관측](spana/sensing.csv) | [실행](spana/run.json) |
| spanb | 기존 B 24건 | [작업](spanb/trials.csv) · [관측](spanb/sensing.csv) | [실행](spanb/run.json) |
| spanc | 기존 C 24건 | [작업](spanc/trials.csv) · [관측](spanc/sensing.csv) | [실행](spanc/run.json) |
| spancover | 가림 선별 8건 | [작업](spancover/trials.csv) · [관측](spancover/sensing.csv) | [실행](spancover/run.json) |
| spanbase | 신규 기준선 24건 | [작업](spanbase/trials.csv) · [관측](spanbase/sensing.csv) | [실행](spanbase/run.json) |
| spannew | 신규 변경 후 24건 | [작업](spannew/trials.csv) · [관측](spannew/sensing.csv) | [실행](spannew/run.json) |

공통 입력과 의존 파일의 SHA-256은 [mounts.json](spana/mounts.json)에, 실행 환경과 소스 해시는 [setup.json](spana/setup.json)에 있다. proof.json과 offsets.csv는 기존 원본과 위치 검산이다. 작업 실행별 options.csv에 후보와 기각 사유, returns.csv에 복귀 경로, stages.csv에 상태 전이, receipts.csv에 적분 표본과 센서 대조 횟수를 보존했다. 원본 센서와 가중치는 비공개로 유지했다. 전체 작업의 블록은 각 실행의 `/kaggle/working/all-stock-normal/blocks/`에, 로컬 수치 파일은 `/workspace/SO-101-learning/results/phase10-span-v1/`에 있다.

## 재현과 검증

저장소 루트에서 기존 수치 원장으로 계산을 다시 할 수 있다. 오프라인 재집계에는 분류기가 필요하지 않다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_spanscore.py
python research/phase109_spanreject.py
python research/phase109_spanplot.py
python -m unittest discover -s tests -p 'test_phase109_span.py'
```

MuJoCo 3.3.7과 [검증된 자산](../phase09-scene-check-v1/scene_check.json)을 `.venv/so101-assets`에 준비한 환경에서만 정지 진단과 윤곽 그림을 다시 만든다. 아래 명령은 배정·가림 원장을 다시 쓴다.

```bash
for part in alloc blind reference example; do
    python "research/phase109_span${part}.py" "../scratch/span-${part}"
done
```

[생성기](../../research/phase109_book.py)에 위 표의 실행 이름을 전달한다. 예를 들어 `python research/phase109_book.py ../scratch/spanprobe spanprobe`는 비공개 CPU용 파일을 생성한다. 원본 분류기를 쓰는 실험은 고정 버전 입력을 읽기 전용으로 연결한 비공개 CPU에서 수행했다. 전송본은 실행 이름, 회수한 코드는 pull-실행이름, 수치 출력과 상태·파일 목록은 실행이름-v1에 둔다. [수집 코드](../../research/phase109_spanrecord.py)를 `python research/phase109_spanrecord.py ../scratch`로 실행하면 각 버전과 코드를 대조하고 수치 출력만 반영한다.
