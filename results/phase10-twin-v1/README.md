# Phase 10.9 · 두 블록의 오선택과 단일 블록 완료율

[한국어 보고서](../../reports/phase10_twin.md) · [결정 기록](../../DECISIONS.md) · [직전 실험](../phase10-glimpse-v1/README.md)

## 결과를 읽는 순서

| 파일 | 용도 |
|---|---|
| [grid.csv](grid.csv) · [pairs.json](pairs.json) | 기준 배치 12개에서 만든 후보 192건과 물리적인 배치 조건을 만족한 154건. distance는 중심 간격, gap은 표면 간격이며 단위는 mm다. 좌표 x, y는 m다. excluded는 제외 사유다. |
| [visibility.csv](visibility.csv) · [example.png](example.png) | 중앙 상단에서 팔을 숨기기 전후의 픽셀 수로 가림 비율을 계산한 사후 진단과 윤곽 그림이다. |
| [oracle.csv](oracle.csv) · [geometry.csv](geometry.csv) · [geometry.png](geometry.png) | 통 확인 후 전경의 최대 점간 거리와 정답을 가정한 별도 검산. unconditional은 48 mm 초과, robust는 실제 두 중심 각각으로부터 가장 먼 점이 모두 34 mm를 초과하는 경우다. |
| [boundary.csv](twinprobe/boundary.csv) · [ambiguous.csv](ambiguous.csv) · [strata.csv](strata.csv) · [ambiguity.png](ambiguity.png) | 462개 판정 기록과 154개 배치별 비교, 간격과 가림에 따른 집계 및 그림이다. |
| [screen.csv](screen.csv) · [fixtures.json](fixtures.json) | 신규 진단군 선별 50건과 무선별 12건·선별 12건의 최종 배정이다. |
| [paired.csv](paired.csv) · [tasks.csv](tasks.csv) · [completion.png](completion.png) | 단일 블록 80쌍의 단계별 결과와 집단별 합계 및 그림이다. |
| [pairfail.csv](pairfail.csv) | 신규 세 장면의 시점 쌍 실패 15건. frame은 프레임 식별자, frames는 실제 검사한 프레임 수다. |
| [before.csv](before.csv) · [summary.json](summary.json) | 단일 블록의 첫 관측에서 통을 확인한 경우의 거리 계산과 통합 실행량, 정지 사유, 회전 절감 가능성이다. |

두 블록 원장에서 selected는 ESTIMATE_POSE까지 들어간 경우, plan은 PLAN_GRASP 직전 실험 중단점에 닿은 경우다. 세 정책 이름에 해당하는 열은 plan이다. pick은 이 경계까지 온 경우 실제 어느 중심과 10 mm 이내였는지 나타낸다. first와 second는 중앙 상단에서 각 블록의 가림 정도다. exposed_decoy는 원래 블록이 완전 가림이고 추가 블록이 가림 없음인 조건이다. steps에는 관측 회전만 들어 있다. 빈칸은 해당 검사 또는 계산이 없었던 경우다.

단일 블록 원장의 selected는 기존 채점기의 10 mm 이내 목표 확인, plan은 실제 접근 경로 생성, checked는 추가 최종 검사 진입이다. tick은 해당 시점의 600 Hz 스텝, wall_ms는 최종 전경 검사 시간이다. arrival_home은 인양 유지와 마지막 60프레임 안착 및 15프레임 HOME과 복귀다. recovered는 이 조건과 기존 엄격한 성공 기준을 모두 통과한 경우다. same은 제어·물리 궤적 해시가 같은 경우다. frames는 센서 재현 대조 횟수다. base_는 같은 배치의 기준선이다. 분류기 재확인 보정 이력을 포함해 [직전 56쌍의 source](../phase10-glimpse-v1/paired.csv)를 그대로 사용했다.

## 원장과 실행 조건

| 실행 | 조건 | 원장 | 환경과 검증 |
|---|---|---|---|
| twinprobe | 두 블록 154건 × 세 조건 | [계획 전 중단](twinprobe/boundary.csv) | [버전·해시](twinprobe/run.json) |
| twinold | 기존 A 24건 | [작업](twinold/trials.csv) · [관측](twinold/sensing.csv) | [버전·해시](twinold/run.json) |
| twinprev | 기존 B 24건 | [작업](twinprev/trials.csv) · [관측](twinprev/sensing.csv) | [버전·해시](twinprev/run.json) |
| twincover | 기존 가림 8건 | [작업](twincover/trials.csv) · [관측](twincover/sensing.csv) | [버전·해시](twincover/run.json) |
| twinbase | 신규 기준선 24건 | [작업](twinbase/trials.csv) · [관측](twinbase/sensing.csv) | [버전·해시](twinbase/run.json) |
| twinnew | 신규 최종 검사 24건 | [작업](twinnew/trials.csv) · [관측](twinnew/sensing.csv) | [버전·해시](twinnew/run.json) |

모두 비공개 CPU v1이다. [공통 입력](twinbase/mounts.json)과 [고정 설정](twinbase/setup.json)을 대조한다. 작업별 options.csv는 계획 후보와 거부, returns.csv는 복귀 계획, stages.csv는 상태 전이, receipts.csv는 회수한 센서 대조 건수와 비공개 블록 해시다. proof.json과 offsets.csv는 고정 선행 원본 검증용이다. 새 전체 작업의 원본 블록은 각 실행의 비공개 출력 `/kaggle/working/all-stock-normal/blocks/`에 보존한다. 로컬 수치 원장은 `/workspace/SO-101-learning/results/phase10-twin-v1/`에 있다.

## 실행과 검산

저장소 루트의 환경을 사용한다. 검산과 집계에는 비공개 분류기가 필요하지 않다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_twinscore.py
python research/phase109_twinplot.py
python -m unittest discover -s tests -p 'test_phase109_twin.py'
```

로컬 기하 진단은 MuJoCo 3.3.7과 [지문이 일치하는 자산](../phase09-scene-check-v1/scene_check.json)을 `.venv/so101-assets`에 둔다. 아래 명령은 배정과 기하 분석 원장 및 예시 그림을 다시 쓴다.

```bash
for part in alloc pairs oracle before example; do
    python "research/phase109_twin${part}.py" "../scratch/twin-${part}"
done
```

[CPU 코드 생성기](../../research/phase109_book.py)는 `python research/phase109_book.py ../scratch/twinprobe twinprobe`와 같은 방식으로 위 표의 실행 이름을 사용한다. 읽기 전용 입력의 버전이 고정된 비공개 CPU에서만 원본 분류기를 호출했다. 전송본은 실행 이름, 반환 코드는 pull-실행이름, 상태와 파일 목록 및 수치 결과는 실행이름-v1 아래에 둔다. `python research/phase109_twinrecord.py ../scratch`로 전송 코드, 해시와 버전을 대조한 뒤 수치 파일만 반영한다.
