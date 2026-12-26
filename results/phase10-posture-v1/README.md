# Phase 10.9 · 파지 축, 손가락 방향과 운반 자세

[보고서](../../reports/phase10_posture.md) · [고정 설계](protocol.json) · [점수](summary.json) · [환경 및 SHA-256](runs.json)

## 무엇을 한 번으로 세는가

한 행의 키는 `original`과 `mode`다. 같은 시드라도 모드가 다르면 초기 상태부터 새로 실행했다. 열의 `arm=both`와 `policy=both`는 모두 이전 회귀의 외곽·복귀 조합을 뜻한다. `mode`가 새 실험 조건이다. 수행 횟수와 고유 장면 수를 구분한다.

| 파일 | 범위 | 사용법 |
|---|---|---|
| [paired.csv](paired.csv) | 19장면 × 3조건 | 이전 7건과 새 진단 12건을 분리해 조건별 안착과 HOME 비교 |
| [factorial.csv](factorial.csv) | 거부 2건 × 12조건 | 축, 손가락, 운반 변경. paired에서 X·Y 상승 4회 재사용 |
| [controls.csv](controls.csv) | 복구 5건 × 6조건 | paired의 15회와 축 단독, 운반 단독 15회를 결합. 후속 원인 분석용 |
| [shoulder.csv](shoulder.csv) | 두 장면의 서로 다른 통 관측 | 위 12조건과 기존 방식의 모든 운반 예측을 관측별로 합산. 최초와 재관측 구별 |
| [preflight.csv](preflight.csv) | 기존 방식 19건의 첫 운반 예측 | HOME 허용 범위 검산을 사후 적용했다. unknown은 입력 부족, inconclusive는 이 상자로는 차단을 입증하지 못했다는 뜻이다. |
| [calibration.json](calibration.json) · [physical.csv](physical.csv) | 빈 로봇과 복제한 채점 상태 | 거리식 검산과 통 외벽 거리 하한. 동작 승인에 사용하지 않음 |
| [interrupted.csv](interrupted.csv) | 세 노트북의 v1 중단 전 출력 | 작업 로그에서 확인된 종료 상태만 남겼다. 합산·상한·판정에서 전부 제외 |

비교별 행은 서로 겹친다. 실제 집계한 독립 실행은 57 + 20 + 15 = 92회다. 신경망 훈련용 표본이 아니다. 신규 장면의 `posture_pilot`은 실험 집단 이름이며 9u 저장 분할은 `diagnostic`이다. `mode`는 파지 축 all/x/y, 손가락 stock/reverse, 높이와 피치 normal/raised/high 순서다. 기준선의 두 축은 원래 점수 순으로 경쟁한다.

- `T2`, `T4`는 운반과 복귀까지 기하 예측을 통과한 파지 후보 수다. `forecast`는 오프셋별 운반 계획 시도 수, `pan_pairs`는 양 끝의 자세가 계산된 수, `cross_zero`는 회전각 0을 지나는 수, `shoulder`는 어깨 상자에서 여유 부족을 확인한 수다. `live_B`는 실제 파지 후 B 계획 승인 수다.
- `issued`는 파지 상태에서 명령한 프레임 수다. `verified`는 제어기의 안착 확인, `seated60`과 `home15`는 마지막 물리 표본을 이용한 각 조건이다. 출발하지 않아도 HOME 위치일 수 있다. `recovered`만 종합 성공이다. `slack`은 복귀 시작 시 남은 30 Hz 프레임에서 실제로 계획한 복귀 길이를 뺀 값이다.
- [postbase](postbase/trials.csv), [postx](postx/trials.csv), [posty](posty/trials.csv), [posture](posture/trials.csv), [postcontrol](postcontrol/trials.csv) 각각의 `trials.csv`는 종료와 독립 채점, `options.csv`는 후보별 기각·선정, `stages.csv`는 상태 전이, `sensing.csv`는 제안·손목 해·예측·실제 계획·관측 검사다. `returns.csv`에는 복귀 계획만 포함돼 해당 단계에 도달하지 않은 posture는 비어 있다. `receipts.csv`는 명령·물리 기록과 영상 대조 영수증이다.
- 각 실행의 `proof.json`과 `offsets.csv`는 이전 7개 블록과 234건 기각의 대조본이다. `mounts.json`과 `setup.json`에는 입력 해시, 버전, 소스와 실행 목록이 있다. 비공개 출력의 수치 원장은 `/kaggle/working/`, 원본은 그 아래 `<mode>/blocks/`와 `<mode>/*.npz`에만 둔다. 블록의 내부 ID는 이전 실행기 이름을 재사용하므로 반드시 노트북 버전과 전체 경로를 포함해 식별한다.

## 재현

저장소 루트에서 기존 Python 연구 환경을 사용한다. 수치 재검산과 그래프에는 비공개 입력이 필요 없다.

```bash
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_postscore.py
python research/phase109_postplot.py
python -m unittest discover -s tests -p 'test_phase109*.py'
```

[할당](../../research/phase109_postalloc.py)은 5941000, 5942000, 5943000부터 짝수 시드를 증가시키며 원래 둥근 통 생성기로 각 4건을 만들었다. 가운데 군만 통 중심 (x, y)가 [198, 225] × [−87, −40] mm에 들어오는 첫 네 건을 사용한다. 실행 결과, 관측값, 역기구학으로 선별하지 않았다. [기하 검산](../../research/phase109_shoulder.py)은 MuJoCo 3.3.7과 기존 `.venv/so101-assets` 해시가 일치할 때만 실행한다.

```bash
python research/phase109_postalloc.py
python research/phase109_shoulder.py /workspace/scratch/empty-posture
for job in postbase postx posty posture postcontrol
do
    python research/phase109_book.py "/workspace/scratch/$job" "$job"
done
```

위 명령은 CPU 노트북 파일만 만든다. 재실행은 같은 입력 버전으로 비공개 CPU에서 수행한다. 기존 버전·데이터·평가군을 덮어쓰지 않는다. [검산기](../../research/phase109_postscore.py)에 별도 작업 루트를 넘기는 수집 모드는 제출본 JOB/, 서비스에서 확인한 pull-JOB/, JOB-vN/ 내 status·files 및 지표, 중단한 세 JOB의 JOB-v1/ 제출본과 JOB1-live.log를 확인한 다음 원장을 생성한다. 저장된 결과만 재검산할 때는 경로 인자를 생략한다.
