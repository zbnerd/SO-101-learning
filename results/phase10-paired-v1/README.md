# phase10-paired-v1 · 블록과 통을 모두 무작위로 놓은 개발 60장면

[보고서](../../reports/phase10_paired.md) · [판단 근거](../../DECISIONS.md) · [가림판 없는 대조군 출처](../phase10-cross-v1/paired.csv)

가림판 없이 원형 통과 큐브를 놓은 동일한 60장면을 비교했다. 세 방식 모두 시드별 1행을 남겼다. 목표는 현재 방식의 개선 폭과 관측 정보의 영향을 분리하는 것이다. 기존 독립 평가나 최종 신규 시드로 해석하지 않는다.

| 파일 | 내용 |
|---|---|
| [paired.csv](paired.csv) | 장면 지문, 최초 상태 해시, 좌표(mm), 방식별 최초 종료 원인과 실제 도달 단계, 시간·힘 |
| [totals.csv](totals.csv) · [그림](stages.png) | 60건 분모에서 방식별 단계 도달, 안전 사건, 누적 실행 시간, 최대 힘 |
| [changes.csv](changes.csv) · [그림](changes.png) | 현재 종료 사유로 고정한 집단에서 정답 인식 뒤 결과 |
| [contrasts.csv](contrasts.csv) | 같은 장면에서 유지·획득·상실·공통 실패, 차이(%p)와 양측 정확 검정 |
| [floors.csv](floors.csv) | 현재 방식과 정답 인식의 안착 직전 8방향 검사와 고해상도 검사 거리(mm) |
| [information.csv](information.csv) | 정답 통 중심의 HOME 여유 상한, 거부 후보 검산, 정답 대체 직전 전면 카메라 응답. with_native_refresh는 기존 전면 재관측까지 통과한 성공만 사후 집계한 값이다 |
| [certificates.csv](certificates.csv) | 현재 HOME 거부와 접근 거부의 기하 근거. 여유는 mm, 관절각은 rad |
| [denominators.csv](denominators.csv) | 가림판이 있는 과거 장면의 출처별 분모 점검. included는 이번과 같은 배치 시드임을 나타낸다 |
| [fsmorigin.json](fsmorigin.json) · [truthone.json](truthone.json) · [truthtwo.json](truthtwo.json) | 최초 상태와 장면 지문만 포함한 배정. 60건 전체와 그 목록의 홀수·짝수 번째 각 30건 |
| [fsmorigin](fsmorigin/trials.csv) · [truthone](truthone/trials.csv) · [truthtwo](truthtwo/trials.csv) | 비공개 CPU에서 새로 실행한 10.2 A, 10.9 정답 인식 두 묶음의 수치 원본 |

각 실행 폴더에 소스·설정 `setup.json`, 입력 해시 `mounts.json`, 실행 ID와 수치 파일 SHA-256 `run.json`, 단계 이력 `stages.csv`, 센서·실행 블록 대조 `receipts.csv`가 있다. 정답 인식에는 관측과 검사 `sensing.csv`, 선택·거부 `options.csv`, 복귀 후보 `returns.csv`도 있다. 정답 제공 시점과 일반 인식의 응답은 `oracle_*` 행으로 구분한다. 원본 센서, 영상, 전체 물리 상태, 가중치는 제외했다.

`original`은 10.2 A, `current`는 기존 10.9 Span, `oracle`은 같은 Span에 정답을 제공한 진단이다. `arrival_home`은 파지 유지, 마지막 60프레임 안착, 마지막 15프레임 HOME과 복귀 판정을 요구한다. 주 지표 `recovered`는 여기에 확인과 기존 Strict 완료를 요구한다. `stop`은 엄격한 미완료도 구분한다. 0은 해당 단계의 달성 기록이 없다는 뜻이다. 미실행 동작의 물리적 성패는 알 수 없다. 원본에 없는 측정은 공란으로 두었다.

## 저장소에서 로컬 검산

저장소 루트의 프로젝트 환경과 기존 원장이 필요하다. 그림은 Noto Sans CJK KR을 쓴다. 아래 명령은 비공개 입력이나 새 물리 실행 없이 원장을 대조한다.

```bash
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD" MPLBACKEND=Agg
python research/phase109_pairset.py
python research/phase109_pairscore.py
python research/phase109_pairplot.py
python -m unittest discover -s tests -p 'test_phase109_pairscore.py'
```

[배정](../../research/phase109_pairset.py)은 원래 배치 생성기를 호출해 장면 지문을 검증한다. [검산기](../../research/phase109_pairscore.py)는 제출 코드 묶음과 원장 해시, 원본 FSM 동결본, 현재 방식과 공유한 소스, 초기 상태, 시간 순서, 검사와 결과를 확인한다. `python research/phase109_book.py /tmp/paired/fsmorigin fsmorigin`으로 실행 파일을 로컬에서만 재구성할 수 있다. 나머지 이름은 `truthone`, `truthtwo`다. 비공개 입력을 연결한 실제 실행과 구분한다. 기존 실행 원본을 재수집한 경우에만 `python research/phase109_pairscore.py <수집폴더>`로 제출본, 내려받은 코드와 v1 결과를 검증해 가져온다.
