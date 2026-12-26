# Phase 10.9 · 하강 승인 전 다중 시점 검사

[보고서](../../reports/phase10_precheck.md) · [이전 90° 비교](../phase10-solo-v1/README.md) · [판정](../../DECISIONS.md)

## 원장에서 확인하는 방법

- [작업 대응표](paired.csv)와 [단계별 집계](totals.csv)는 111장면에 두 가지 제어 방식을 적용한 결과다. 기존 87건의 기준선은 [floorold](../phase10-floor-v1/floorold/trials.csv) 19건, [floorpair](../phase10-floor-v1/floorpair/trials.csv) 20건, [floornew](../phase10-floor-v1/floornew/trials.csv) 24건과 [solobank](../phase10-solo-v1/solobank/trials.csv) 24건이다. 모두 기존 8방향 방식이다. 신규 24건은 두 방식을 새로 실행했다. 이번 폐루프 실행은 총 135회다.
- [신규 배치](fixtures.json) 중 random은 6011000부터 6011022까지 짝수 12개다. positive는 6013000부터 6013090까지 짝수 46개에서 첫 정지 관측으로 통 중심 Y가 150 mm 이상이고 어깨 검사를 통과한 첫 12개다. [선별 기록](screen.csv)에는 작업을 시도하지 않은 34개도 남겼다. 기존 집단은 recovered 11건, success 21건, stop 31건과 직전 신규군의 prev_recovery 6건, prev_success 2건, prev_stop 16건이다. prior·new·all은 각각 기존, 신규, 합계다.
- base_ 열은 기준선이다. branch의 none은 추가 관측 미호출, primary는 기본 승인 직전 검사, recovery는 두 번 모두 거리만 초과한 기존 8방향 복구다. views는 경사 촬영 수다. [시간표](timing.csv)의 wall_ms와 base_ms는 추가 렌더링과 검사에 사용된 CPU 경과 시간(ms)이다. 기준선이 추가 관측을 호출하지 않은 경우에는 그 부분만 0으로 센다. 기존 5시점과 전체 작업 시간은 제외한다.
- fresh는 바닥 승인, lower는 하강 단계 완료, opened는 해제, verified는 안착 확인, seated60·home15는 마지막 60·15프레임 판정이다. recovered 열은 전체 작업의 엄격한 성공 판정이다. [종료 사유](stops.json)에서 COMPLETE는 최종 성공만 나타낸다. 제어기의 종료 상태 end가 COMPLETE여도 독립 채점에 실패할 수 있다. reason에 중간 재시도 사유가 남을 수 있다. same은 저장 궤적 SHA-256 일치, false_stop은 빈 통 기준선의 승인을 새 검사가 거부한 경우다.
- [작업과 검사 비용](tasks.png) · [네 조건 비교](guards.png) · [장애물 크기별 결과](sizes.png)

## 바닥 검사 실험

각 실행 폴더의 probes.csv에 모든 판정을 기록했다. 하나의 복원 자세당 빈 통 1건, 기존 규격 83건, 별도 한계 시험 14건이다. [빈 통 대조](empty.csv), [장면별 표](by_scene.csv), [검사 집계](probe_totals.csv), [기준선 또는 새 검사에서 오승인한 모든 행](exceptions.csv)을 분리했다. 모든 행의 commands는 0이다. 별도 [HOME 정지 대조](controls.csv)는 57건이며 폐루프와 도착 자세 집계에 합산하지 않는다.

| 열 | 뜻 |
|---|---|
| baseline | 기존 5시점과 1회 재시도, 거리만 두 번 초과하면 8방향 검사 |
| memory | 기준선에서 최초 돌출점이 2개 이상이면 재시도 승인을 거부 |
| multiview | 기준선에서 기본 승인 직전 8방향 검사를 추가 |
| combined | 두 변경을 함께 적용한 방식. 폐루프에서 사용한 실험 조건 |
| first_raised, last_raised | 기본 5시점의 첫 검사와 마지막 검사 돌출점 수 |
| stage | first는 최초 승인, retry는 재시도의 기본 판정, extra는 거리 초과에 따른 기존 8방향 복구 |
| guard, peak, pooled | 추가 검사 판정, 방향별 및 전체 결합 검사에서 가장 많은 돌출점 수, 전체 결합의 돌출점 수 |
| prior_veto, locked_count | 첫 검사 돌출 증거 유지 여부(exceptions.csv에서는 first_raised로 계산, 폐루프에서는 sensing.csv에 기록), 재측정 전 격자 기준 전체 결합 돌출점 수 |
| visible, possible | 빈 통보다 0.05 mm 넘게 가까워진 픽셀 수와 상자 단독 렌더링의 픽셀 수를 시점 순서대로 표시 |
| base_px, base_possible, extra_px | 기본 5시점의 관측·가능 픽셀 합계와 추가 8방향 관측 픽셀 합계 |
| checked_images, z_error_m | 혼합 영상 수, 독립 깊이 합성과 대조한 픽셀별 최대 오차(m) |

검사 값 1은 승인이다. 장애물 배치에서는 오승인이 된다. 같은 행에서 두 효과를 비교하므로 제거된 건수를 중복 합산하지 않는다. hidden은 기본 5시점에 가능한 픽셀이 있으나 장면에서 깊이 변화가 0인 경우다. no_sample은 상자 단독 영상에서도 기본 표본이 없다. zero_visible은 실제 사용한 모든 시점에서 깊이 변화가 없었다는 뜻이다.

- main은 standard와 targeted를 합친 원래 규격이다. standard는 중앙, ±20·±40 mm의 네 모서리씩, (−30, −30) mm, 각 축의 ±72 mm에서 폭 28·12·6 mm 정육면체와 3×3×5 mm 상자를 쓴다. targeted는 빈 통에서 최근접 바닥 점이 가장 멀었던 나머지 격자 오프셋 9곳에 12·6·3 mm 상자를 둔다. 중심 오프셋은 베이스 축 기준이다.
- stress는 고정 14곳에 별도로 배치한 2×2×4 mm 상자다. 4.5 mm는 바닥 검사점과 가까운 깊이 점 사이의 수평 거리 제한이다. 물체 크기 기준으로 쓰지 않는다.
- 새로운 궤적에서 작업 종료 후 별도 프로세스로 도착 자세를 복원했다. 좌표와 시뮬레이터 정답은 이 사후 렌더링 및 독립 채점에 한정한다. 실물, 실시간 성능이나 실제 장애물에서의 충돌률을 추정하는 자료로 사용할 수 없다.

## 저장 및 검증

로컬 폴더는 `/workspace/SO-101-learning/results/phase10-precheck-v1/`이다. 비공개 Kaggle CPU Notebook의 버전별 출력은 `/kaggle/working/`, 원본 블록은 `/kaggle/working/all-stock-normal/blocks/`에 보존한다. 가속기와 인터넷을 껐다. 모델·원시 센서·영상은 Git에서 제외했다.

| 버전 | 대상 | 작업 원장 | 정지 검사 | 출처 |
|---|---|---|---|---|
| [prebase v1](https://www.kaggle.com/code/geekdele/so101-phase109-prebase?version=1) | 신규 24건 기존 방식 | [trials.csv](prebase/trials.csv) | 대응 자세 사용 | [해시](prebase/run.json) |
| [preold v1](https://www.kaggle.com/code/geekdele/so101-phase109-preold?version=1) | 첫 19건 | [trials.csv](preold/trials.csv) | [probes.csv](preold/probes.csv) | [해시](preold/run.json) |
| [prepair v1](https://www.kaggle.com/code/geekdele/so101-phase109-prepair?version=1) | 기존 20건 | [trials.csv](prepair/trials.csv) | [probes.csv](prepair/probes.csv) | [해시](prepair/run.json) |
| [preprev v1](https://www.kaggle.com/code/geekdele/so101-phase109-preprev?version=1) | 기존 24건 | [trials.csv](preprev/trials.csv) | [probes.csv](preprev/probes.csv) | [해시](preprev/run.json) |
| [presolo v1](https://www.kaggle.com/code/geekdele/so101-phase109-presolo?version=1) | 직전 24건 | [trials.csv](presolo/trials.csv) | [probes.csv](presolo/probes.csv) | [해시](presolo/run.json) |
| [prenew v1](https://www.kaggle.com/code/geekdele/so101-phase109-prenew?version=1) | 신규 24건 새 방식 | [trials.csv](prenew/trials.csv) | [probes.csv](prenew/probes.csv) | [해시](prenew/run.json) |

각 폴더의 run.json에 버전과 입력·코드·출력 해시를 보관한다. mounts.json은 비공개 입력 확인, proof.json·offsets.csv는 과거 운반 거부 대조, setup.json은 환경·소스와 장면 목록이다. sensing.csv는 관측 판정, options.csv와 returns.csv는 계획, stages.csv는 상태 전이, receipts.csv는 원본 검증이다. restored.csv는 사후 복원 시각과 오차다.

## 재현

저장소 루트에서 다음 명령으로 수치 결과와 그림을 다시 만든다. 검산에는 비공개 원본이나 인증이 필요 없다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python research/phase109_prescore.py
python research/phase109_preaudit.py
python research/phase109_preplot.py
python -m unittest discover -s tests -p 'test_phase109_precheck.py'
```

신규 선별과 정지 대조를 다시 쓰려면 MuJoCo 3.3.7, EGL과 동일 버전 .venv/so101-assets가 필요하다.

```bash
work=$(mktemp -d)
python research/phase109_prealloc.py "$work/alloc"
python research/phase109_precontrol.py "$work/control"
```

[노트북 생성기](../../research/phase109_book.py)는 위 여섯 실행 이름 각각에 대해 `python research/phase109_book.py "$work/$job" "$job"`으로 사용했다. region-test v1의 depth.joblib, locations.csv, regions.json과 zo-proof v1, zo-bank v1, scale-gpu v2, scene-check v1 출력을 읽기 전용으로 연결한다. 등록본, pull-실행명의 회수본, 실행명-v1의 status·files·수치 파일을 갖추면 `python research/phase109_prerecord.py "$work"`로 검증 후 수집한다.
