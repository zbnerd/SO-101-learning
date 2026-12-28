# Phase 10.9 · 팔에 가린 블록을 다시 보는 방법

[분석과 판정](../../reports/phase10_shade.md) · [23건별 원인과 결과](progression.csv) · [대응 비교](paired.csv) · [집단별 집계](summary.csv)

## 자료를 읽는 순서

- [mapping.json](mapping.json)의 MuJoCo 부품 번호와 원래 여섯 실행의 [해시](shadeprobe/inputs.json)를 확인한다. [pixels.csv](shadeprobe/pixels.csv)는 실제 관측 709회의 상단 카메라 시야다. `projected`는 블록만 있을 때 예상 면적, `seen`은 관측된 블록, `hidden`은 둘의 차이다. `depth_verified`는 해당 광선에서 2 mm 이상 가까운 물체가 확인된 수다. `high`는 실제로 검출한 블록 성분을 5×5로 확장한 주변에서 기준 깊이상 높이가 50 mm를 넘은 수다. 바깥 경계와 내부를 포함하므로 가림 면적에 더하지 않는다. 부품별 열의 빈칸은 해당 ID가 0픽셀인 경우다.
- [causes.csv](causes.csv)는 [직전 관측 거부표](../phase10-observation-audit-v1/failures.csv)에 가림 부품을 붙였다. [progression.csv](progression.csv)는 같은 순서로 수직 시점, 경사 추가, 이웃 시점의 새 확인 여부와 실제 중단 원인을 붙였다. `clear_views`는 상단 카메라 x/y 위치(m)다. `trial_done`과 `new_done`은 각각 경사 추가와 최종 후보의 엄격한 완료다.
- [groups.json](groups.json)은 재현 23건, 기존 성공 37건, 신규 30건을 서로 분리한다. [draws.csv](draws.csv)에 신규 장면에서 실행하지 않은 초기 접촉 배치도 남겼다. `shade*.json`은 작업별 투입 명세다. `part=6211`은 이미 진단에 쓴 옛 평가군이다.
- `shadeguard`, `shadewide`, `shadecheck`의 `boundary.csv`는 파지 계획에 들어가기 직전 멈춘 결과다. `calls.csv`는 추가 시점별 판정이다. `plan=1`은 이 세 폴더에서만 계획 단계 진입 가능성을 의미한다. 30개 음성 대조에서 LOOK 호출도 차단했으므로 `negative_boundary`는 시험 자체가 멈춘 경우다.
- `shadetrial`은 경사 포함 16시점 후보의 23건 실행이다. `shaderepair`, `shadekeepa/b/c`, `shadefresh`는 이웃 시점까지 허용한 후보의 재현, 유지, 신규 실행이다. `shadebase`는 같은 신규 장면의 122 mm 기본 정책이다. 이전 60건의 기준선은 [기존 원장](../phase10-clearance-v1/paired.csv)의 `candidate_source` 폴더를 읽는다.
- 물리 실행의 `trials`는 실제 결과, `stages`는 상태 이력, `sensing`은 관측, `options`는 경로 후보, `returns`는 복귀 검사, `audit`는 실제 접촉과 추종, `receipts`는 비공개 블록의 기록·재검증이다. `setup.json`, `mounts.json`, `run.json`은 각각 실행 소스, 읽기 전용 입력, 제출 버전과 수치 파일의 SHA-256을 담는다.
- [paired.csv](paired.csv)의 `base_`와 `new_`는 같은 초기 상태의 결과다. `selected`는 대상 선택, `plan`은 계획 성립, `arrival_home`은 파지 유지와 안착·귀환, `recovered`는 엄격한 완료다. `same_trajectory`는 양쪽 실행의 관절·명령·물체·힘·상태·평가 배열을 담은 NPZ의 SHA-256가 같은지 나타낸다. `proxy_122`는 방위각 기반 근사다. `scan_ms`는 마지막으로 기록한 추가 관측 시점의 누적 벽시계 시간이다. 중단 직전 일부 처리 시간은 제외된다. 미시도는 빈칸이다.

## 실행 이름과 복구

[카메라 교정](stations.csv)은 위치 80개에서 정상 교정, 3 mm 오류, 중단 복원을 확인한다. [HOME 가시성](home.csv)은 팔을 움직이기 전에 재확인된 4건만 다시 그린 결과다. `station=0`은 중앙, 1과 2는 실제 통과한 첫 번째와 두 번째 시점이다.

다섯 묶음은 관측 분기가 안착 확인 메서드를 가리는 오류로 중단됐다. [당시 코드](rejected/phase109_shade.py.txt)와 각 작업 폴더의 `attempt.json`을 보존했다. 원래 이름은 중단 당시 소스를 복원하기 위한 것이다. 다시 실행할 때는 아래 표의 오른쪽 이름을 쓴다. [해시 검사](../../research/phase109_shadeset.py)가 두 묶음을 열어 메서드 이름과 그 호출부 외의 차이를 거부한다. 중단한 실행에서 수치를 가져오지 않는다.

| 파일 폴더와 최초 작업 | 완료 작업 |
|---|---|
| shadetrial | shadefull |
| shaderepair | shadefix |
| shadekeepa | shadesafea |
| shadekeepb | shadesafeb |
| shadekeepc | shadesafec |

## 재현

저장소 루트와 프로젝트 가상환경에서 실행한다. 수치 재검산에는 비공개 카메라 배열이나 가중치가 필요 없다.

```bash
export PYTHONPATH=research:scripts:. MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
python research/phase109_shadeset.py
python research/phase109_shadescore.py
python -m unittest tests.test_phase109_shade
```

시뮬레이터 그림과 배치 재생성에는 기존 MuJoCo 3.3.7, EGL, `.venv/so101-assets`와 Noto Sans CJK 글꼴을 사용한다. 아래 명령은 배치 명세와 그림을 다시 쓴다.

```bash
python research/phase109_shadealloc.py /tmp/so101-shade
python research/phase109_shadesanity.py
python research/phase109_shadeplot.py
```

원본 재실행에는 소유자의 비공개 입력이 필요하다. [묶음 생성기](../../research/phase109_book.py)는 버전을 고정한 비공개 CPU 실행 파일을 준비한다. `python research/phase109_book.py DIR JOB`의 JOB에 위 폴더명을 지정한다. 과거 실행의 수치 자료를 다시 수집하는 경우 `python research/phase109_shadeset.py SCRATCH JOB`이 송신본과 회수본, 원본 입력 버전과 실행 상태를 대조한다. 원본 센서·가중치는 저장소에 포함하지 않는다.

새 진단 장면의 경우 `python research/phase109_book.py DIR simshade FIRST_SEED COUNT`가 추가 시점을 쓰는 실험용 묶음을 만든다. `sim`은 기존 122 mm 기준선이다. 두 모드 모두 최초 접촉을 재추첨하고 최종 평가용 6291000~6292999를 거부한다. 실물 제어는 지원하지 않는다.
