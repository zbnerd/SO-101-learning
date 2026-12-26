# Phase 10.9 · 정면 깊이와 상단 재관측

[한국어 보고서](../../reports/phase10_glimpse.md) · [판정 기록](../../DECISIONS.md) · [직전 기준선](../phase10-roi-v1/README.md)

## 결과 찾기

| 파일 | 내용 |
|---|---|
| [diagnosis.csv](diagnosis.csv) · [audit.csv](audit.csv) | 원래 통 위에 도착하지 못한 14건의 실패 단계와 원인. exact_home_upper_mm은 통의 실제 중심으로 계산한 사후 진단이다. 제어 입력에서 배제했다. |
| [grid.csv](grid.csv) · [pan.csv](pan.csv) · [pairs.csv](pairs.csv) | HOME 9장면의 카메라 위치, 6장면의 회전 요청과 시야, 두 카메라 동시 확인 가능성. goal은 요청, pan은 실제 1번 관절이다. gate가 거부이면 카메라 결과는 공란이다. |
| [visibility.csv](visibility.csv) · [visibility.png](visibility.png) | 상단에서 완전히 안 보인 2건을 독립 복원한 뒤 가려진 비율을 채점했다. 그림은 가림을 드러내는 윤곽도다. |
| [median.csv](median.csv) · [controls.csv](controls.csv) | 정면에서 본 상면 픽셀의 중앙값과 범위 중점 대조. 6개 원장면과 음성 대조 30건의 정지 기하 검사다. |
| [fixtures.json](fixtures.json) · [screen.csv](screen.csv) | 일반 진단 12건과 초기 관측에서 통 중심 Y가 150 mm 이상이며 어깨 검사를 통과한 첫 12건. 선별 68건 중 56건은 작업 미실행이다. |
| [review.json](review.json) · [boundary.csv](glimpsefix/boundary.csv) | 기준선 초기 프레임에서 분류가 불확실했던 9건의 재실행 목록과 6개 대조 원장면. 정지 대조에서 계획 및 명령 전송 경계에 도달하면 멈췄다. |
| [challenge.json](challenge.json) · [challenge.csv](challenge.csv) | 추가 가림군 8건과 선별 71건 전수. 분류와 작업 결과를 보기 전에 정한 센서 조건으로 채웠다. 비선정 63건은 작업 미실행이다. |
| [paired.csv](paired.csv) · [tasks.csv](tasks.csv) · [stops.json](stops.json) | 56쌍의 단계별 결과, 집단별 비교와 정지 사유. old, new, challenge의 분모를 분리했다. |
| [angles.png](angles.png) · [shoulder.png](shoulder.png) · [results.png](results.png) | 카메라 위치 쌍, 운반 시 공통 어깨 각도, 작업 진행 단계 비교. |

[시점 쌍 원장](candidates.csv)은 확인 성공, 거부, 중도 정지와 미실행을 구분한다. [수치 요약](summary.json)은 재실행을 포함한 실행량과 같은 장면의 성공 증감을 담는다. [위치 대조](identity.csv)는 6073080의 거부 원인을 사후 재현한 결과다.

## 원장 해석

- 원래 24건의 기준선은 [roinew v1](../phase10-roi-v1/roinew/run.json)에서 재사용했다. 나머지 조건은 새로 실행했다. 행은 같은 시드, 장면 지문과 초기 상태를 대응시켰다. 기존 24건은 개발 중 분석한 사례다. 추가 가림군은 일반 모집단과 분리한 조건부 시험이다.
- base_는 기준선이다. first_stop과 first_strict는 각 집단의 첫 비교 실행이다. source는 최종 평가에 사용한 원장이다. 원래 집단과 신규 집단은 기준선의 OBSERVE 시각 0, 프레임 2에 불확실한 블록 판정이 한 번이라도 있으면 모두 glimpsefix로 다시 실행했다. 그 외에는 14 mm 재확인 분기가 바뀌지 않는다. 추가 가림군에서는 처음부터 수정한 제어기를 실행했다. 첫 실행 및 재실행을 성공 여부에 따라 선택하지 않는다.
- same은 제어·상태 궤적 해시의 일치다. frames는 카메라 대조 건수, steps는 600 Hz 적분 횟수다. selected는 대상 중심 오차 10 mm 이내, plan은 접근 계획, hold는 인양 유지다. arrival_home은 인양 유지, 마지막 60프레임 안정 안착, 15프레임 HOME과 복귀를 요구한다. recovered는 기존 Strict와 안착·복귀 확인을 모두 통과한 경우다. 실패한 선행 단계도 분모에 포함한다.
- request는 정면 점군 확인 분기 진입, turn은 관측 회전 요청, arrived는 그 회전의 완료다. pair_ok는 두 시점 각각 5프레임과 마지막 통 확인까지 통과한 결과다. y1_mm과 y2_mm은 두 카메라의 베이스 좌표계 Y 위치다. 시간 단위는 필드에 따라 ms 또는 s이며 각도는 rad다.

## 비공개 CPU 실행과 파일 검증

공통 원본은 [입력 목록](glimpsebase/mounts.json)에 기록했다. 비공개 Notebook 원본의 출력 경로는 `/kaggle/working/`, 원시 센서·블록은 `/kaggle/working/all-stock-normal/blocks/`다. Git에는 수치 원장과 분석 결과만 남긴다. 로컬 결과 디렉터리는 `/workspace/SO-101-learning/results/phase10-glimpse-v1/`이다.

| 실행 | 조건 | 결과 | 해시와 버전 |
|---|---|---|---|
| [glimpsebase v1](https://www.kaggle.com/code/geekdele/so101-phase109-glimpsebase?version=1) | 신규 24건 기준선 | [작업](glimpsebase/trials.csv) | [기록](glimpsebase/run.json) |
| [glimpseold v1](https://www.kaggle.com/code/geekdele/so101-phase109-glimpseold?version=1) | 기존 24건 첫 비교 | [작업](glimpseold/trials.csv) | [기록](glimpseold/run.json) |
| [glimpsenew v1](https://www.kaggle.com/code/geekdele/so101-phase109-glimpsenew?version=1) | 신규 24건 첫 비교 | [작업](glimpsenew/trials.csv) | [기록](glimpsenew/run.json) |
| [glimpsefix v1](https://www.kaggle.com/code/geekdele/so101-phase109-glimpsefix?version=1) | 재확인 분기·정지 대조 | [작업](glimpsefix/trials.csv) | [기록](glimpsefix/run.json) |
| [glimpseplain v1](https://www.kaggle.com/code/geekdele/so101-phase109-glimpseplain?version=1) | 가림 8건 기준선 | [작업](glimpseplain/trials.csv) | [기록](glimpseplain/run.json) |
| [glimpsecover v1](https://www.kaggle.com/code/geekdele/so101-phase109-glimpsecover?version=1) | 가림 8건 관측 보완 | [작업](glimpsecover/trials.csv) | [기록](glimpsecover/run.json) |
| [glimpseshield v1](https://www.kaggle.com/code/geekdele/so101-phase109-glimpseshield?version=1) | 별도 정지 대조 86쌍 | [계획 경계](glimpseshield/boundary.csv) | [기록](glimpseshield/run.json) |

[추가 검사](../../research/phase109_glimpseshield.py)는 기존 센서로 이미 블록을 확인한 경우에도 정면·상단 전경이 한 블록에 대응하는지 본다. 부재·복수·미지·장애물·점유 30건은 직전 ROI 기준선과 추가 검사를 대조했고, 블록 한 개가 있는 56건은 관측 보완과 추가 검사를 대조했다. target은 목표 선택 뒤 ESTIMATE_POSE에 들어갔다는 의미다. planning_boundary는 접근 계획 시작 전, dispatch_boundary는 명령 전송 전에 중단한 경우다. 실제 팔 동작은 없다. [정지 대조 검산기](../../research/phase109_glimpseguardscore.py)에 상위 디렉터리를 전달하면 전송 코드와 회수한 원장을 확인한다.

각 폴더에서 setup.json은 실행 소스와 환경, receipts.csv는 센서 대조와 블록 해시, stages.csv는 상태 전이, sensing.csv는 관측·후보·거부 사유, options.csv는 작업 계획, returns.csv는 복귀 후보를 기록한다. proof.json과 offsets.csv는 과거 운반 거부 원본의 무결성 확인 자료다.

## 재현

저장소 루트에서 가상환경을 활성화한 후 보존한 수치 원장만으로 검산한다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_glimpsediag.py
python research/phase109_glimpsescore.py
python research/phase109_glimpseledger.py
python research/phase109_glimpseguardscore.py
python research/phase109_glimpseplot.py
python -m unittest discover -s tests -p 'test_phase109_glimpse.py'
```

MuJoCo 3.3.7과 `.venv/so101-assets`의 [고정 자산](../phase09-scene-check-v1/scene_check.json)이 있으면 분류기 없이 기하 진단을 재현할 수 있다. 아래 명령은 분석 원장을 다시 쓴다.

```bash
for name in alloc grid audit controls pan extra link; do
    python "research/phase109_glimpse${name}.py" "/tmp/glimpse-${name}"
done
python research/phase109_glimpsepan.py /tmp/glimpse-pairs --pairs
python research/phase109_glimpsevisible.py /tmp/glimpse-visible
```

새 비공개 실행의 코드는 `python research/phase109_book.py /tmp/glimpsebase glimpsebase`로 조립한다. 위 표의 실행 이름을 같은 방식으로 사용한다. [원장 검증기](../../research/phase109_glimpserecord.py)는 인수로 상위 디렉터리와 실행 이름을 받는다. 상위 디렉터리 안에 전송본은 실행 이름, 회수한 코드와 메타데이터는 pull-실행이름, 상태와 파일 목록 및 수치 출력은 실행이름-v1에 둔다. 코드·버전·비공개 CPU 설정·SHA-256을 검증한 뒤 수치 파일만 반영한다.
