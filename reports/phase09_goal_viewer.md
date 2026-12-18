# Phase 9p · 하이브리드 제어 MuJoCo Viewer

[9p 연구](phase09_goal.md) · [폐쇄 직전 이력 대조](phase09_goal_contact.md) · [원기록 대조표](../results/phase09-goal-viewer-v1/view_check.csv) · [설치와 실행 코드](../research/phase09_goal_viewer.py)

## Ubuntu에서 보기

저장소 루트에서 기존 MuJoCo 3.3.7 환경과 로컬 SO-101 자산을 사용한다.

```bash
./.venv/bin/python research/phase09_goal_viewer.py
./.venv/bin/python research/phase09_goal_viewer.py --policy goal --seed 2964001 --speed 2
./.venv/bin/python research/phase09_goal_viewer.py --policy goal_history --seed 2964001
```

기본 선택은 **3번, 시드 2963000, FSM + ACT 100, 1배속**이다. 창 안에서 숫자를 누르면 처음부터 재생한다. 양쪽 방식 모두 현재 시드를 지원하면 같은 배치를 유지하고, 지원하지 않으면 아래 표의 첫 시드로 이동한다. 장면을 바꾸면 화면 상단의 시드가 바뀐다. `S`로 각 방식에 저장된 두 배치를 번갈아 본다. 명령행의 지원되지 않는 조합은 거부한다.

| 키 | `--policy` | 학습 모델에 넘긴 범위 | 기본 / 다른 시드 |
|---|---|---|---|
| 1 | `fsm` | 고전 FSM 기준선 | 2963000 / 2963001 |
| 2 | `bc` | BC 100, 폐쇄 중 집게 1축 | 2963000 / 2963001 |
| 3 | `act` | ACT 100, 폐쇄 중 집게 1축 | 2963000 / 2963001 |
| 4 | `diffusion` | Diffusion 100, 폐쇄 중 집게 1축, 소규모 진단 | 2951004 / 2951000 |
| 5 | `goal` | Goal BC, 정밀 하강과 폐쇄 6축 | 2964001 / 2964000 |
| 6 | `goal_history` | 5번에서 폐쇄 직전 관절 변위 48개를 Train 평균으로 고정 | 2964001 / 2964000 |
| 7 | `residual` | 고전 명목 폐쇄각에 보정량을 더한 집게 1축, 인양 전 종료 | 2962000 / 2962001 |

- `F` 자유 카메라, `T` 상단, `W` 손목을 선택한다. 자유 카메라에서는 마우스 왼쪽 드래그로 회전하고 오른쪽 드래그로 이동하며 휠로 확대한다.
- `[`와 `]`로 0.25·0.5·1·2·4배속을 바꾼다. 스페이스바는 일시정지와 재개, `R`은 처음부터 다시 재생한다. 끝에서 스페이스바를 누르면 처음부터 재생한다.
- `G`는 폐쇄 직전, `P`는 배치 직전, `X`는 마지막으로 이동한다. 도달하지 않은 단계로는 건너뛰지 않는다.
- **빠른 대조**는 5 → P → X와 6 → P → X 순서다. 2964001에서 바닥 하중, 집게 접촉과 종료 사유를 비교한다. 4번은 `S`로 접촉 실패를 확인한다.

화면의 `KAGGLE REPLAY / NO LIVE INFERENCE`는 Kaggle에서 물리 시뮬레이션을 실행한 뒤 저장한 궤적을 표시한다는 뜻이다. 로컬은 프레임을 읽고 `mj_forward`로 형상을 갱신한다. 센서와 결과는 원래 물리 실행에서 가져온다. 재생 속도와 카메라 조작은 기록된 결과를 바꾸지 않는다. 환경에 새 명령을 내리는 실시간 정책 추론은 지원하지 않는다.

기존 [9n 뷰어](../research/phase09_scale_viewer.py)는 원래대로 유지한다. 9n 단독 정책의 실패 경로와 9p의 제어 분담 결과를 다른 프로그램과 파일로 분리했다.

## 무엇을 재현했나

[비공개 Kaggle CPU v1](https://www.kaggle.com/code/geekdele/so101-phase09-goal-viewer/versions/1)에서 [기록 코드](../research/phase09_goal_replay.py)를 실행했다. 기존 궤적에서 정밀 하강·폐쇄의 담당자를 알 수 없었던 문제를 해결하기 위해, 정책별로 동일한 시드와 제어기를 다시 실행하고 원래 채점 결과와 명령을 대조했다. 각 시도는 초기 장면부터 해당 종료점까지 연속 실행했다. 정책을 재학습하거나 물체를 집게에 고정하지 않았다. 먼저 수행한 [위치 기록 점검](https://www.kaggle.com/code/geekdele/so101-phase09-goal-replay/versions/1)은 저장 형식과 Diffusion 결과를 확인한 예비 실행으로, 최종 뷰어는 속도·센서가 포함된 goal-viewer v1만 읽는다.

| 대조 | 확인 결과 | 원기록 |
|---|---|---|
| 2963000 FSM·BC·ACT | 세 방식 모두 840구간, 양쪽 접촉·인양·유지·안착·HOME 및 엄격 기준 통과. BC와 ACT는 각각 50개 구간에서 집게만 제어 | [jaw_test.csv](../results/phase09-goal-v1/jaw_test.csv) |
| 2963001 FSM·BC·ACT | 세 방식 모두 HOME 완료. 고전 FSM의 엄격 기준만 미통과 | [jaw_test.csv](../results/phase09-goal-v1/jaw_test.csv) |
| Diffusion 집게 | 2951004 완료, 2951000은 `no_contact` 정지. 기존 여섯 배치의 세 건 완료 중 한 예이며 12배치 독립 평가 범위 밖이다 | [jaw.csv](../results/phase09-act-probe-v1/jaw.csv) · [명령](../results/phase09-act-probe-v1/jaw_steps.csv) |
| 2964001 Goal BC | 하강·폐쇄 후 인양 및 운반에 성공하고 배치 하강에서 19.20초에 `no_support`. 마지막 네 하중 0N. 개방·복귀 없음 | [goal_test.csv](../results/phase09-goal-v1/goal_test.csv) |
| 2964001 평균 이력 | 같은 초기 상태에서 안착 및 28.83초에 HOME 완료. 마지막 하중 약 0.255N. 2964000은 두 정책 모두 완료 | [history_control.csv](../results/phase09-goal-contact-v1/history_control.csv) |
| Residual 두 배치 | `segment_end`에서 같은 큐브에 양쪽 패드가 접촉했다. 종료를 위해 기록한 FSM의 `SAFE_STOP`과 실험 목적에 따른 구간 통과를 함께 표시한다. 이후 인양과 전체 과업은 미검증 | [residual.csv](../results/phase09-goal-v1/residual.csv) |

영상에 나타나는 작은 차이를 구분하려면 `G`와 저속 재생을 사용한다. 2963000에서 2·3번은 1번과 폐쇄 직전 명령 지문이 같고, 폐쇄 50구간의 팔 5축 명령이 일치한다. 명령 차이는 집게 축에 있다. 전체 성공은 FSM이 접근부터 후퇴와 복귀까지 분담한 결과다. **이미 결과를 확인한 재생 예시 14개**이므로 새 독립 평가나 방식별 성공률에 합산하지 않는다.

## 기록 형식과 검증

- 각 `/kaggle/working/{policy}_{seed}.npz`에서 `q`와 `velocity`는 (N+1,6) 관절각(rad)과 각속도(rad/s), `cube`는 (N+1,7) 월드 XYZ(m)와 단위 쿼터니언 wxyz, `bin`은 목적지의 같은 형식 자세다. `time`은 물리 시각(s)이고 `state`는 해당 제어 구간 및 마지막 FSM 상태다. 각 `commands`는 (N,20,6)으로 30Hz 제어 구간마다 적분 20회에 실제 전달한 목표각을 보존했다.
- `sensor`는 (N,3)의 좌·우 패드 법선력과 바닥 하중(N), `audit`은 (N,4)의 양측 접촉·45mm 인양·안착 조건·HOME 조건이다. `complete`는 원래 전체 작업 점수다. 구간 i의 끝에서 얻은 센서 및 채점값은 상태 i+1과 함께 표시한다. 화면의 BOTH PADS는 양쪽 접촉, HELD는 양쪽 접촉과 인양 조건, Placement YES는 안착 조건 60연속 구간을 뜻한다. HOME YES는 최종 안착 및 마지막 15구간 복귀 조건까지 통과해야 한다. 별도 Strict는 선행 품질을 포함한 판정이다.
- [결과 대조 및 변환](../research/phase09_goal_archive.py)은 원본 파일 SHA-256과 기존 실험별로 보존된 인계 지문·종료 사유·단계별 결과를 검증한다. 기존 CSV에 있는 상승량·최소 거리는 절대 허용 오차 0.000001mm, 평균 이력 시험의 물체 밀림과 Residual의 최대 접촉력은 원기록과 수치 대조한다. 하중, 접촉 ID 등은 채점 및 표시용이다. 로컬용 압축 기록은 위치·속도·센서를 float32로 저장하고 각 구간의 마지막 명령만 남긴다. 원본 적분 명령은 비공개 실행본에 보존한다.
- [실행 정보](../results/phase09-goal-viewer-v1/run.json)와 [압축본 지문](../results/phase09-goal-viewer-v1/checksums.json)을 기록했다. Kaggle 준비 셀을 포함한 99개 셀과 마지막으로 쓴 모듈 92개를 대조했다. 실행본의 코드, 선행 입력과 출력 버전은 [파일 색인](phase09_goal_viewer_files.md)에 연결했다. 기존 9n의 저장 자세는 읽지 않는다.
- MuJoCo 3.3.7 로컬 Viewer에서 `./.venv/bin/python research/phase09_goal_viewer.py --check`로 시드·정책·시점·재생 조작과 14개 마지막 자세를 검사했다. [테스트](../tests/test_phase09_goal_viewer.py)는 동일 시작 명령, 다른 집게 명령, 지지 실패·완료, 인양 전 종료와 잘못된 데이터 거부를 확인한다. 전체 회귀 테스트는 206개 통과했다.
