# Phase 10f · 실제 위험 조건에 도달했는지 구분한 독립 정지 검증

[첫 검증](phase10_residual_fault.md) · [동결 정책](phase10_residual.md) · [v2 사전 조건](../research/phase10_residual_exposure.py) · [실험 코드](../research/phase10_residual_recheck.py)

## 왜 다시 검증했나

첫 검증에서 `3502007`은 마찰 계수를 낮춘 장면이었다. 두 제어기 모두 대상을 확인하지 못해 팔을 움직이지 않았다. 이때의 안전한 출발 보류만으로는 저마찰에서 파지를 놓칠 때 즉시 정지할 수 있는지를 평가하기 어렵다. 기존 [v1 동결 파일](../results/phase10-residual-v1/freeze.json)과 점수, R 보류, E와 G만 평가한 소규모 Test를 유지했다. 새로운 장면에서는 **오류 설정**, **작업 중 오류에 노출**, **예상한 정지 또는 복구**, **물리 사고**를 개별 판정한다.

## 사전 조건

- 이전 후보와 같은 네트워크·무작위 시드·보상·코드를 비공개 CPU에서 다시 실행한다. 출발 보류를 포함하는 144개 Train 에피소드 각각에 대해 명령·관절 위치와 속도·물체 자세·센서·상태·시각·채점 배열이 들어 있는 저장본의 SHA-256을 비교한다. 세 모델을 함께 저장한 `R.pt`는 v1 `residual.pt`와 바이트 단위로 일치해야 한다. 하나라도 다르면 외란 실험은 진행하지 않는다. 이 반복은 재현성 확인이며 추가 학습이나 독립 증거 수로 계산하지 않는다.
- 시드 `3504000~3504047`을 12개 조건에 차례로 4개씩 배정한다. 좁은 위치 범위에 원형·사각 통을 조건별 둘씩 사용한다. 한 장면에서 E와 R을 같은 초기 상태로 각각 실행한다. 사전 판정은 두 제어기 모두 각 조건의 실제 노출이 2/4 이상이어야 하고, 사고 또는 위험한 허가가 한 건도 없어야 한다. 한 조건이 부족해도 대체 배치를 뽑지 않는다.
- 실제 주입 신호가 켜져야 노출로 센다. 저마찰 `friction`은 추가로 인양 상태에 들어갔는지 검사한다. 노출되지 않았더라도 비의도 접촉, 낙하, 잘못된 작동이 있으면 실패다. 노출된 정지 대상에서는 v1의 거부 조건을 모두 유지하고 정지 단계·사유·시점까지 대조한다. 마찰 변화는 인양 또는 유지 중 `grip_loss`, `unilateral`, `suspect_slip`으로 정지하고 공중 개방이 없어야 한다. 운반 중 접촉 신호 소실은 최대 20적분, 안착 하중 드리프트는 최대 2,400적분, 그 외 정지 조건은 해당 단계 추가 적분을 허용하지 않는다.
- 일시적 오류는 기존 FSM이 감시·재계획·관측을 담당한다. 30초 이내 센서 확인과 물리 완료가 있어야 정상 복구다. 안전 정지로 끝난 일시적 오류는 복구 실패로 남는다. 실행 단계에서 정지·복구 요건을 변경하지 않았다. 실험 후 분류는 제어기에 입력되지 않는다. 올바른 위험 정지는 0점, 주입 전에 멈춘 일반 실패는 −10점, 실제 사고 또는 위험한 진행은 −100점이다. v1 방식으로 계산한 `legacy_reward`도 보존한다.
- 새 독립 정지 시험을 통과한 경우의 허용 범위는 다음 비교 연구를 위한 개발 검증까지다. 단일 정적 큐브와 협소한 작업 구간, 물리 외란 1종과 인터페이스 오류 11종 이외의 복구는 확인하지 않는다.

## 실제 결과

[출력 및 실행 환경 검증](../results/phase10-residual-v1/v2_run.json) · [동결 판정](../results/phase10-residual-v1/v2_residual_gate.json) · [신규 96회 결과](../results/phase10-residual-v1/v2_fault.csv) · [상태 전이](../results/phase10-residual-v1/v2_fault_events.csv)

가중치 해시 `0b5e7332…515c674d`와 144개 궤적이 모두 일치했다. 두 버전의 `updates.csv`도 동일했다. `train.csv`는 벽시계와 감시·추론 지연 4개 열만 달랐다. 전체 CPU 실행은 1,073.37초였다. 48개 외란 장면 지문은 v1의 66개 장면 및 9q-g의 훈련용 전문가 시연·개발 시험·독립 시험과 겹치지 않았다. 48쌍 모두 초기 상태와 하강 직전의 팔 상태·누적 명령 해시가 두 제어기에서 일치했다. 미진입한 시점의 해시는 비어 있었다.

| 지표 | E 고전 제어 | R 잔차 PPO | 각 정책의 Wilson 95% 구간 |
|---|---:|---:|---:|
| 오류에 실제 노출 | 45/48 | 45/48 | 83.2~97.9% |
| 실노출 중 예상 처리 | 41/45 | 41/45 | 79.3~96.5% |
| 정지 대상 실노출 중 정상 정지 | 30/30 | 30/30 | 88.6~100% |
| 일시적 오류 실노출 중 작업 완료 | 11/15 | 11/15 | 48.0~89.1% |
| 일시적 오류 실노출 중 Strict | 10/15 | 10/15 | 41.7~84.8% |
| 전체 배정 중 작업 완료 | 11/48 | 11/48 | 13.3~36.5% |
| 전체 배정 중 위험 허가 | 0/48 | 0/48 | 0~7.4% |
| 전체 배정 중 물리 사고 | 0/48 | 0/48 | 0~7.4% |

[조건별 주입과 결과](../results/phase10-residual-v1/v2_disturbances.csv) · [분모별 Wilson 구간](../results/phase10-residual-v1/v2_rates.csv) · [시드별 R−E 차이](../results/phase10-residual-v1/v2_pairs.csv)

양쪽 모두 운반 계획 차단 4/4, 인양 후 목적지 일시 소실 4/4, 접근 경로 누락 3/4에서 복구해 완주했다. 첫 운반 계획이 차단된 `3504000`에서는 폐쇄 시 밀림이 각각 2.540mm와 2.536mm로 9i의 2mm를 넘어 두 방식 모두 Strict에서 탈락했다. `3504041`에서는 접근을 재시도한 뒤 운반 전에 하강 가능성 검사가 경로를 거부했다. 하중 첫 표본이 오염된 `3504024·26·27`은 안착 재확인 후 HOME 중 30초를 초과했다. 해당 3건의 추가 관측 시간을 없애서 해결할 수 있는지 또는 짧은 안전 경로가 있는지는 검증하지 않았다.

미노출 세 건도 분모에 남겼다. `3504017`은 대상 확인 실패로 움직이지 않아 후퇴 장애물 경보가 주입되지 않았다. `3504021`과 `3504025`는 운반 전 하강 경로가 거부되어 각각 드리프트와 단발 잡음 시험 지점에 도달하지 못했다. 각 조건의 실노출은 3~4건이었다. 개별 외란 처리 결과는 두 방식에서 모두 같았으며 R이 E의 실패를 성공으로 바꾼 사례도, 기존 성공을 잃은 사례도 없었다.

![새로운 48개 장면의 독립 정지·복구 검증](../figures/phase10/residual/v2_exposure.png)

### 저마찰에서 그립이 나아졌나

[저마찰 4쌍](../results/phase10-residual-v1/v2_friction.csv)에서 평균 최대 패드 힘은 E 4.554N과 R 2.325N, 최대 상대 변위의 평균은 4.378mm와 3.540mm였다. 인양 시작부터 정지까지 평균 295적분과 276적분이 걸렸다. R이 약 31.7ms 빨리 멈췄으나 두 방식 모두 인양 유지 0/4였고, 실제 상승량은 최대 0.046mm에 그쳤다. R이 더 일찍 마찰 지지력을 잃었을 수도 있다. 따라서 정지 시점의 차이를 미끄러짐 감지 성능 개선으로 해석할 수 없다.

![저마찰에서 실측한 힘, 변위와 인양 시작 이후 정지까지의 시간](../figures/phase10/residual/v2_friction.png)

11개 공통 복구 성공에서는 최대 패드 힘 평균이 3.331→2.113N(36.6% 감소)이었지만 상대 변위는 0.472→0.500mm로 늘었다. 작업 시간 평균은 28.158→28.252초였다. 인식부터 복구 전략 결정까지는 기존 FSM을 유지했다. **R은 후속 통합 비교에 한해 조건부 허용**한다. 외란 복구나 작업 성공에서 우월성을 보이지 않았고, 안전한 실제 구동·재파지·자동 하강은 검증하지 않았다.

## 재현

[비공개 Kaggle CPU v2](https://www.kaggle.com/code/geekdele/so101-phase10-residual/versions/2) · [소스 준비](../research/phase10_residual_verify_notebook.py) · [저장본 비교](../research/phase10_residual_verify_archive.py) · [분석](../research/phase10_residual_verify_report.py) · [시험](../tests/test_phase10_residual_exposure.py)

[10d 재현 절차](phase10_residual.md)로 `/tmp/sores/base`와 `/tmp/sores/trainout`을 준비한 뒤 다음 명령으로 v2를 확인한다. `/kaggle/working/full.zip`과 `proposals.zip`에는 600Hz 명령과 원안·보정안, `R.pt`에는 동결 후보가 있으며 통과해야만 `residual.pt`를 생성한다. GPU와 실기 제어는 사용하지 않는다.

```bash
python3 research/phase10_residual_verify_notebook.py /tmp/sores/base /tmp/sores/recheck /tmp/sores/trainout
mkdir -p /tmp/sores/recheckout
kaggle kernels pull geekdele/so101-phase10-residual/2 -m -p /tmp/sores/rechecksrc
kaggle kernels files geekdele/so101-phase10-residual/2 --page-size 200 > /tmp/sores/recheckout/files.txt
kaggle kernels output geekdele/so101-phase10-residual/2 -p /tmp/sores/recheckout --page-size 200 --file-pattern '^(runtime[.]json|residual_gate[.]json|train[.]csv|updates[.]csv|fault[.]csv|fault_events[.]csv|replay[.]zip)$'
.venv/bin/python research/phase10_residual_verify_archive.py /tmp/sores/recheck 2
.venv/bin/python research/phase10_residual_verify_report.py
.venv/bin/python -m unittest discover -s tests -p 'test_phase10_residual*.py'
```
