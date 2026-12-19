# 10l · 집게 정책과 운반 계획을 분리하는 대응 평가

2026-12-19 · [기준선](../results/phase10-hybrid-v1/baseline.json) · [평가 명세](../research/phase10_hybrid_protocol.py) · [통합 결과](phase10_hybrid.md) · [파일별 위치](phase10_hybrid_files.md)

## 질문과 비교 단위

파지할 때만 손가락 명령을 바꿔도 큐브의 상대 자세와 하강 검사 결과가 바뀔 수 있다. [3304003의 기록](../results/phase10-routes-v1/jaw_3304003.csv)은 이 가능성을 보여 준다. 같은 장면에서 접근 전부터 비교하되, 관측·계획을 바꾸는 실험과 폐쇄만 바꾸는 실험을 분리한다. 먼저 기존 기록을 대조했다.

- [9r-e의 8가지 제어기](../results/phase10-hybrid-v1/recheck_9r.csv)는 좁은 30개에서 총 240회다. 기준 고전 제어는 하강 예측을 적용한 **9q-g E**다. E 23회, 일반 Diffusion 14회, 실물 전이 Diffusion 20회, ACT 12회, 최고 BC 10회였다. 시연 17개와 시드 43에서 전이는 인양 유지 17→25회, 완료 14→20회, 추가 6회, 손실 0회였다. 한쪽 접촉 4회, 하강 간섭 예상 5회, 대상 확인 실패 1회는 전이 모델의 전체 실패 10회다. 후자 6회에는 팔을 조절할 권한이 없었다.
- [10h의 15가지 제어기](../results/phase10-hybrid-v1/unresolved75.csv)는 120개에서 총 1,800회다. 사후 성공 합집합은 45개다. 전부 실패한 75개에서 가장 멀리 간 상태를 하나씩 세면 OBSERVE 17, SELECT_TARGET 19, APPROACH 1, REOBSERVE 4, VERIFY_GRASP 1, PLAN_TRANSPORT 28, VERIFY_FREE_SPACE 5다. 같은 상태에서 서로 다른 이유가 나왔으면 모두 기록했다. 관측 불확실성과 실제 가림을 동일시하지 않는다. 시간·탐색 예산 소진도 물리적 도달 불가를 입증하지 않는다.
- 이전 기록은 원인 분석에만 사용했다. 새 분포에서 얻은 숫자를 과거의 45와 직접 빼면 배치 차이까지 포함한다. 보고하는 신규 성공은 모두 **같은 시드의 다른 정책**과 비교한다. 새 조합이 예전 75개를 복구했다고 해석하지 않는다.

## 인식부터 채점까지

여러 RGB-D 카메라에서 추정한 물체와 목적지, FK 관절 상태로 접근 후보를 계산한다. 고전 FSM이 인식, 재관측, 접근, 하강, 인양, 운반 계획, 지지 확인, 해제, 후퇴, 안착 확인과 HOME을 담당한다. 승인한 이동만 30 Hz 명령과 600 Hz 적분으로 실행한다. 모든 단계는 같은 물리 상태에서 이어진다. 안전 감독기는 관절·속도·접촉·장애물·경로 승인 조건을 독립적으로 적용한다. 모의 패드 힘과 통 하중, 다중 카메라는 기본 실기 사양으로 가정하지 않는다.

| 비교 | 교체하는 부분 | 고정하거나 보류하는 부분 |
|---|---|---|
| A → D | 기존 FSM에서 능동 관측과 카메라 역할 분리, 점군 필터링을 포함한 9q-g D로 변경 | 여러 변경의 묶음이다. 한 센서의 효과로 귀속하지 않는다. |
| D → E | 운반 전에 하강 간섭을 예측 | 파지까지의 관절 명령과 로봇 상태를 검사한다. |
| E → scratch / transfer | 17개 시연, 공통 학습 시드 43, DDIM 8회 추론, 집게 폐쇄 한 축 50개 명령 | 각 단계에 실제로 들어간 횟수를 분리한다. 팔 다섯 축과 나머지 작업은 E가 제어한다. |
| transfer → jaw_ppo / jaw_sac | [10i](phase10_jaw.md)에서 동결한 잔차, 폐쇄 중 18·34번째 인덱스에서 센서로 보정 | 43·47·53의 평균 출력을 사용한다. 별개의 평가 배치 세 쌍으로 계수하지 않는다. |
| E → select | [10j](phase10_choice.md)에서 고정한 시드 43의 Masked PPO가 고전·전이 Diffusion·BC 30 중 한 가지를 선택 | 폐쇄 전 한 번만 선택한다. 시간·유효성 검사로 후보를 제한한다. 도중 전환과 위험 시 대체 실행은 허용하지 않는다. |
| select → hybrid | 전이 Diffusion을 선택한 경우에만 10i PPO 보정 | 6개 개발 배치에서 실제 보정 결정, 완료, 무사고를 확인해야 한다. 해당 조합이 미사용이면 효과를 주장하지 않는다. |
| 10k 추가 경유점·안착 후보 | [사각 통 개발 비교](phase10_routes.md)에서 중단 8건의 추가 후보 160개 확인 | 새로 회복한 배치가 없어 10l의 실행 후보에서 제외했다. |
| 전이 50·100 / 확산 경로 생성 | [9r-f](phase09_extend_gpu.md)와 [10k D5](phase10_routes_diffusion.md)의 별도 비공개 GPU 실험 | 학습·체크포인트 대조와 개발 검증을 마친 후보만 허용한다. |

### 데이터 분리와 역할

위치 분포는 좁은 범위, 큐브만 무작위, 통만 무작위, 둘 다 무작위 순이다. 시드 3641000·3642000·3643000·3644000부터 각 30개, 원형·사각 통 15개씩이다. 9o의 배치 생성기를 고정했다. 기존 3101000~3101099는 제외했다. [기준선](../results/phase10-hybrid-v1/reference_freeze.json), [잔차](../results/phase10-hybrid-v1/residual_freeze.json), [조합 개발](../results/phase10-hybrid-v1/pilot_freeze.json)을 구분한다. 신규 전문가 시연 3600000~3600047과 10i·j 훈련 및 검증, 10k의 통 형상 회귀를 섞지 않았다. 기존 시드·장면·초기 상태를 담은 CSV 원장과 대조한다. 같은 형상으로 복원한 10k 회귀는 과거 원본과 물리 지문이 같아야 한다. 무작위 시드가 없거나 지문을 남기지 않은 더 오래된 실험은 이 검사 범위 밖이다.

기준선과 추가 정책은 다른 CPU 작업으로 분리했다. 제어 후보와 개발 통과 규칙은 해당 독립 시험 전에 정한다. 앞서 종료한 비교 결과로 보상이나 선택 규칙을 수정하지 않는다. 새로운 시드에서 대상 미선택과 출발 보류도 모두 센다. 물체의 정답 좌표와 ID, 실제 접촉 상대, 안착 정답은 장면 구성·채점에만 쓴다. 이동 중 장면 초기화, 부착, 기록 재합성은 수행하지 않는다.

[실행기](../research/phase10_hybrid_roll.py)는 집게에 제어권을 넘기기 전에 기존 시각 관측 두 장과 8프레임의 관절 이력, 현재 관절 상태를 유지한다. 잔차는 13개 센서 특징, 선택기는 별도의 16개 특징을 사용한다. 시드, 카메라 정답 마스크와 사후 점수는 입력에서 제외한다. 폐쇄 직전 상태와 실제 명령 접두사 해시, 팔 다섯 축의 명령 및 그리퍼 최종 명령을 [저장본 검증기](../research/phase10_hybrid_archive.py)에서 대조한다. 저장한 30 Hz 재생본은 각 적분 묶음의 마지막 명령을 사용한다. 원본 600 Hz 명령은 Kaggle의 `full.zip`에 남는다.

### 안전, 보상과 집계

초기·종료 잠재값이 0이고 할인율이 1이면 인접 상태의 차분 $\Phi_{t+1}-\Phi_t$ 합이 0이다. 따라서 진행 보상을 반복해서 순이득을 얻을 수 없다. 기존 완료 +100, 엄격 완료 +5, 일반 미완료 −10, 실제 안전 위반 −100, 성공 시 시간·잔차 비용을 유지했다. 전체 보상은 종료 채점의 재구성이다. 훈련용 부분 보상은 전체 성공에 합산하지 않는다. 안전 중단을 실제 사고로 세지 않는다.

- 30초는 최대 18,000회의 물리 적분이다. 위치 선정, 양쪽 접촉, 안정 인양 유지, 안착, 센서 확인과 열린 그리퍼 후퇴, HOME을 통과해야 한다. 엄격 기준은 기존 선행 품질 검사까지 포함한다. `first`는 재시도 없이 완료, `complete`는 복구 포함 완료다. 복구 후에도 마지막 보류 사유가 남을 수 있어 성공 여부를 사유 문자열만으로 판단하지 않는다.
- `metrics.csv`는 전체 시도 기준이다. `conditional.csv`는 나열한 앞 단계가 모두 참인 사례만 다음 분모에 남기는 사후 분석이다. 관측 시점과 물리 판정 시점이 다를 수 있다. `work_j`는 관절 구동력과 각속도의 곱의 절댓값을 축별로 적분한 기계적 일의 추정치다. 전기 소비량은 알 수 없다. `mean_pad_n`은 30 Hz에서 두 힘 중 큰 쪽의 시간평균을 시도별로 집계한다. 관측하지 않은 값은 결측으로 두고 수를 함께 기록한다. 추론 시간은 호출당 CPU 경과 시간, 운반 계획 시간은 시도별 계획 후보별 기록 시간의 합이다. 하드웨어와 경합에 따라 벽시계 시간은 달라진다.
- 성공 비율은 Wilson 95% 구간을 쓴다. 같은 배치에서 추가 성공 $b$, 기존 성공 손실 $c$이면 귀무가설에서 불일치의 방향은 확률 0.5다. 양측 exact McNemar p값은 $2\Pr[X\le\min(b,c)]$를 1로 제한한다. $X\sim\mathrm{Binomial}(b+c,0.5)$다. 여러 비교에 대한 보정 전 탐색값이다. 배치 간 변동을 반영하며 학습 초기화의 분산과 구별한다.

## 재현과 데이터 접근

비공개 Kaggle에 로그인한 소유자가 실행한다. GPU 작업은 [학습 노트북](https://www.kaggle.com/code/geekdele/so101-phase09-extend-ddpm/edit)과 [경로 노트북](https://www.kaggle.com/code/geekdele/so101-phase10-route-ddim/edit)이다. 브라우저에서 404가 보이면 소유 계정 `geekdele`의 로그인과 Code의 내 작업 목록을 먼저 확인한다. 로컬 CLI 인증이 브라우저 로그인을 대신하지 않는다. 두 노트북은 목차의 **학습 진행률**에서 tqdm을 표시한다. 한 번에 한 노트북만 Run All로 실행하고, 마지막 재로딩 검증까지 확인한 뒤 Save Version의 Quick Save에서 Save Output을 선택한다.

CPU 시험은 비공개 `geekdele/so101-phase09-goal-viewer/1`을 템플릿으로 사용한다. 과거 실행은 아래 명령으로 복원할 수 있다. 이미 완료한 커널을 자동으로 다시 제출하지 않는다. `BASE`는 템플릿 위치, `RUN`은 소스·평가 지표 작업 폴더다.

```bash
export BASE=/tmp/so9qg/base RUN=/tmp/sohybrid
kaggle kernels pull geekdele/so101-phase09-goal-viewer/1 -m -p "$BASE"
.venv/bin/python research/phase10_hybrid_baseline.py
.venv/bin/python research/phase10_hybrid_notebook.py "$BASE" "$RUN" reference
for part in pilot residual
do
  .venv/bin/python research/phase10_hybrid_freeze.py "$part"
  .venv/bin/python research/phase10_hybrid_notebook.py "$BASE" "$RUN" "$part"
done
```

`control`과 `diffusion`은 v1에 들어 있었던 미사용 조합 클래스의 원래 선언까지 복원한다. 조합 개발에는 기각한 경로 후보를 넣지 않는다. `pilot`은 6개 개발 배치가 끝나면 해시와 [승인 규칙](../research/phase10_hybrid_gate.py)을 확인한다. 선택기의 평가를 승인하면 개발 결과에 `pilot_` 접두사를 붙이고 `promotion.json`을 저장한 뒤 독립 시험을 시작한다. `residual`은 [10i의 원본](phase10_jaw_files.md)과 일치하는 가중치만 읽는다. 시간 제한과 사고·성공 판정은 공유한다.

각 보존 버전은 `kaggle kernels files`로 파일 목록, `pull -m`으로 원격 코드를 확인한다. 원격 코드를 `$RUN/<tag>src`에 두고 목록을 `$RUN/<tag>out/files.txt`에 둔다. `output`에서는 `trials.csv`, `events.csv`, `steps.csv`, `plans.csv`, `runtime.json`, `dose_input.json`, `replay.zip`과 `pilot`의 결정 및 개발용 동명 파일만 받는다. 로컬 재검증은 `.venv/bin/python research/phase10_hybrid_archive.py "$RUN" control diffusion`으로 시작한다. 새 결과가 있는 태그만 추가하며, 개발과 독립이 함께 저장된 경우 `pilot selector`를 함께 준다. 전체 기록과 각 태그의 보존 버전은 [색인](phase10_hybrid_files.md)을 참고한다.

```bash
.venv/bin/python research/phase10_hybrid_report.py
.venv/bin/python -m unittest discover -s tests -p 'test_phase10_hybrid.py'
.venv/bin/python research/phase10_hybrid_viewer.py --check
.venv/bin/python research/phase10_hybrid_viewer.py --group 10l_narrow --seed 3641000 --policy transfer
```

재생에는 기존 [Ubuntu MuJoCo 자산](phase10_viewer.md)이 필요하다. `Space` 재생·정지, `/` 첫 프레임 정지, `R` 재시작, `[`와 `]` 속도, `Z` 같은 배치의 다음 제어기, `A/S` 앞뒤 시드, `Y/N` 성공·실패, `B` 실험군, `O` 개선 기록, `Q` 음성 대조, `K` 명령·실제 TCP 궤적, `G/L/V/P/J/H` 파지·인양·운반·하강·안착·복귀, `T/W/I/F` 상단·손목·정면·자유 시점이다. `M`은 9o의 별도 물체 시험 뷰어를 연다. 검증된 복수 물체 연속 배치가 없어 그 장면은 제공하지 않는다. 화면의 보상은 채점 이력 재구성이다. 저장된 물리 궤적을 재생하며 카메라로 새 추론을 하지 않는다.

신규 10l의 그림과 접촉 비교는 `.venv/bin/python research/phase10_hybrid_effects.py`로 추가 생성한다. `pilot`과 `selector`의 최초 수집에는 비공개 10j v1의 `choice_gate.json`이 `$RUN/choiceout`에 있어야 한다. 전체 모델 파라미터는 공개하지 않는다. 기록에 남은 선택과 확률을 재계산하고 체크포인트 해시와 지표만 공개한다. 선택기가 고전 제어만 사용해 학습 명령이 하나도 없는 개발 묶음에는 `steps.csv`가 없다. 승인 여부 재검증에는 `.venv/bin/python research/phase10_hybrid_freeze.py selector`를 사용한다.
