# ICROS 2027 · 5×5 폐루프 실험 재현 절차

[산출물 색인](phase10_k5_index.md) · [기존 480회](phase10_loop_index.md)

## 개입점과 가설

[이전 실험](phase10_loop.md)의 A와 C를 비교했을 때 원본 깊이로 완료한 49건 중 14건을 잃었다. 동일 깊이의 [마스크 감사](../results/phase10-loop-v1/loop-audit/masks.csv)에서 테두리의 근거가 줄어든 사례가 나왔다. 작은 분할 경계 오차가 테두리 검사를 방해한다면, 허용할 영상의 폭을 한 픽셀씩 늘려 초기 거부와 인양 후 재인식 실패를 줄일 수 있다. 안정적인 경로가 없거나 큐브가 불확실할 때는 이 변경만으로 완료를 기대하기 어렵다. 기존 배치는 사후 분석에만 쓰고 신규 배치의 전체 완료율 차이를 주 평가 지표로 고정했다.

- 기준 커밋은 [901557a](https://github.com/zbnerd/SO-101-learning/commit/901557aac9373fff2aed27098e5a9e1117febf10)다. 전달 경로의 `SO101_K5.py`는 이 작업 환경에서 열 수 없었다. 기존 [센서](../research/phase10_loop_sensor.py)와 [실행기](../research/phase10_loop_roll.py)를 직접 재사용했다. 정지 상태 [visual.csv](../results/phase10-loop-v1/loop-visual/visual.csv)는 원래의 기본·시각 변화 및 통 유무 대조다. 의뢰자가 제시한 5×5 90/92와 7×7 92/92는 첫 관측 사후 참고치다. 7×7 폐루프는 수행 대상에서 제외했다.
- [고정 배정표](../results/phase10-k5-v1/manifest.json)의 SHA-256은 `f356f781709a340ba81df80ac2a1e327b4e0c2be9ad1399d607d770c803ee4e5`다. 실행할 때 파일을 다시 만들지 않는다. [빌더](../research/phase10_k5_cpu.py)의 freeze 명령은 1회용이며 기존 파일이 있으면 중단한다. 동결 당시 결과 디렉터리의 CSV·JSON·JSONL과 예약 배치, 이전 120개 지문을 비교했다. 표본 중복 판정은 시드 또는 통 종류와 두 물체의 평면 자세 6개 값으로 만든 SHA-256의 일치다. 아주 가까운 배치의 유사도나 외부 사전학습 자료와의 중복까지 검사한 것은 아니다.
- 신규 배치의 시드는 4711000, 4712000, 4713000, 4714000에서 각 30개다. [배치 생성기](../research/phase09_sight_protocol.py)의 기본 XY 중심은 큐브 (177, 150) mm, 통 (112, −229) mm다. 축별 변동 폭은 ±5, ±8 mm다. 랜덤화 때 반지름은 큐브 172~276 mm, 통 177~248 mm이며 방위각은 ±1.28 rad다. 통 yaw는 ±0.12 rad다. 기존 배치 유효성 조건을 유지하고 원형·사각 각 15개를 넣었다. 조건별 깊이 선행과 5×5 선행은 15회씩이다. 3개 블록마다 기존 40회와 신규 40쌍을 넣었다.
- [Whole-Resume v2](https://www.kaggle.com/code/geekdele/so101-rpl-whole-resume/versions/2)의 `rpl_whole_mix/final.pt` SHA-256은 `c3f10193154c96d10bf299b3a8608bf53437190fea557d28efec80402f6b6082`다. 로드 전에 파일 해시, 설정 해시, 1 Epoch·74,160 Step, 가중치 키를 검사한다. 추가 학습은 없다. 내부 코드는 이전 표기대로 A와 C를 쓴다. 논문에서 두 번째 제어기에 해당하는 C는 실행 시점에 따라 K3 또는 K5다. 9y G에는 새 커널을 연결하지 않았다.
- [실행기](../research/phase10_k5_roll.py)는 두 조건 모두 기본 FSM을 생성한다. 매 목적지 요청마다 그 시각의 상단 RGB를 128×96으로 축소하고, 정규화한 1×3×96×128 텐서를 384×512로 보간해 CPU에서 추론한다. 신뢰도 0.25 이상 단일 검출이 있어야 마스크를 쓴다. 96×128 마스크 M에 대해 반경 r 안의 최댓값으로 팽창한 후 최근접 확대하고 깊이 전경과 교집합을 구한다. 정사각 이웃의 r만 1에서 2로 바꿨다. 이는 물리 거리 1 mm에 해당하는 고정 여유가 아니다.
- [기하 검증](../research/phase09_carry_bin.py)은 관측된 테두리의 각도 32구간 중 31개 이상을 요구한다. 전체 전경, 가림, 내부 바닥·점유, 4 mm 중심 일치, 관절·충돌 검사와 기존 복구를 유지한다. 검출 실패 시 깊이 결과로 대체하지 않는다. `VERIFY_FREE_SPACE`의 국소 깊이 검사는 별도 YOLO 호출로 세지 않는다. 정답 분할은 실행 후 채점에만 쓴다. 제어 30 Hz, 적분 600 Hz, 모의 시간 30초다. 추론 동안 모의 시계는 정지하므로 온라인 재추론이 30 Hz 실시간 성능을 보장하지 않는다.

## 재실행과 무결성

로컬에서 저장된 통계를 검산할 때는 저장소 루트에서 다음을 실행한다. 앞 세 블록의 결과가 없으면 집계기가 중단된다.

```bash
.venv/bin/python research/phase10_k5_stats.py
.venv/bin/python research/phase10_k5_figures.py
.venv/bin/python -m unittest discover -s tests -p test_phase10_k5.py
```

실제 적분에는 비공개 Kaggle 입력 권한과 [기존 조립 환경](phase10_loop.md)이 필요하다. 당시 조립 입력은 `$HOME/.local/state/so101/av1-4367/pair/base`다. 원격 저장 버전에는 의존 소스와 설정이 들어 있다. 기존 버전을 덮어쓰지 않고 저장 코드와 입력 버전을 대조한다. 다음은 블록 a의 조립과 이미 완료된 v1의 회수 예다. b와 c에도 대응하는 블록명을 쓴다.

```bash
work=$(mktemp -d)
.venv/bin/python research/phase10_k5_cpu.py "$HOME/.local/state/so101/av1-4367/pair/base" "$work" k5-a
kaggle kernels status geekdele/so101-rpl-k5-a/1
~/.local/share/pipx/venvs/kaggle/bin/python research/phase10_loop_fetch.py "$work" k5-a 1
.venv/bin/python research/phase10_k5_collect.py "$work" k5-a
```

- 원격 결과의 파일명과 전체 경로 수를 비교하고, 노트북 셀 동일성과 비공개·오프라인 CPU 설정, 데이터 입력 목록을 확인한다. `verified/<track>.json`은 정상 실행 이후에만 원자적으로 게시한다. 작업 공간을 보존했으면 확인된 원장·재생·설정 해시가 일치하는 시드만 건너뛴다. 세션 자체가 사라진 경우 저장한 원장을 같은 경로에 복구해야 한다. 원격에 저장되지 않은 작업의 자동 복구는 보장하지 않는다.
- 현장에서는 각 추론의 RGB SHA를 실제 입력과 다시 대조하고 9u 원장 인덱스와 압축 파일 해시를 확인한다. 로컬에서는 [검증기](../research/phase10_k5_collect.py)로 실행 환경, 입력 SHA, 초기 상태, 시드별 순서, 캡처·추론·반영의 선후 관계, 물리 스텝과 재생 파일을 검증한다. 원본 영상과 모델은 비공개 저장본에 둔다.
- [집계기](../research/phase10_k5_stats.py)는 360개 신규 실행과 과거 A·C 240회의 원장만 비교한다. 종전 B·D 240회는 비교에서 제외한다. `trials.csv`와 `observations.csv`는 이번 실행만 포함한다. 블록과 track을 합친 trial_id로 조인한다. `complete`가 완료 여부다. 완료된 실행에도 중간 사유가 남을 수 있어 `terminal`과 원본 `reason`을 나눈다. `gate`는 파지 승인, `physical`은 실제 안착, `verified`는 센서 확인이다. 최초 호출 승인과 재시도 포함 승인은 각각 `initial_clear`, `first_bin`이다. 실행을 시작하지 못해도 분모에 남긴다.
- 개별 비율은 Wilson 95% 구간이다. 대응 차이는 후보 완료율에서 대조 완료율을 뺀 값이며, 방향별 전환 수를 b와 c라 할 때 (b−c)/n이다. [Newcombe 대응 점수 구간 계산](https://www.statisticalhelp.org/help/proportions/paired.htm)을 적용해 두 Wilson 구간의 거리와 보정된 상관을 결합했다. 두 거리 u, v의 합성 폭은 √(u²+v²−2ρuv)다. 분모가 0인 상관은 0으로 둔다. 양측 exact McNemar 검정은 b+c 시행의 이항분포에서 성공확률 0.5를 검정하며 불일치가 없으면 p=1이다. 신규 전체 완료 한 대조가 주 분석이다. 조건별·단계별 비교와 사후 재검증은 탐색적이며 유의성이나 동등성을 따로 주장하지 않는다.

중단 후 저장된 부분 출력이 있으면 그 버전을 읽기 전용 입력으로 연결한다. [복원 함수](../research/phase10_k5_restore.py)의 `restore(work/"allocation.json", job, source)`에 원격 출력 루트를 전달한다. 같은 실행 블록에 한해 승인된 마커와 일치하는 원장·프레임을 복사하고 마지막에 마커를 복원한다. 입력은 신뢰하는 프로젝트의 비공개 고정 버전만 쓴다. 기성 결과가 있는 폴더를 덮어쓰지 않는다. 실제 데이터가 유실된 시드와 아예 실행되지 않은 시드를 구분하고, 원래 저장본이 없는 시드의 복구를 주장하지 않는다.
