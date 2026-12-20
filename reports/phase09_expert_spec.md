# 9u.1 · 전문가 데이터 명세 및 사전

## 원장과 접근 권한

비공개 출력의 expert/{episode}/manifest.json이 에피소드 원장이다. [20개 출처 요약](../results/phase09-gates-v1/dataset_manifest.json)에서 압축 전 해시와 원격 위치를 찾는다. 진단 계획 데이터는 각 별도 실행의 inventory.json을 사용한다. 실험 ID, episode ID, 장면 지문, 분할, 난수 시드, 기준 커밋과 소스 해시, 환경, 가중치 해시, 물리·프레임 수, 파일별 바이트와 SHA-256 및 저장 완료 여부를 보존한다. commit은 수집 규약을 만든 기준점이고 이후 변경은 run.json의 제출 소스 해시와 해당 버전 코드로 검증한다. 저장 완료와 작업 성공은 독립 필드다.

- [Episode](../research/phase09_expert.py)는 임시 디렉터리에서 각 기록을 한 번만 쓰고 파일 목록·크기·해시를 다시 읽은 뒤 디렉터리를 바꾼다. 잘린 .partial은 집계하지 않는다. 완료된 기존 경로는 덮어쓰지 않는다. [catalog](../research/phase09_expert_convert.py)는 이전 읽기 전용 블록의 모든 완료 ID를 검증한다. 남은 ID만 새 출력에 배정하고 중단된 에피소드는 처음부터 다시 실행한다. 임시 파일 자체가 Kaggle 세션 소멸을 견디지는 않는다.
- JSONL의 id는 에피소드/채널/행 번호다. parent는 선행 ID 또는 에피소드를 가리킨다. 물리 스텝과 제어 스텝의 키는 에피소드, 스트림, 행 번호다. 관측은 파일과 패킷 인덱스, 계획 노드는 부모와 상태·누적 비용으로 연결한다. IK 로그 중 일부는 에피소드 단위이고 시간·대상으로 대조한다. 과거 기록에 후보와의 직접 참조가 없으면 임의로 만들지 않는다.
- [분할 고정](../results/phase09-gates-v1/records.json)은 6/2/2이다. T5의 10건은 회귀용이다. 장면, 시드, 배치, 파생 계보와 제공된 궤적 지문이 분할을 넘지 않도록 검사한다. 예전 공식 시드 전체를 사용자가 자유롭게 넣을 수 있는 학습 목록으로 가져오지 않는다. 확장 시 과거 공식 목록을 blocked에 넘겨야 한다. 이번 공개 결과에 원본 영상·체크포인트는 없다.

## 필드와 단위

N은 600 Hz 물리 스텝 수, T는 ceil(N/20)이다. 무명령이면 T=0이며 관측과 정지 사유를 유지한다. 표의 자료형과 크기는 압축 파일 안의 배열 헤더가 원본이다.

|영역|배열 또는 이벤트|설명|
|---|---|---|
|sensor/control|q, v, fsm, tcp, rotation, margin, jacobian, sv|T+1 상태, 관절 6개 rad 및 rad/s, TCP 3개 m, 회전 9개, Jacobian 6×6, 팔 특이값 5개. FK·Jacobian은 계산값이다.|
|sensor/control|time, command|상태 시각 s와 T×6 승인 구간 마지막 적용 명령 rad. 구간 내부 선형 보간은 physics.ctrl에 있다.|
|sensor/physics|q, v, a, ctrl, time, wall, pad, load, veto|N행의 모의 상태·명령, 적분 뒤 시각, 벽시계 경과 s, 패드 N×2 및 하중 N 단위 힘, 감독기 상태다.|
|sensor/rgb|top, front, wrist_cam|T+1×96×128×3 uint8. 사후 복원 영상이다. 거리·렌더링 검증 전 원센서 대용으로 쓰지 않는다.|
|sensor/native*, depth*, masks*|top, front 및 ref, cal, mask|실제 관측 호출의 원본 상단 RGB, 두 뷰 깊이 m, 빈 기준, 위치·회전·수직 시야각, 예측 마스크. 전송 지연 실측과 계산 지연을 섞지 않는다.|
|plans|task, subtask, query, graph, node, candidate, edge, alternative, ik, segment, motion, recovery, replan|트랙 ID, 제약, 기각 원인, 예측 비용·경로와 승인 명령. 탐색 깊이와 예산, 순서와 기하 후보를 추적한다.|
|truth|replay, contact, seg*, 별도 JSONL|사후 qpos, 기하, 접촉 상대·위치·법선, 큐브 자세, 관측 시점 geom ID 및 대상 마스크, Oracle 탐색이다.|
|labels|audit, evaluation|양쪽 접촉·인양·안착·HOME 판정, 첫 발생 인덱스와 실제 종료 결과다. 미실행은 null이다.|

## 변환과 품질

[변환기](../research/phase09_expert_convert.py)는 sensor의 현재 및 과거만 관측 인덱스로 만든다. 목표와 단계, 시간 범위를 자료 위치와 함께 반환하며 미확인 미래, 완료 여부, 해시, 평가 시드, 정답 물체 좌표는 정책 입력에 넣지 않는다. 안전·채점 파이프라인에서만 labels를 읽는다. 기록기의 채널은 파일 분리이며 운영체제 접근 통제를 대신하지 않는다.

[비공개 변환](../research/phase09_gates_compress.py)에서 개발 10건의 수치 Parquet 2,315행을 다시 읽어 확인했다. 6/2/2 전 분할의 합이며 학습을 돌리지 않았다. A는 성공 FSM 단계 인계 참조 22건, B는 ACT용 8시점 명령 1,686개, C는 과거 두 시점과 8명령 1,684개다. G 전이와 H 지시·행동 참조는 각 2,315개다. T5 회귀군으로 D 후보 60개와 E 복수 유효 후보 순위 8묶음을 확인했다. 회귀군을 학습에 편입하지 않는다. F 복구 성공 라벨은 0건이다. A는 고수준 복수 목표 순서 정답이 없고 C도 같은 상태의 대안 실행 시연이 아직 없다.

G는 종료와 외부 수집 중단을 분리하고 양측 접촉, 초과 힘, 시간, 종료 시 충돌·미끄러짐·안착 오차 등 원시 성분을 기록한다. 아직 산출하지 않은 성분은 null이다. H의 문장은 검증된 작업 지시이며 완료를 단언하지 않는다. [내용 기반 압축](../research/phase09_expert_pack.py)은 SHA-256과 dtype·형상·슬래브 순서로 배열을 복원한다. 탐색 예산 소진과 미시도는 음성 정답으로 변환하지 않는다.

[저장 결과](phase09_expert.md) · [실험 파일 색인](phase09_gates_index.md)

[분할 저장](../research/phase09_expert_block.py)의 partition은 단일 쓰기 프로세스에서 12 GB 이하 블록과 원본 해시 목록을 만들고 남은 에피소드 수를 반환한다. 다음 호출 시에는 이전 각 블록의 읽기 전용 원격 마운트, 외부에서 확인한 파일 목록, 최초 저장한 block.json 해시가 필요하다. confirm이 원격 내용과 중복·누락을 검증하고 이전 원본이 바뀌었으면 중단한다. 잘린 파일과 잘못된 참조를 거부하는 자동 테스트를 수행했다. 12 GB 실블록 전송 실험은 실시하지 않았다.

## 품질 감사와 선택적 로딩

[검사 코드](../research/phase09_expert_quality.py)는 고정 분할, 전환 수, 완료와 엄격 완료의 포함 관계, 사용한 과거·신규 배치 목록 및 원격 해시를 검사한다. [분할별 품질](../results/phase09-gates-v1/split_quality.csv)과 [검사 결과](../results/phase09-gates-v1/quality.json)를 제공한다.

|분할|장면|완료|무명령|G 전이|B 행동 묶음|
|---|---:|---:|---:|---:|---:|
|Train|6|2|4|1,700|1,686|
|Validation|2|0|0|615|0|
|Test|2|0|2|0|0|
|회귀|10|8|2|변환 제외|변환 제외|

Test 두 장면은 관측 후 출발을 보류했다. 시간 0에서 종료한 이 기록을 지우거나 가상 정지 명령을 삽입하지 않는다. Validation에는 실패 이력만 있고 정상 모방 시연은 없다. 현재 1,686개 창이 모두 두 장면에서 왔다. 이 표본으로 학습량과 독립 일반화를 평가할 근거는 부족하다. 후속 수집 시 성공·실패·복구의 장면별 분포와 무명령 건수를 추적하고 기존 분할을 보존한다.

[선택 로더](../research/phase09_expert_reader.py)는 원격 재검증 해시로 두 파일을 열 때 한 번 확인한 뒤 센서의 q·time 및 요청한 카메라의 현재와 과거 슬래브를 읽는다. 입력은 (이력 길이, 6) rad, (이력 길이,) 초, 카메라별 (이력 길이, 96, 128, 3) uint8이다. 창의 시작이 장면 앞이거나 끝이 마지막 명령을 넘으면 거부한다. 라벨과 명령은 이 인터페이스에 들어오지 않는다. 합성 원장에서 단위 테스트했다. 원격 60개 파일 검사는 별도 전체 복원 경로로 수행했다.

```python
from phase09_expert_reader import ObservationReader

# receipts는 calibrated/checksums.csv를 csv.DictReader로 읽은 행 목록이다.
# directory는 마운트된 blocks/pilot-3951000-on이다.
with ObservationReader(directory, receipts, split="train", blocked=protected_ids) as reader:
    observation = reader.observation(1, history=2, cameras=("top", "wrist_cam"))
```

### 비공개 CPU에서 블록 한 개씩 저장하기

원본 expert 폴더를 모두 읽기 전용으로 마운트하고 `protected.json`에 공식·회귀 시드와 장면 지문을 JSON 배열로 넣는다. 첫 블록을 만들 때는 다음 예처럼 실행한다. 경로 변수는 실제 입력 버전의 마운트 위치다.

```bash
python phase09_expert_block.py /kaggle/working/part-001 "$SOURCE_A/expert" "$SOURCE_B/expert" --blocked protected.json
```

출력에 표시된 SHA-256은 block.json의 해시다. 이 값을 원격 저장본과 독립적으로 보관하고 해당 버전의 전체 파일 목록을 확인한다. `files-001.txt`는 part-001 기준의 상대 경로를 한 줄에 하나씩 담는다. 같은 원본을 다시 연결한 후 남은 에피소드가 있을 때만 다음을 실행한다.

```bash
python phase09_expert_block.py /kaggle/working/part-002 "$SOURCE_A/expert" "$SOURCE_B/expert" --blocked protected.json \
    --previous "$SAVED/part-001" files-001.txt "$HASH_001"
```

세 번째부터는 최초 블록부터 순서대로 --previous 인수를 추가한다. 분할 검증은 파일별 SHA-256, 목록 일치, 블록 순서 및 에피소드 중복을 확인한다. 중단된 부분 폴더를 덮어쓰지 않는다. 같은 세션의 부분 출력도 디스크를 점유하므로 원격에 저장하기 전 총 사용량을 확인한다. 실제 분할은 보수적 여유를 남기므로 계산기의 예상 건수보다 일찍 닫힐 수 있다.
