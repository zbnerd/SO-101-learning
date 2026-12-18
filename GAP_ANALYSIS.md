# SO-101 · 어떤 동작을 스스로 할 수 있는가

[9n 합성 결과와 9o 진입 상태](#9n-합성-정책-후속과-9o-진입) · [배치와 평가 순서](reports/phase09_randomized.md)

[9n 제어기별 판정](#9n-제어기별-판정)과 [9m 복귀·반복](#9m--복귀와-반복을-분리한-최신-판정)부터 확인한다. 아래 각 버전의 이전 상태는 실험 당시의 이력이다.

2026-12-18 · [실행 계약](PIPELINE.md) · [알고리즘 비교](DESIGN.md) · [검출·정지 실험](reports/phase09_perception.md) · [판단 기록](DECISIONS.md)

기존 23단계 표의 기준은 상단 카메라로 주황 큐브와 원형 플라스틱 통을 관측하는 MuJoCo 작업이다. 실기 보정이나 임의 물체로의 일반화는 포함하지 않는다. 한 단계의 검증 완료가 그 뒤 단계의 완료를 뜻하지 않는다.

| 상태 | 판정 근거 |
|---|---|
| 미구현 | 해당 입력에서 필요한 출력을 만드는 실행 경로가 없다. |
| 구현 완료, 미검증 | 실행 코드는 있으나 해당 기준의 실험 근거가 없다. |
| 부분 검증 | 일부 조건만 확인했거나 실패했다. Oracle 동작과 평가 전용 신호도 사용 범위를 구별한다. |
| 독립 검증 완료 | 명시한 범위에서 독립 시험을 통과했다. 다음 모듈과의 연결 증거가 남아 있다. |
| 통합 검증 완료 | 명시한 조건에서 앞뒤 모듈을 실제로 연결해 성공 조건을 검증했다. |

## 9h · 열린 집게 재관측

[상세 보고서](reports/phase09_servo.md) · [조건별 수치](results/phase09-servo-v1/servo_summary.csv)

| 기능 | 상태 | 증거와 한계 |
|---|---|---|
| 관절 동기화와 배경 갱신 | 독립 검증 완료 | 동일 192개 관측에서 현재 자세 26개, HOME 기준 0개 수락. 실제 카메라 외부 보정과의 편차는 미검증이다. |
| 단독 큐브의 중간 정지 보정 | 통합 검증 완료 | 초기 오차·외부 이동 18쌍 모두 B가 5mm 이내. 정지 뒤 다시 이동하는 목표는 미검증이다. |
| 동일 클래스 ID와 가림 복구 | 부분 검증 | 두 큐브 주기 보정 1/6, 소실 뒤 같은 자리의 복귀 6/6. 교차 운동이나 다른 큐브로 바뀐 경우는 미검증이다. |
| 비동기 제어 | 부분 검증 | D에서 모든 승인 명령을 전달했지만 267개 벽시계 슬롯 누락. 30Hz 적용 보류. |
| 펜 가시성 | 부분 검증 | [정면 4건 확인](results/phase09-servo-v1/pen_front.csv)만으로 장애물 여유가 입증되지 않아 기존 보류를 유지한다. |

## 후속 단독 검증 · 접지와 목표 높이

[상세 보고서](reports/phase09_stability.md) · [실험 버전과 코드](reports/phase09_stability_files.md). 아래 결과는 기존 복수 배치의 실패를 대체하지 않는다.

| 기능 | 상태 | 근거와 다음 확인 |
|---|---|---|
| 2~4 깊이 관측 속도 | 독립 검증 완료 | [102쌍](results/phase09-stability-v1/observe_cost.json)의 출력 동일. 관측 p95 96.72ms로 30Hz에는 부족하다. 9g의 정지 관측 수치다. 9h의 이동 관측 시간과 분리한다. |
| 3 가림 판정 | 부분 검증 | [펜 보류 4건](results/phase09-stability-v1/pen_visibility.csv)은 팔을 렌더에서 제거해도 가시 영역이 같았다. 가림과 주변 장애물을 구별할 필요가 있다. |
| 9~10 관절 계산과 경로 | 부분 검증 | [기존 거부 37건](results/phase09-stability-v1/clearance.csv) 중 집게 34, 어깨 3. 집게의 여유 개선과 별개로 어깨의 간섭, 도달하지 못한 IK 경로가 남았다. |
| 11 초기 접지 | 독립 검증 완료 | [다중 접촉과 구름 저항](results/phase09-stability-v1/support.csv)에서 펜과 튜브 각각 20/20. 해당 강체와 탁자 조합에 한정한다. |
| 11 추정 중심 +50mm | 부분 검증 | [단독 통합](results/phase09-stability-v1/stable_summary.csv)에서 튜브 20/20과 큐브 18/20 통과. 펜 16/20 미달이다. |
| 11 추정 상단 +50mm | 통합 검증 완료 | 단독 컵 19/20, [새 기울기 병](results/phase09-stability-v1/pitch.csv) 18/20. 정지한 물체와 검증한 기울기에 한정한다. 기존 중심 기준은 둘 다 0/20이다. |
| 12 이동 중 재관측 | 부분 검증 | [9h 추적](results/phase09-servo-v1/track.csv). 최초 승인된 27개 배치의 6~24프레임에서 171/189 확인. 같은 색 두 큐브는 25/42에 그쳤다. |

## 다중 객체 확장 · 9d~9g

[보고서](reports/phase09_multi.md) · [산출물과 버전](reports/phase09_multi_files.md). 아래 상태는 기존 RGB 전용 경로와 별도로 관리한다.

| 단계와 기능 | 상태 | 근거와 남은 한계 |
|---|---|---|
| 2 실물 영상 조사 | 부분 검증 | [전체 구간](results/phase09-multi-v1/streams.csv) 45개 시연, 상단·손목 정합 43개. [후보](results/phase09-multi-v1/observations.csv)는 표본 판독이며 물성·수량 정답이 없다. |
| 3~4 합성 물체와 통 | 독립 검증 완료 | [24개 형상](results/phase09-multi-v1/catalog.csv) 렌더 확인. [깊이 분할](results/phase09-multi-v1/regions_per_class.csv) 기본 배치에서 19종 통과. 빈 배경과 보정 필요. |
| 3~4 RGB 다중 클래스 | 부분 검증 | [전이 및 경량 YOLO](results/phase09-multi-v1/grid_per_class.csv)는 과거 큐브를 0/180 검출해 제어에서 제외했다. |
| 3~4 새 형상과 미지 거부 | 부분 검증 | [집중 채점](results/phase09-multi-v1/focus.csv)에서 깊이 방식이 새 형상 36/48, 가려진 대상 9/34를 맞혔다. 미지 6/48 오인. 개방 어휘 검출은 미구현이다. |
| 4~7 위치와 방향 | 부분 검증 | [위치](results/phase09-multi-v1/locations.csv) 기본 671개 수평 RMSE 1.18mm. 방향·통 내부 여유·실물 깊이 오차와 시간 동기화는 미검증이다. |
| 4·7 개체 ID와 선택 | 부분 검증 | [선택](results/phase09-multi-v1/selection.csv)에서는 복수 후보 24/24 보류 후 ID로 지정했다. 정지한 큐브 외 신원 정답 대조, 가림 후 재식별과 이동 추적이 남았다. |
| 9~10 경로 사전 검사 | 부분 검증 | [로봇 단독 사전 실행](research/phase09_multi_reach.py)에서 경로 37개 보류. 사각지대와 움직이는 장애물은 다루지 못한다. |
| 11 단독·복수 정지 | 부분 검증 | [단독 112/190, 복수 16/20](results/phase09-multi-v1/reach_by_class.csv). 복수 기준은 큐브만 통과했다. [정지 대조](results/phase09-multi-v1/idle.csv)에서 다른 물체의 이동을 확인했다. |
| 11 같은 색 두 큐브 중 지정 | 통합 검증 완료 | [좌우 각 5회](results/phase09-multi-v1/by_id.csv) 모두 정지. 이산적 두 위치 영역, 고정 자세·카메라·정지 물체로 한정한다. |
| 12 이후 다중 객체 작업 | 미구현 | 재인식·정밀 하강·물리적 파지·안착은 이번 검증 밖이다. |

## 23단계별 점검

아래의 [인식](research/phase09_detection.py), [좌표·허가](research/phase09_localize.py), [접근](research/phase09_detect_reach.py), [정지](research/phase09_hover.py), [Oracle](research/phase09_pick.py), [정책](research/phase09_policy.py), [접촉](research/phase09_telemetry.py)은 서로 다른 실행 경로다.

| # | 기능 | 상태 | 구현·실험 근거 | 빠진 연결 또는 다음 확인 |
|---:|---|---|---|---|
| 1 | 초기 관절과 TCP | 통합 검증 완료 | [초기화](research/phase09_detection_scenes.py)에서 HOME·base 검사, 접근에서 패드 중점 사용 | 시작 자세 한 종류, 실기 영점 미검증 |
| 2 | 카메라 관측 | 통합 검증 완료 | [카메라](results/phase09-scene-check-v1/scene_check.json), [기존 정책 관측](reports/phase09_simulation.md)과 상단 RGB 입력 | 새 검출기는 손목·정면 융합 미사용 |
| 3 | YOLO 존재 판단 | 부분 검증 | [검출 결과](results/phase09-perception-v1/strata.csv), [허가](results/phase09-perception-v1/permission_v2.csv) | 완전 가림과 진짜 부재에서 모두 접근을 막지만 둘을 구별하지 못한다. 부분 가림 16/30 검출 |
| 4 | 대상·통 검출 | 통합 검증 완료 | [YOLO](research/phase09_yolo.py), [일반 장면 두 클래스](results/phase09-perception-v1/detection.json), 접근의 단일 후보 검사 | 주황 큐브 한 개와 고정 규격 통에 한정. 복수 후보 선택과 다른 색·재질 미검증 |
| 5 | 3D 기준점 | 부분 검증 | [위치 오차](results/phase09-perception-v1/localization_v2.json), 좌표·허가의 position | 상단 평면과 높이를 알고 있을 때만 가능. 깊이·기울기를 영상으로 측정하지 않았다 |
| 6 | 카메라 → 베이스 | 통합 검증 완료 | [고정 카메라](research/phase09_objects.py), 정지의 project와 base 일치 검사 | 좌표축이 고정된 시뮬레이터 한정. 외부 보정 오차 시험 필요 |
| 7 | TCP 상대 위치 | 통합 검증 완료 | [기존 정지](results/phase09-hover-v2/cases.csv)와 접근의 plan 입력 | 초기 RGB는 첫 관측에 한정. 9h 깊이 분기는 관절·TCP와 추정 목표를 갱신한다. |
| 8 | 파지점과 방향 | 부분 검증 | [정답 위치·물체별 자세 대조](reports/phase09_simulation.md), 상단 접근용 고정 기울기 | 인식한 형상으로 파지 방향·폭을 결정하는 경로 없음 |
| 9 | 목표 관절 계산 | 통합 검증 완료 | [도달 검사](results/phase09-reach-v1/probes.json), 정지의 bank·plan, 접근의 범위 검사 | 제한된 상단 목표만 검증. 임의 6D 자세·실기 IK 미검증 |
| 10 | 경로와 충돌 회피 | 부분 검증 | [9k 후보별 검사](results/phase09-path-v1/paths.csv) | 독립 물리 충돌 33건 사전 거부. 전면 차단 6건은 시작 시 간섭이다. 이동 장애물은 미검증이다. |
| 11 | 열린 집게 상단 정지 | 통합 검증 완료 | [색상 30/30](reports/phase09_hover.md)과 [새 접근 결과](results/phase09-perception-v1/approach.csv) | 아래 범위만 인정. 가시성 거부, 시작 자세 변화와 다물체 경로 확인 필요 |
| 12 | 재인식과 보정 | 부분 검증 | [깊이 기반 큐브 재관측](reports/phase09_servo.md)과 [실제 보정 시각](results/phase09-servo-v1/servo_events.csv) | 24번째 명령 이후 연속 추적, 같은 종류 개체 교차, 실제 카메라 보정과 시각 동기화는 미검증 |
| 13 | 정밀 하강 | 부분 검증 | [9i 단독](reports/phase09_contact.md) · [9k 두 물체](results/phase09-path-v1/sessions.csv) | 정적 큐브, 다른 형상·가림 하강은 미검증 |
| 14 | 그리퍼 닫기 | 부분 검증 | [적응형 개구](reports/phase09_contact.md) · [폐쇄](results/phase09-path-v1/sessions.csv) | 큐브 외 미검증, 2551018 밀림 초과 |
| 15 | 파지 판단 | 부분 검증 | [기존 판정](reports/phase09_lift.md)과 [저마찰 기록](results/phase09-path-v1/slip_warning.csv) | 접촉 하중만으로 초기 미끄러짐을 확정할 수 없다. |
| 16 | 들어 올리기 | 부분 검증 | [Oracle v3](results/phase09-pick-v3/pick.json) 파지 20/20, [학습 정책](reports/phase09_simulation.md) 각 0/20 | [9j 단독 정적 큐브](reports/phase09_lift.md)는 연결, 다른 형상 미검증 |
| 17 | 파지 유지 확인 | 부분 검증 | [9j 기존](reports/phase09_lift.md) · [보간 대조](results/phase09-path-v1/static_test.csv) | 보간 후 21/21. 9l 운반 중 24/24 유지. 저마찰 조기 경보 미해결 |
| 18 | 목적지 재인식 | 부분 검증 | [통 재관측](results/phase09-path-v1/sessions.csv) · [대조군](results/phase09-path-v1/controls.csv) | 공중 유지 후 25/25. 외곽 부분 가림 및 전체 내부 체적은 미해결 |
| 19 | 운반 | 부분 검증 | [9k 계획 및 독립 사전 검증](reports/phase09_path.md)과 기존 Oracle 통 경유 | 9l 주 장면 24/24 상단 도착. 장애물 일반화 미검증 |
| 20 | 내려놓기 | 부분 검증 | Oracle의 고정 배치점 | 9l 빈 통 24/24 지지 확인. 점유 시 내려놓기 보류 |
| 21 | 개방과 해제 | 부분 검증 | Oracle drive의 개방·대기와 [실험 대조](reports/phase09_simulation.md) | 9l 24/24 개방 직후 분리, 5건 후퇴 중 접촉 재발 |
| 22 | 안착·작업 판정 | 부분 검증 | Oracle v3 안착 17/20, 전체 3/5. [정책](results/phase09-roll-bc-v1/bc.json) 전체 0/5 | 9l 깊이와 독립 채점 19/30. 미세 공중 간격과 잔여 물체 판단 미해결 |
| 23 | 복귀·반복 | 부분 검증 | Oracle drive의 계획된 다물체 순서 | 새 관측으로 다음 대상을 결정하고 실패 복구하는 FSM 없음 |

## 별도로 보존하는 근거

- Phase 1~4의 관절 표현·시계열 연구와 [응답 보정](reports/phase09_response.md), [주파수 분석](reports/phase09_spectrum.md), [제한 전 분석](reports/phase09_prelimit.md), [손목 진단](reports/phase09_wrist.md)은 모델 입력과 동작을 설명한다. 이 결과로 검출·접근 능력을 판정하지 않는다.
- [Phase 5](reports/phase05_computer_vision.md)의 YOLO11n-seg 후보에는 독립 실물 정답이 없었다. [BC](reports/phase06_behavior_cloning.md), [ACT](reports/phase07_act.md), [Diffusion](reports/phase08_diffusion_policy.md), [전체 학습](reports/phase09_mujoco.md), [혼합](reports/phase09_hybrid.md)은 새 인식기의 상자를 입력받지 않는다.
- 9c의 네 정책은 시드당 물체 4개, 5시드에서 각각 전체 성공 0/5였다. [고정 명령 대조](research/phase09_fixed.py)와 실제 좌표를 아는 Oracle의 직사각형 통 결과를 이번 원형 통 접근과 합산하지 않는다. [기존 정책 상단 통과 진단](results/phase09-hover-v1/original.csv)도 별도다.

## c8075fa 당시 중단 지점

[통합 재검산](results/phase09-perception-v1/audit.json)에서 기존 30개 단독 배치의 29개와 별도 통 동반 30개가 상단 정지에 성공했다. 6015는 검출 점수가 부족해 출발하지 않았다. 45개 대조에 접근하지 않았다. 최초 관측만 이용한 정적 동작에 한해 11단계까지 연결한 증거다. 8·10단계의 범용 파지 자세와 경로 안전성은 미완성이다. 다음 확인 대상은 3·4단계의 부분 가림과 6015 같은 저신뢰 장면이다. 12단계부터의 시각 재보정과 하강은 시작하지 않았다. Phase 10 진입은 보류한다.

## 2026-12-18 · 18a76fc 이후 판정

아래의 보완 결과가 앞선 시점별 기록을 갱신한다. [물체별 26개 기능](CAPABILITY_MATRIX.md)과 [전체 산출물](reports/phase09_pregrasp_files.md)을 함께 본다.

|단계|현재 상태|근거와 미해결 기능|
|---|---|---|
|3 존재|부분 검증|[정해진 셀의 63/64](reports/phase09_presence.md). 가림판 너머 복구, 미지 물체, 임의 작업 공간 부재 판정 미해결|
|4 인식|부분 검증|[새 형상·겹침](reports/phase09_generalize.md), [영역 분류](reports/phase09_transformer.md). 안경은 시점 변경 후 허가 5/5, 새 안경 형상 분류는 6/18|
|8 파지 자세|부분 검증|[고정 위치 회전](reports/phase09_prepose.md). 7종 5/5 상단 자세. 접촉 높이의 IK와 패드 접촉 품질, 컵·공구 단면 미검증|
|10 경로|부분 검증|[다른 경유점](reports/phase09_routes.md). 정적 병 3/5, 도중 등장 1/5. 불시 장애물 제동·범용 경로 탐색 미검증|
|12 재인식과 보정|부분 검증|[독립 추적](reports/phase09_watch.md), [열린 상단 정지](reports/phase09_integration.md) 새 큐브 배치 13/21. 임의 교체·지속 실시간·펜 회전 복구 미검증|
|13 이후 (9h 당시)|미구현|9h의 인식 기반 연결은 상단 정지에서 끝난다. 기존 Oracle 실험은 보존한다.|

## 2026-12-18 · 9i 정적 큐브 후속 판정

[지표](results/phase09-contact-v1/summary.csv) · [실험 보고서](reports/phase09_contact.md) · [현재 범위](CAPABILITY_MATRIX.md)

|단계|판정|증거와 한계|
|---|---|---|
|13|통합 검증 완료 · 고정 크기 단독 큐브 한정|정면 재관측 후 적응형 14/16 하강, XYZ 오차 p95 2.83mm. 최초 장면 보류 1건, 재추정 불일치 1건. 마지막 50mm 연속 시각 보정은 미검증|
|14|통합 검증 완료 · 같은 조건|14회 폐쇄 모두 양쪽 접촉. 고정 팔은 2mm 이동 한도를 넘었다. 개구 모델과 위치 제어를 썼으며 접촉력 직접 제어와 다른 물체는 미검증|
|15|부분 검증|같은 큐브 접촉과 빈 폐쇄를 분리했다. 접촉 상대 ID는 사후에만 알 수 있고 복수 물체·미끄럼·실물 센서·하중 안정성은 미검증|
|16 이후|미구현 · 이 카메라 경로|9j에 남겨 두었다. 과거 Oracle 인양은 별도 대조다.|

## 2026-12-18 · 9j에서 확인한 15~17단계

[실행 계약](PIPELINE.md) · [상세 연구](reports/phase09_lift.md) · [분모별 결과](results/phase09-lift-v1/summary.csv)

|단계|상태|통과한 범위 및 남은 문제|
|---|---|---|
|15|부분 검증|[센서 승인](research/phase09_lift_control.py)과 빈 대조 구분. B에서 밀림 2mm 초과 2회도 승인했다. μ 0.025에서 일측 경보보다 슬립이 먼저 발생했다. 상대 운동 독립 관측 필요|
|16|통합 검증 완료 · 단일 명목 큐브 허가 후|[수직 IK와 경로](research/phase09_lift.py), 각 방식 26/26 분리·45mm 이상, 초기 보류 포함 26/30. 가벼운 정적 단독 큐브, 2초 경로 한정|
|17|부분 검증|[그리퍼 기준 채점](research/phase09_lift_audit.py), 각 방식 유지 24/26. 재접촉의 원인, 관측 기반 조기 감지와 복귀는 미해결|
|18 이후|미구현 · 이 카메라 경로|유지 후 종료. 수평 이동과 안착, 복수 물체 및 실기 안전성은 주장하지 않는다.|

## 2026-12-18 · 9k의 카메라 기반 정적 큐브와 통

[전수 배치](results/phase09-path-v1/sessions.csv) · [기하 계획·독립 접촉](results/phase09-path-v1/paths.csv) · [팔 가림 경계](results/phase09-path-v1/boundary.csv) · [전체 보고서](reports/phase09_path.md)

아래는 위의 Oracle·학습 정책 이력을 보존하면서 이번 카메라 경로만 판정한 표다. 통합 검증 완료의 적용 조건은 단독 정적 큐브, 고정 카메라와 배치 범위다.

|단계|기능|이번 통합 경로의 판정과 한계|
|---|---|---|
|1·2|초기 관절과 TCP, 카메라|통합 검증 완료 · 최초 30배치|
|3·4|존재와 검출|부분 검증 · 목적지는 30/30, 큐브와 통을 함께 확인하지 못한 5건 보류|
|5·6·7|좌표, 변환, 상대 위치|통합 검증 완료 · 테두리와 큐브의 고정 시점 깊이. 비정형 크기·일반 시점 제외|
|8|파지점·방향|부분 검증 · 단독 큐브 외 이전 판정 유지|
|9|IK|통합 검증 완료 · 관측 통과 배치에 한정. 먼 목적지는 미검출|
|10|계획·충돌 검사|부분 검증 · 명목 높이 경유, 추가 지형에서 탐색 한계 존재|
|11|상단 정지|통합 검증 완료 · 정적 접근의 전제|
|12|재인식·보정|부분 검증 · 정지 후 재관측. 연속 실시간 추적 제외|
|13·14|정밀 하강·폐쇄|통합 검증 완료 · 정적 큐브 실행. 2551018 밀림 초과 별도 실패|
|15|파지 판단|부분 검증 · 초기 저마찰 미끄러짐 미검출|
|16|들기|통합 검증 완료 · 명목 조건의 상승 허가 후 25/25|
|17|유지|부분 검증 · 2초 25/25, 일반 외란 없음|
|18|목적지 재인식|부분 검증 · 25/25, 별도 가림 오허가 2/136|
|19|운반|부분 검증 · 계획과 별도 물리 사전 검증까지. 주 실행 미구현|
|20·21·22·23|내려놓기·개방·안착·복귀|미구현 · 이 경로에서는 모두 미실행|

**9l 진입은 무장애·비가림 조건의 별도 연구만 조건부 가능**하다. 기본 B 경유 24/30과 위험 경로 승인 후 충돌 0건을 근거로 둔다. 가림에서의 잘못된 진행 허가와 독립 시험의 초기 간섭, 남은 미끄러짐 감지 문제를 해소하기 전에는 일반 운반을 보류한다.

## 9l · 빈 통과 큐브 한 개의 추가 근거

[물리 기록](results/phase09-place-v1/test.csv)과 [구현](research/phase09_place_task.py)에서 1~17의 기존 적용 한계를 유지한다. 18은 최초 목적지 30/30, 인양 후 26/26, 상단 도착 후 24/24로 한정해 통합 검증했다. 19는 목표 IK 2건이 보류됐다. 승인한 24건은 전부 실제 운반했고 20의 지지 확인까지 통합 검증했다. 21의 개방 직후에는 분리됐지만 [5건에서 후퇴 재접촉](results/phase09-place-v1/stop_contacts.csv)이 생겼다. 22는 후퇴한 19건 모두 2초 안정, [공중 영상의 오판](results/phase09-place-v1/decisions.csv)이 남아 부분 검증이다. 23은 이 경로에서 미구현이다.

다음 독립 검증은 개구 직후의 패드 간극과 피치 변화, 큐브 모서리까지의 전 구간 거리를 측정해야 한다. 재접촉과 영상 오탐을 해결하기 전 반복 작업을 연결하지 않는다. [보고서](reports/phase09_place.md)

## 9l 후속 · 69f7ad9 이후의 판정

[검증 기록](reports/phase09_place_stability.md)과 [물체별 표](CAPABILITY_MATRIX.md)가 위 9l 첫 실험 이후의 추가 근거다.

|단계|상태|실측 근거와 한계|
|---|---|---|
|3·4|부분 검증|[재관측](research/phase09_withdraw_policy.py)으로 신규 초기 보류 6건 복구. 실제 가림 일반화와 추가 카메라 교정은 남음|
|9·10|부분 검증|목표를 고정하고 초기값을 바꿔 신규 IK 7건 복구. [검사](results/phase09-place-stability-v1/gates.csv)가 위험 5건을 차단했지만 무경보 경로 19/43 거부|
|14·15·17|부분 검증|엄격 실패는 폐쇄 밀림 3건. [저마찰 경보](results/phase09-place-stability-v1/slip.csv) 지연 중앙값 136.7ms. 전단 비율만으로 미끄러짐 확정 불가|
|18~21|통합 검증 완료|고정 단일 규격·무장애 빈 통에서 [통합 D](results/phase09-place-stability-v1/test.csv) 운반·지지·개방·후퇴 30/30, 후퇴 경보 0건|
|22|부분 검증|[판정](research/phase09_withdraw_fusion.py) 음성 오판 0/80. 잡음·가림 등의 양성 보류 32/48. 실시간 센서 불일치 검증 필요|
|23|미구현|9m 연구에 조건부 진입 가능. 자동 반복 운용은 미승인|

## 9m · 복귀와 반복을 분리한 최신 판정

[9m 보고서](reports/phase09_fsm.md) · [상태별 분모](results/phase09-fsm-v1/states.csv) · [기능표](CAPABILITY_MATRIX.md)

|단계|상태|근거와 남은 검증|
|---|---|---|
|1~2, 5~7, 11, 13, 16|통합 검증 완료|[회귀 명령과 자세](results/phase09-fsm-v1/comparison.csv) 30/30 일치. 검증 범위는 기존 고정 보정과 단일 큐브다|
|3~4, 8~10, 12|부분 검증|[대상 선택 재관측](results/phase09-fsm-v1/recovery.csv) 5/6 복구. 2811024는 명령 없이 보류. 복수 ID 및 모든 위치의 IK 보장은 없음|
|14~15, 17|부분 검증|[독립 Test](results/phase09-fsm-v1/test.csv)의 폐쇄 밀림 초과 1건. [오류 주입](results/phase09-fsm-v1/fault.csv)에서 한쪽 접촉·빈 그립·저마찰을 차단했다. 안전 재파지와 조기 미끄러짐 감지는 미해결|
|18~21|통합 검증 완료|빈 통과 정적 큐브에서 29/29 운반·배치·해제·후퇴. 장애물과 통 이동의 일반화는 제외|
|22|부분 검증|[판단 코드](research/phase09_fsm_task.py)에서 일시 하중 잡음 2/2 복구, 지속 드리프트 2/2 정지. 영점 이상에도 안착을 확인할 방법 필요|
|23 단일 HOME|통합 검증 완료|[경유 궤적](results/phase09-fsm-v1/test_home.csv) 29/29 정지 기준 충족. RRT는 [계획 검증](results/phase09-fsm-v1/test_plans.csv)까지만 수행|
|23 복수 전제|부분 검증|[두 트랙과 접근 계획](results/phase09-fsm-v1/tracks.csv)이 위치에 의존. 기존 큐브가 있을 때 지지·이동 여부와 열린 패드 여유 미확인|
|23 반복 실행|미구현|단일 작업 후 종료한다. 다음 ID 선택부터 같은 통에 재배치하는 연속 물리 시험은 보류|

공통 안전 감시는 [20가지 오류](research/phase09_fsm_fault.py)에서 26개 차단 조건을 모두 중지했다. 센서 신호 대체, 계산 응답 유실과 초기 물리 조건을 분리했다. 실기 제동, 위험한 행동을 동반할 수 있는 복구, 작업 중 동적으로 변하는 장면은 추가 검증이 필요하다.

## 9n 제어기별 판정

[동일 배치 7조건](results/phase09-compare-v1/summary.csv) · [연구 보고서](reports/phase09_compare.md) · [명령 감시](research/phase09_transfer.py)

- **통합 검증 완료** 범위는 모의 추가 센서를 쓰는 9m의 단일 큐브 안착과 복귀다. 이번 30건 중 5건에서 재관측을 사용했다. 이전 단계에서 부분 검증으로 남긴 일반화·반복 조건은 유지한다.
- **부분 검증**인 동결 모델 명령 감시는 BC·ACT 합계 60건을 접촉 경보 전에 멈췄다. Diffusion의 자기 접촉 30건은 그대로다. 학습 모델의 13~23단계는 독립 실행 근거가 부족하다. 센서 입력 차이와 과거 상태 분포 차이를 줄여 별도로 비교해야 한다.
- **독립 검증 완료**인 후퇴 명령 오차 측정은 개발 3건의 오프라인 예측에 한정한다. 안전 검사를 포함한 후퇴 대체는 미검증이다. 신규 합성 GPU 학습은 **구현 완료, 미검증**이다. 고정 Validation 이후 별도 폐루프 Test를 진행한다. 9n 종료 후 Ubuntu Viewer와 Phase 10의 순서를 유지한다.

## 9n 합성 정책 후속과 9o 진입

- **독립 검증 완료**는 [50·100개 분할·학습과 명령 복원](reports/phase09_scale.md)이다. [단계별 결과](results/phase09-scale-v1/summary.csv)에서 기본·추가 감시 모두 정책별 양쪽 접촉 0/30이다. 학습 정책의 자율 접근·파지·운반은 **부분 검증**으로 두며 독립 후퇴 제어는 **미구현**이다.
- **통합 검증 완료**는 좁은 위치 범위의 [고전 단일 큐브](results/phase09-scale-v1/scale_classic.csv) 29/30에 한한다. 사각 통 한 건은 인식 보류다. [로컬 재생](results/phase09-scale-v1/viewer.json)은 **부분 검증**이다. ACT의 접촉 불일치는 [적분 전후 대조](results/phase09-scale-v1/alarm.json)와 XML 재로딩으로 해결했다. 다른 시드 재현과 수동 조작은 남아 있다.
- [9o 장면 복원](research/phase09_randomized.py)은 기존 다섯 배치에 대해 **독립 검증 완료**다. [배치별 변위](results/phase09-randomized-plan/historical.csv)는 수행 결과가 아니다. 네 물체의 인식 기반 연속 배치와 독립 100건 평가는 **미구현**이다. 단계별 근거는 [능력표](CAPABILITY_MATRIX.md#9o-무작위-배치와-다중-물체의-검증-범위)에 둔다.

## 9p · 단계별 제어 권한

- **13~15 부분 검증**. [목표 BC](research/phase09_goal_bc.py)는 새 12개에서 양쪽 접촉 12건, 엄격한 폐쇄 품질 10건이다. [ACT 폐쇄축](research/phase09_goal_jaw.py)의 단일 큐브 분담은 해당 배치에서만 통합 검증 완료다.
- **16~19 부분 검증**. 위 하강·폐쇄 후보 이후 고전 인양·운반 12/12와 [동결 모델이 직접 생성한 5축 운반](results/phase09-goal-v1/transfer.csv)의 각 0/6을 분리한다. 목적지 조건을 추가한 운반 및 전체 이탈 복구는 미검증이다.
- **20~23 부분 검증**. [목표 BC 통합](results/phase09-goal-v1/goal_test.csv)은 지지 미확인 4건과 후퇴 간격 거부 1건이 남는다. 실제 물체의 상대 자세가 후속 동작에 미치는 영향은 추가 측정이 필요하다. 기존 모의 센서와 [9o](reports/phase09_randomized.md) 진행 조건을 유지한다.

## 9p 후속 · 물체가 집게에 물리는 높이

- **13~15 부분 검증**. [크기별 시험](results/phase09-goal-contact-v1/size_trials.csv)에서 ACT 폐쇄축은 25·28·30mm 진입 후 각각 4/4, 6/6, 3/5가 양쪽 접촉에 도달했다. 20·35mm는 대상 선택에서 보류했다. 다른 크기의 인양·안착은 미검증이다.
- **20~23 부분 검증**. [인계 구간 대조](reports/phase09_goal_contact.md)에서 두 구간을 연달아 Goal BC에 넘긴 경우 지지 실패 4건에 물리적인 틈이 있었다. 지지 감시를 유지한다. 상대 자세의 센서 기반 갱신과 단일 구간 정책의 새 배치 검증이 남았다.

## 2026-12-18 · 9p 제어 분담 재생

**부분 검증**. [9p 기록](reports/phase09_goal_viewer.md)에서 13~23단계 제어 분담과 성공·실패를 확인할 수 있다. 폐쇄축을 위임한 Diffusion은 2951004 완료, 2951000 무접촉 정지다. Residual은 15단계까지만 재생한다. 기존 시드 재현이며 제어기 자체의 일반화 판정은 유지한다.

## 2026-12-19 · 9o·9p 범위를 확장했을 때

- **3~5, 18 부분 검증**. [9o B~D](reports/phase09_range.md)의 최초 관측·대상 선택 정지 58/90. [3b](reports/phase09_range_legacy.md)는 다섯 배치 모두 출발 보류. 물체별 가시성, 미확인 성분과 재관측 시점을 독립 개발군에서 검사한다.
- **8~12, 19~20 부분 검증**. [실패표](results/phase09-range-v1/failures.csv)의 초기 간섭과 탐색 예산 소진은 구분한다. 통만 이동한 30건에서 유지 8, 운반 2, 지지 1. 안전 여유를 유지하며 대체 경유점과 내부 재확인 시점을 비교해야 한다.
- **13~17 부분 검증**. [9p A](reports/phase09_range_hybrid.md)는 ACT 폐쇄 후 접촉 미확인 1건, B는 두 Goal 정책 모두 하강 후보 범위 위반 4건씩이다. 추정 목표의 분포 이탈과 실제 동작 권한을 따로 평가한다.
- **21~23 부분 검증**. 이력 보정의 신규 좁은 조건 회복 5건, 넓은 조건에서의 효과는 미측정이다. 53의 물리 안착과 마지막 복귀 자세는 확인했으나 제어 시간 내 완료 전이 실패다. 다른 배치에서 감시 제한과 복귀 안정 조건을 함께 확인해야 한다.
- **저장 궤적 표시 독립 검증 완료**. [통합 Viewer](reports/phase09_range_files.md)에서 370건의 종료 좌표를 대조했다. 실시간 추론, 여러 물체 연속 작업, 실기 검증은 남겨 둔다.
