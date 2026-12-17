# G · 모듈 계약과 비교 후보

현재는 Python 호출이다. ROS 2 설치나 로봇 통신은 수행하지 않았다. [ROS 2 Jazzy 인터페이스](https://docs.ros.org/en/jazzy/Concepts/Basic/About-Interfaces.html)의 Topic은 관측 및 상태 스트림, Service는 짧은 단발 질의, Action은 취소 가능한 긴 계산·실행에 대응시킨다. [MoveIt 2](https://github.com/moveit/moveit2)로 옮기려면 모델의 관절·TCP·충돌 형상과 시간 매개변수를 먼저 일치시켜야 한다.

## 자료형과 실패 전파

모든 관측에 촬영 시각과 frame_id를 붙인다. 현재 stamp는 시뮬레이션 초(float64), 경과 시간은 단조시계의 차이(ms), 배열은 별도 표시가 없으면 float64다. 글로벌 ID는 없다. 카메라 내부 좌표는 오른쪽 u, 아래 v 픽셀, 광학축 깊이 m다. 기하 정보는 베이스 좌표(m), 각도 rad다. 현재 모델에서는 베이스가 월드 원점이다. 제어 명령은 팔 5+열린 집게 1의 절대 관절 목표다. 형상 추정 불확실성은 클래스별 이전 Validation의 위치 오차 p95(mm)로 개별 관측의 확률 보정값이 아니다.

|모듈과 ROS 2 후보|입력 → 출력|갱신·실패|의존성·독립 시험|
|---|---|---|---|
|존재 / Topic|깊이·기준 (192,256), 셀 XY(2) → 상태 enum, 허가 bool|관측마다, 근거 부족 UNCERTAIN|presence.decide, v4|
|검출 / Topic|RGB uint8 (192,256,3) 또는 깊이 → box int[4], class int, 이름 str, 점수|관측마다, unknown|generalize, v5|
|분할 / Topic|현재·기준 깊이 → bool[H,W]×N|관측마다, 고립 픽셀 보류|instances.extract, v5|
|추적 / Topic|이전·현재 Instance 목록 → 장면 내부 int ID와 streak|5·10Hz 목표, ambiguous·lost|watch.match, v9|
|위치 / Topic|깊이·보정·마스크 → (N,3) 점군, 중심·치수·상단 (3), 각도 또는 null|관측마다, 높이·지지 불일치|prepose.instance, v6|
|파지 계획 / Service|Instance → 복수 Candidate|새 관측, 빈 목록·폭·빈 공간·법선 거부|prepose.proposals, v6|
|동작 계획 / Action|선택 후보·q·속도(6) → 경로(T,6)|이벤트, ik·rate·시간 초과|routes.route, v8·10|
|충돌 검사 / Service 또는 Action|경로·상태·주변 관측 → 판정·거부 경로|발행 전·다시 계획할 때, path·initial_interference|feedback.safe, v8|
|시각 보정 / Action|시각·측정·후보·경로 → 유지·수정·제동|시뮬레이션 5Hz, 최대 두 번 변경|preflight, v11|
|로봇 제어 / Topic|승인 목표 (6) → q·속도·TCP (3)·상태|30Hz, 20 substep, 경고·접촉 즉시 종료|routecheck.advance, v8|
|작업 관리 / Action|요청 이름·선택 ID·목적지 필요 여부 → 시도와 종료 상태|이벤트, 단계 누락·타임아웃 중단|integration·recovery, v11~13|

각 독립 시험은 [색인의 Kaggle 저장 버전](phase09_pregrasp_files.md)에서 마지막 Python 파일을 실행한다. 인터페이스 단위 검사는 [자동 테스트](../tests/test_phase09_pregrasp.py), 통합 근거는 [F](phase09_integration.md)다. 현 구조는 시뮬레이션 함수와 데이터 클래스 중심이다. 실제 발행·구독, QoS와 하드웨어 watchdog은 미구현이다. 장시간 계획은 작업 취소와 장면 버전 무효화가 가능한 Action으로 분리한다.

## 알고리즘 선택

|후보·근거|관측과 산출|필요 데이터·비용과 판단|
|---|---|---|
|깊이 차분·ExtraTrees 및 RGB-D 결합|표면 차, 분리 영역, 클래스, 색 지문|빈 장면과 보정 필요. CPU에서 개별 장면의 근거를 역추적할 수 있어 우선 적용|
|[Ultralytics 분할](https://docs.ultralytics.com/tasks/segment)·검출 미세조정|RGB → 상자 또는 인스턴스 마스크와 클래스|장면별 상자·마스크와 GPU 학습 필요. [AGPL-3.0·Enterprise 조건](https://www.ultralytics.com/license)을 확인하고 실제 라벨 확보 뒤 비교|
|[YOLO-World](https://github.com/AILab-CVC/YOLO-World)·[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)|영상과 어휘 또는 문장 → 문구별 상자|미지 종류를 언어로 찾는 별도 시험. 텍스트·영상 추론 및 검증 라벨 필요. 저장소 코드 각각 GPLv3, Apache 2.0|
|[SAM 2](https://github.com/facebookresearch/sam2)|영상과 점·상자 등의 프롬프트 → 마스크·추적|범주를 자체 확정하지 않는다. 메모리와 연속 영상 계산 비용, 프롬프트 오류가 있다. 코드·체크포인트 Apache 2.0 조건 확인|
|기하학과 [힘 폐쇄](https://modernrobotics.northwestern.edu/nu-gm-book-resource/12-2-3-force-closure/)|점군 → 단면·접촉 방향|마찰 원뿔 모서리의 힘과 모멘트로 만든 행렬이 전체 공간을 생성하고 양의 계수로 영벡터를 만들 수 있어야 한다. 현재 투영 법선 점수만으로 증명할 수 없다|
|[GG-CNN](https://github.com/dougsm/ggcnn)·[GR-ConvNet](https://github.com/skumra/robotic-grasping)|깊이 또는 RGB-D → 픽셀별 품질·각도·폭|평면 파지 라벨, 입출력 보정이 필요하다. 각도는 두 배 각의 사인과 코사인으로 대칭을 다룰 수 있다. 경량 합성곱과 잔차 합성곱의 지연은 미측정|
|[GraspNet](https://github.com/graspnet/graspnet-baseline)·[Contact-GraspNet](https://github.com/NVlabs/contact_graspnet)|3D 점군 → 6자유도 후보·접촉 기반 자세|3D 파지 데이터, 점군 연산·GPU 환경과 5축 도달성 필터가 필요하다. SO-101 접촉 정답이 없어 성능 판단 보류|

새 배치의 실패와 실제 가림을 구별하는 데 기존 가중치와 기하학이 유용해 이번에 CPU에서 검증했다. 외부 후보의 연산비는 정성적 추정이다. 사전학습 체크포인트·데이터·파생물의 조건을 개별 검토하기 전 외부 모델을 배포하지 않는다.

## 자산

[Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)와 [Amazon Berkeley Objects](https://registry.opendata.aws/amazon-berkeley-objects/)는 CC BY 4.0으로 출처와 변형 내역을 기록해야 한다. [Objaverse](https://objaverse.allenai.org/docs/objaverse-1.0/)는 객체별 license 필드를 확인한다. [YCB](https://www.ycbbenchmarks.com/object-models/)는 모델 제공 페이지에서 개별 파생 파일의 재배포 허용 범위를 확정하지 못해 도입을 보류한다. 이번 실험에는 추가 자산을 내려받지 않았다. AI Hub 소형객체 데이터도 보유본·권한·좌표계와 파지 라벨 의미를 확인하기 전에는 평가에 쓰지 않는다.
