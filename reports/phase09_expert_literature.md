# 9u · 작업 계획을 학습 데이터로 바꾸는 방법

문헌의 모델을 이 저장소에서 학습하거나 재현한 성적은 없다. 아래 데이터 요구량은 학습 표본의 단위와 필요한 변형을 표시한다. 논문별 수치가 SO-101에 필요한 최소 에피소드 수를 정해 주지는 않는다. 이번 원장에는 의사결정이 거의 없는 조기 거부와 같은 시드의 후보가 많아 프레임 수만으로 표본 충분성을 추정하기 어렵다.

| 원문 및 공개 자료 | 입력과 학습 목표 | SO-101에 필요한 데이터와 제약 |
|---|---|---|
| [Guided Imitation of Task and Motion Planning](https://arxiv.org/abs/2112.03386) | 계획기의 해로 고수준 선택과 저수준 정책을 지도한다. | 동일한 물체 관계에서 여러 목표와 대안이 필요하다. 단일 큐브의 고정 순서로는 순서 결정 능력을 분리해 평가하기 어렵다. |
| [OPTIMUS](https://arxiv.org/abs/2305.16309) · [공개 구현](https://github.com/NVlabs/Optimus) | 계획 시연의 영상과 행동 이력을 Transformer로 모방한다. | 카메라 정합과 연속적인 완료 궤적이 필요하다. 렌더링 시점과 실제 관측 시점을 구분하고 실물 데이터와 관절 표현을 맞춘다. |
| [PIGINet](https://arxiv.org/abs/2211.01576) · [프로젝트](https://piginet.github.io/) | 물체의 시각 특징, 기호적 상태, 목표와 순서를 받아 기하학적 실행 가능성을 예측한다. | 같은 문제의 성공·기각 순서를 모두 모은다. 이동식 로봇과 다관절 가구를 다룬 결과를 고정 팔의 성능으로 옮길 수 없다. |
| [PDDLStream](https://arxiv.org/abs/1802.08705) · [구현](https://github.com/caelan/pddlstream) | 기호 전제와 연속 자세 생성기·검사기를 연결하며 학습 표본이 필수는 아니다. | 파지, 임시 지지, IK를 별도 질의로 만든다. 오프라인 CPU 이미지에서 pddlstream 모듈을 찾지 못해 P5 비교 성적은 없다. |
| [Diffusion-CCSP](https://arxiv.org/abs/2309.00966) · [구현](https://github.com/zt-yang/diffusion-ccsp) | 제약별 연속 변수 분포를 배워 결합된 배치 후보를 생성한다. | 다양한 형상과 복수 유효 배치가 필요하다. 임시 위치와 재파지 자세를 제안하고 별도 검사한다. 기존 관절 명령 모델과 출력 단위가 다르다. |
| [HITL-TAMP](https://arxiv.org/abs/2310.16014) · [프로젝트](https://hitltamp.github.io/) | 긴 이동은 계획하고 접촉이 까다로운 구간에 사람의 시연을 결합한다. | 전환 시점과 인계 후 성공·실패 쌍이 필요하다. 현재 시뮬레이터 원장에는 사람의 교정 라벨이 없다. |
| [Learning Sampling Distributions](https://arxiv.org/abs/1709.05448) · [구현](https://github.com/stanfordasl/LearnedSamplingDistributions) | 환경과 시작·목표에 조건부인 표본 분포를 유효 경로에서 학습한다. | RRT 트리와 유효 경로, 좁은 통로의 다양한 배치가 필요하다. 기존 탐색에 복귀하는 조건을 유지한다. |
| [DAgger](https://arxiv.org/abs/1011.0686) · [공개 구현](https://github.com/HumanCompatibleAI/imitation) | 현재 정책이 방문한 상태에 전문가 행동을 질의하고 반복해서 데이터셋을 합친다. | 새 정책의 방문 상태와 검증된 교정 행동이 필요하다. 기존 실패 로그만으로는 이 절차를 실행했다고 볼 수 없다. |
| [Learning from Successful and Failed Demonstrations via Optimization](https://arxiv.org/abs/2107.11918) | 같은 기술의 성공과 실패를 함께 활용해 피해야 할 상황을 반영한다. | 같은 목표에서 비교 가능한 양·음성 궤적이 필요하다. 계획 시간 초과와 실제 접촉 사고를 구분한다. |

첫 비교는 같은 장면에서 확인된 후보들의 순위에 한정한다. 기존 탐색이 찾은 유효 집합 V와 앞 k개 추천 K에 대해 recall은 |V∩K|/|V|이다. V가 비어 있거나 후보 평가가 중단된 경우는 별도 집계한다. 추론과 실패 후 원래 탐색에 복귀하는 시간까지 합산한다. 기준 계획기가 중도 절단한 후보를 음성으로 넣으면 첫 후보를 쉽게 고르는 과대평가가 발생할 수 있다.

[LeRobot v3 문서](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)의 관절 표와 영상 분리 방식을 참고했다. 현재 내보내기는 관절 Parquet와 공용 영상 참조까지 구현했다. 허브용 메타데이터, 비디오 파일 시각 인덱스와 LeRobotDataset 직접 로딩은 미검증이다.
