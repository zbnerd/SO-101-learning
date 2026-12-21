# Phase 9 최종 보고서

2026-12-21 · [9y 기준 커밋](https://github.com/zbnerd/SO-101-learning/commit/7fb659dace9dbe69e7fddcde5eac68f0c1582510) · [재집계 코드](../research/phase10_rpl_audit.py) · [파일 및 버전](phase10_rpl_index.md) · [결정](../DECISIONS.md)

Phase 9는 9y에서 종료한다. 동결한 고전 FSM을 기본으로 유지하고 9y G도 비교 기준으로 남긴다. 새 정책은 [Phase 10](phase10_rpl.md)에서 검증한다. 기준선의 물체, 안전 조건, 기록과 모델 파일은 그대로 둔다.

## 어떤 능력이 검증됐나

- [통합 FSM](phase09_fsm.md)에서 관측, 관절·경로, 접촉·인양, 안착, 후퇴·HOME 판정을 연결했다. [생활용품](phase09_multi.md)의 검출 성능을 조작 능력으로 확대해 해석하지 않는다.
- [실물 캐시](phase09_vault.md)로 4,367개 시연의 [BC·ACT](phase09_pair.md)와 Diffusion을 1에폭 학습했다. [동일 초기 상태 비교](phase09_pair_eval.md)에서 단독 정책의 접촉·운동 제한 문제가 드러났다. 전체 사전학습에 쓰인 실물 시연은 독립 평가에서 제외한다.
- [9s](phase09_gates.md)의 장면 거부와 경로 실패, [9u](phase09_expert.md)의 후보·실행 원장, [9v·w](phase09_pitch.md)의 각도·시점, [9x](phase09_pitch_fusion.md)의 전체 경로 검사, [9y](phase09_pitch_redesign.md)의 객체 추적·재관측을 연결했다. 서로 다른 독립군의 총점 차이로 개선량을 계산하지 않는다.

## 마지막 독립 평가

[동결 설정](../results/phase09-redesign-v1/freeze.json) 및 [원본](../results/phase09-redesign-v1/perception.csv)으로 120개 장면 × 7개 제어기의 초기 물리 상태와 장면 지문을 맞췄다. 모든 거부를 포함한다.

|조건|기존|큐브 이동|통 이동|둘 다 이동|완료|Strict|
|---|---:|---:|---:|---:|---:|---:|
|A 고전 FSM|28|14|3|0|45/120|43/120|
|B 동결 9x J|30|20|3|0|53/120|53/120|
|G 9y 통합|30|20|3|0|53/120|53/120|

[9y 동일 배치 비교](../results/phase09-redesign-v1/effects.csv)에서 A→G는 8개 회복, 손실 0개였다. 절대 차이 +6.67%p, 상대 +17.8%, 층화 대응 95% 구간 +2.50~10.83%p, 양측 정확 McNemar p=0.0078125다. B→G는 회복과 손실이 모두 0이었다. 추가 인식 비용을 감수하고 G로 교체할 근거가 부족하다.

![9y 단계별 통과와 거부 분포](../figures/phase10/rpl/baseline.png)

## 관측과 경로를 분리한 사후 진단

G에서 통이 이동한 60개 중 39개에서 목적지를 확인했고 24개에서 대상까지 확인했다. 이 중 21개가 파지 전 전체 경로 검사에서 멈췄다. 나머지 3개가 완료했다. 둘 다 이동한 30개 중 29개는 물리 적분이 한 번도 진행되지 않았다. [단계 집계](../results/phase10-rpl-v1/prior_stages.csv)에서 각 열은 해당 판정의 기록이다.

[21개 장면](../results/phase10-rpl-v1/prior_stops.csv)의 최초 126개 후보는 각 장면 안에서 여섯 개 모두 기각 사유가 같았다. 운반 외곽 14개, 내려놓기 링크 4개, HOME 경로 3개다. 이 값은 후보에 마지막으로 기록된 사유다. 한 후보의 모든 내부 오프셋에서 같은 검사에 걸렸다고 해석할 수 없다.

[재계획 코드](../research/phase09_pitch_ycontrol.py)는 재확인 후 목적지를 갱신하고, 기존 대상과 시작 자세를 유지한다. 실제 두 번째 후보 목록을 만든 10개 장면에서 [순서대로 대응한 60쌍](../results/phase10-rpl-v1/prior_pairs.csv)의 yaw, 손목 roll, 폭, 점수는 모두 같았다. 사유 54쌍도 같았고 새 선택은 없었다. 기존 후보만 재정렬할 경우 이 126개 안에서는 승인 가능한 경로가 없다. 탐색에서 빠진 대안의 존재는 미확인이다.

## 큐브 0/120 해석

[구현](../research/phase09_gates_vision.py)에서 Ft는 YOLO11n-Seg 앞 5개 층을 동결한 자체 MultiGrid 검출기다. 전용 마스크 학습 모델의 결과로 인용하지 않는다. 9y 진단 기록 중 기존 9s 시드 120개만 연결했다. 저장된 NMS 이후 상자에서 IoU가 0.50 이상이면 위치가 겹친 것으로 세었다. IoU는 교집합 면적을 합집합 면적으로 나눈 값이다.

[예측 기록 분석](../results/phase10-rpl-v1/prior_detectors.csv)에서 위치가 겹친 장면은 108개, 큐브 클래스로도 겹친 장면은 40개였다. 점수 0.20까지 충족한 겹침 상자 37개는 모두 공 클래스 4였고 올바른 큐브 검출은 0개였다. 저신뢰와 오분류가 동시에 관측된다. 저장 전 제거된 예측과 학습 데이터 분포의 효과는 확인할 수 없다. 해당 장면을 새 학습이나 임계값 선정에 쓰지 않는다.

재현은 저장소 루트에서 `.venv/bin/python research/phase10_rpl_audit.py`로 한다. [기준 파일 해시](../results/phase10-rpl-v1/baseline.json) 및 [정책 전환 설계](phase10_rpl.md)를 함께 확인한다.
