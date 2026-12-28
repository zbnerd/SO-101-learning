# Phase 10.10 · 양쪽 위치 무작위 배치의 접촉과 안착 장애물 예측

[보고서](../../reports/phase10_perception.md) · [실험 조건](design.json) · [검증 중 확장](extension.json) · [동결 모델과 경계](freeze.json)

## 읽는 순서

- [scope.csv](scope.csv)는 9o와 10.9 작업 완료, 이번 미실행을 구분한다. [both.csv](both.csv)는 사후 대조용 시작 좌표다. 위치는 mm이고 정책에 주지 않는다.
- [train_draws.csv](train_draws.csv), [near_draws.csv](near_draws.csv), [val_draws.csv](val_draws.csv), [test_draws.csv](test_draws.csv)는 최초 접촉 검사와 재추첨 원장이다. accepted는 초기 접촉 없음, used는 사용 여부다. [datasets.csv](datasets.csv)에 자료와 추첨 해시, [probe.csv](probe.csv)에 거리 API 대조를 넣었다.
- [training.csv](training.csv)는 가중치 SHA-256과 초 단위 학습 비용, 역전파 없는 순전파 1회의 ms 지연을 기록한다. [curves.csv](curves.csv)는 모든 epoch, [curves.png](curves.png)는 선정 구조의 두 학습 시드 곡선이다.
- [val_pan.csv](val_pan.csv)와 [test_pan.csv](test_pan.csv)는 방향당 1행이다. contact와 gap_mm은 정답, center_box_mm은 관측 중심에서 어깨 상자까지의 최소 거리다. pan_ 접두 열은 규칙 판정 또는 신경망 점수다. [val_floor.csv](val_floor.csv)와 [test_floor.csv](test_floor.csv)는 배치별 빈 통, 장애물 순이다. changed는 잡음 추가 전 원본 픽셀 변화 수다. hole은 최대 미확인 거리, raised는 돌출점 개수다.
- [val_scores.csv](val_scores.csv)와 [test_scores.csv](test_scores.csv)에서 misses는 놓친 양성, false_stops는 거부한 음성이다. 접두어가 없으면 0.5 판정, val_ 접두어는 검증에서 동결한 점수 경계를 해당 분할에 적용한 결과다. offered는 판정상 허용 수이고 실제 명령은 0개다.
- [counterfactual.csv](counterfactual.csv)의 safely_reopened는 해당 정적 접촉이 없던 거부를 여는 수다. 다른 안전 요건을 통과했다는 뜻은 없다. [errors.png](errors.png)는 누락과 비접촉 거부를 비교한다.
- [visibility.csv](visibility.csv), [visibility.png](visibility.png), [missed_floor.csv](missed_floor.csv)는 원본과 격자·점군 입력의 동일성 및 누락을 분리한다. changed_rows는 점군에서 값이 달라진 행 수다. [inference.csv](inference.csv)는 검증 장면 재렌더링과 점군부터 단건 추론 지연이다.

## 다시 실행하기

저장소 루트의 기존 연구 가상환경을 쓴다. Python 3.12.14, NumPy 2.2.6, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch 2.8.0+cpu, MuJoCo 3.3.7, OpenCV 4.12.0, Matplotlib 3.11.2, EGL 및 Noto Sans CJK를 썼다. 로컬 `.venv/so101-assets`는 기존 `lerobot/so101-tabletop-mujoco` 스냅샷 `4684f500b94d07194f2c860314c4e27cb9349e8c`을 가리킨다. [초기화](../../research/phase109_collect.py)에서 [기존 자산 명세](../phase09-scene-check-v1/scene_check.json)의 XML·STL 해시를 확인한다. 전체 저장소의 9단계 장면과 10단계 입력 명세도 필요하다. 외부 서비스, 실기, 별도 인식 가중치는 사용하지 않는다.

재학습은 복제한 작업 트리와 빈 비공개 폴더에서 실행한다. 결과 표가 해당 트리 안에 다시 기록된다. 아래 순서는 검증 선택 전 최종 자료가 존재하지 않게 한다. 이전 동결본은 보존한다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
p=$(mktemp -d)
python research/phase110_probe.py "$p"
for split in train near val; do python research/phase110_data.py "$p" "$split"; done
for task in pan top dual; do
  for arch in cnn pointnet; do python research/phase110_learn.py "$p" "$task" "$arch"; done
done
for task in top dual; do python research/phase110_height.py "$p" "$task"; done
python research/phase110_score.py "$p" freeze
python research/phase110_data.py "$p" test
python research/phase110_score.py "$p" test
python research/phase110_audit.py
python research/phase110_scope.py
python research/phase110_smoke.py "$p"
python research/phase110_plot.py
python -m unittest discover -s tests -p 'test_phase110*.py' -v
```

원본 중간 자료와 16개 가중치는 `/workspace/scratch/p110`에 보관한다. 같은 실행에서 재개할 때는 기존 분할과 완료한 가중치의 해시를 먼저 대조한다. 저장된 것은 검증 최저 손실의 추론 가중치다. 옵티마이저 재개 상태는 저장하지 않아 훈련 도중 중단한 경우 해당 모델을 처음부터 다시 학습한다. Test 확인 후 설정을 변경한 모델은 새 평가군이 필요하다.

## 가중치에서 점수 읽기

비공개 가중치 묶음의 .pt 파일을 같은 디렉터리에 풀고 [추론 모듈](../../research/phase110_predict.py)의 `Shadow(가중치_폴더, 과제)`를 쓴다. 과제는 pan, top, dual이다. 고정한 두 가중치의 해시를 검사해 불러온다. npz 패킷에는 q(6개 HOME 관절, rad), top(보정한 전경 XYZ 미터, N×3), 안착은 goal(명령 XY, 2개), dual은 side(같은 좌표계, M×3)가 필요하다. 점은 영상 행 순서로 보낸다. [수집기](../../research/phase110_data.py)의 cloud와 [재현 예제](../../research/phase110_smoke.py)를 참고한다.

```bash
python research/phase110_predict.py /workspace/scratch/p110 dual packet.npz
```

출력은 겹침 점수 또는 방향별 접촉 점수와 간격이다. 제어기 연결은 없다. 점군 단위·카메라 보정·시각 정합을 사용자가 보장할 수 없는 경우 이 결과를 동작에 쓰면 안 된다.
