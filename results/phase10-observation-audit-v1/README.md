# Phase 10.9 · 관측 거부 원장과 초기 배치 검사

[연구 결과와 23건 표](../../reports/phase10_observation_audit.md) · [이전 배치 원장](../phase10-clearance-v1/paired.csv) · [결정](../../DECISIONS.md)

## 먼저 볼 수치

| 파일 | 설명 |
|---|---|
| [failures.csv](failures.csv) | 23개 시드별 원래 실패 상태와 원인, 근거가 된 카메라와 시점, 기준·측정·정답 차이 |
| [attempts.csv](attempts.csv) | 시점 쌍 5개씩 5장면, 통 재확인 7개씩 2장면. 실제 확인한 39회의 결정과 값 |
| [summary.csv](summary.csv) | 기존 60장면씩 전체, 초기 접촉 제외, 방위각 근사 통과 가능 분모별 집계 |
| [errors.csv](errors.csv) · [strips.csv](strips.csv) | block으로 맞춘 618프레임의 수평 오차와 1·3·5픽셀 너비의 가림 검사 |
| [matches.csv](matches.csv) | 실제로 서로 다른 카메라 위치에서 블록과 통의 종류와 상태가 맞고 블록 전면 확인을 얻은 21장면의 최대 3차원 위치 차이 |
| [overview.png](overview.png) · [anchor.png](anchor.png) | 거부 규칙별 빈도와 6161012의 초기·추가 관측 위치 |
| [draws.csv](draws.csv) · [generator.json](generator.json) | 120개 배치의 지문 재현, 12번의 재추첨, 시뮬레이션 기본값과 최종 예약 구간 |

part의 dev와 test는 원본 분할 이름이다. test는 이미 살펴본 6211 진단 장면이다. summary의 observation은 OBSERVE·SELECT_TARGET·REOBSERVE 단계에서 멈춘 행 수다. all과 valid에서는 출발 전 어깨·사각지대 거부도 이 단계에 들어간다. 보고서의 23건은 passable만 집계한다. other는 접근 계획 뒤의 미완료다.

failures의 camera는 표에 인용한 상단 검출 번호, gate_camera는 직접 판정에 쓴 원본 카메라 번호 또는 목록이다. best_px와 expected_px는 가장 높은 블록 노출 비율을 보인 하나의 프레임에서 센 값이다. total은 반복 프레임을 포함한다. pair_views는 동시 식별에 성공한 서로 다른 카메라 Y 위치의 수이고 시점 쌍 승인 수와 다르다. 중심 오차가 비어 있으면 대응 검출이 없었다. 마스크가 겹치지만 잘못 분류된 경우는 그 검출의 오차다. p는 최상위 분류 점수이며 블록일 확률과 구분한다.

## 원본 대조와 통합 실행

- [eyeprobe v1](eyeprobe/run.json)은 [고정 입력](eyeprobe/inputs.json)의 원본 블록을 읽기만 했다. [frames.csv](eyeprobe/frames.csv)에서 seed와 camera를 함께 키로 쓴다. b와 d는 실제 블록과 통의 분할에 가장 잘 겹친 검출이다. x·y·z는 추정 중심, tx·ty·tz는 정답 중심, err는 XY 거리, high1·3·5는 기준 영상에서 해당 크기로 마스크를 확장했을 때 50 mm를 넘는 픽셀 수다. 거리·높이·카메라 Y 오프셋은 mm다. [rim.csv](eyeprobe/rim.csv)는 통의 가장 큰 연결 영역과 외곽 피팅을 재계산한 값이다. 기각된 피팅은 정책에 적용되지 않았다. [association.csv](eyeprobe/association.csv)는 전면 상면 중심과 재검출 중심의 차이, [front.csv](eyeprobe/front.csv)는 추정 중심과 정답 중심에서 각각 집계한 전면 경고다.
- [sim v1](sim/run.json)은 MuJoCo 전용 기본 실행 3건이다. [시드와 설정](sim/fixtures.json), [작업 결과](sim/trials.csv), [시작 접촉](sim/draws.csv), [600 Hz 측정](sim/audit.csv), [관측과 필요 거리](sim/sensing.csv), [상태 전이](sim/stages.csv), [접근과 운반 후보](sim/options.csv), [복귀](sim/returns.csv), [원본 블록 해시](sim/receipts.csv), [입력](sim/mounts.json), [소스와 라이브러리 버전](sim/setup.json)을 보존했다. Python 3.13.18, NumPy 2.1.3, SciPy 1.16.3, PyTorch 2.11.0 CPU, MuJoCo 3.3.7이다. 비공개 CPU의 수치 출력은 /kaggle/working/, 블록은 /kaggle/working/all-stock-normal/blocks/에 있다.

## 재현

저장소 루트에서 기존 가상환경을 사용한다. 다음 명령은 비공개 센서를 받지 않고 보존한 수치와 소스의 일치 여부를 검증한다.

```bash
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/research:$PWD/scripts:$PWD" MPLBACKEND=Agg
python research/phase109_eyeset.py
python research/phase109_eyescore.py
python research/phase109_eyeplot.py
python -m unittest discover -s tests -p test_phase109_eyeaudit.py
```

MuJoCo 자산이 .venv/so101-assets에 있으면 아래 첫 명령으로 실제 초기 접촉과 기본 거리 검사를 다시 할 수 있다. 뒤의 두 명령은 비공개 CPU에서 사용한 실행 파일만 재생성한다. 제출하거나 모델을 학습하지 않는다. 같은 버전의 비공개 원본과 실행 환경에 접근할 수 있어야 센서 원본 대조와 물리 실행을 반복할 수 있다.

```bash
python research/phase109_simcheck.py ../scratch/eyes-check
python research/phase109_book.py ../scratch/rebuild-eyeprobe eyeprobe
python research/phase109_book.py ../scratch/rebuild-sim sim 6241000 3
```

새 무작위 시뮬레이션에는 [sim](../../research/phase109_sim.py)을 쓴다. 시작값은 6241000 이상의 1000 단위 진단 시드, 개수는 1~200이다. 짝수를 2씩 증가시키고 여분은 같은 구간의 +400부터 사용한다. 6291·6292는 최종용으로 차단했다. 과거 실험 묶음은 기존 배치와 기본 거리를 보존한다.
