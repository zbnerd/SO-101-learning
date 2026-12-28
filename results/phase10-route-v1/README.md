# Phase 10.9 · 단일 회귀와 조건부 Diffusion 경로 비교

[연구 보고서](../../reports/phase10_route.md) · [이전 운반 지그](../phase10-multipath-v1/README.md) · [학습 전 관측 검증](../phase10-mono-v1/README.md) · [결정](../../DECISIONS.md)

## 재현 순서

저장소 루트에서 아래 명령을 쓴다. MuJoCo 3.3.7, [기존 지그와 메시](../phase09-scene-check-v1/scene_check.json), CPU용 PyTorch 및 기존 프로젝트 패키지가 필요하다. 경로 학습과 지그는 기존 클라우드 CPU에서 수행했다. 교사용 원장 재생성은 첫 번째 묶음이다. 두 번째 묶음은 모델을 새로 학습하므로 기존 로컬 가중치를 따로 보존한 뒤 사용한다. 수치 원장만 검산할 때는 마지막 묶음만 쓴다.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_routebank.py freeze
for part in '' clear; do
    for i in 0 1 2 3; do
        python research/phase109_routebank.py "$i" "$part" &
    done
    wait
done
python research/phase109_routebank.py combine
```

```bash
python research/phase109_routefit.py
for policy in classic learned; do
    for i in 0 1 2 3; do
        python research/phase109_routerun.py "$i" "$policy" &
    done
    wait
done
python research/phase109_routescore.py
```

```bash
python -m unittest discover -s tests -p 'test_phase109_route.py'
python research/phase109_routeplot.py
```

## 자료와 해석

| 원장 | 내용 |
|---|---|
| [scenes.json](scenes.json) | 배정 125개. parent가 같은 시작 상태는 같은 분할에만 있다. wall은 명목 x좌표, 폭, 높이(m)이며 실제 물리 엔진의 숨긴 흔들림은 입력에서 제외한다. |
| [teachers.csv](teachers.csv) | 113장면 × 6개. variant 0은 고정 좌·우·상단, 1은 경유점에 변화를 준 경우다. valid가 1인 경로만 지도학습에 사용한다. 교사는 승인된 경로이며 물리적 완료를 가정하지 않는다. |
| [fit.json](fit.json) · [학습 곡선](loss.csv) · [그림](learning.png) | 환경과 알고리즘, 시드, 가중치 SHA-256, 모델별 파라미터 수와 학습 구간 시간, 100회마다 기록한 정규화 손실이다. |
| [validation.csv](validation.csv) · [rmse.csv](rmse.csv) · [centers.json](centers.json) | 검증용 13장면의 시드별 경유점 오차와 평균, 훈련 전용 k-means의 세 중심이다. closest_rad는 각 교사에서 가장 가까운 후보의 5축 RMSE를 장면별로 평균했다. average_rad는 모든 후보와의 평균이다. |
| [candidates.csv](candidates.csv) | 개발용 12장면의 540개 경로 슬롯. 미제안과 거부, 안전 검사, 서보 검산, 실행, 중복과 미실행 이유 및 안착과 복귀 상태다. |
| [decisions.csv](decisions.csv) · [metrics.csv](metrics.csv) | 범위별 선택과 실제 완료. full은 전체 검사, k는 후보 개수 상한, ms는 기록한 경과 시간으로 재구성한 검사 예산이다. method별 허용 후보의 운반 시간, 경로 길이, 이름 순서로 사전 선택한다. |
| [summary.json](summary.json) · [완료 그림](completion.png) · [후보 수 비교](budget.png) · [벽 통과 위치](crossings.png) | 실행 수와 종료 사유, 후보별 상한 및 실제로 선택한 경로의 작업 성공이다. |

f0~5는 측정한 시작 6축, f6~10은 공통 목표 5축, f11~12는 측정한 통 중심, f13은 장애물 존재, f14~16은 명목 x좌표와 폭 및 높이다. q0~4는 중간 관절(rad)이다. 결과 열의 seconds는 계획상 운반 시간, length는 TCP 길이(m), ms는 후보 검사 시간, gen_ms는 묶음별 생성 시간으로 한 번만 더한다. 좌우 평균 방식의 총비용에는 선행 좌·우 검사도 포함한다. physical_ms는 물리 실행의 실제 경과 시간이다. measured_x, measured_z는 운반 중 벽 중심의 y좌표에 가장 근접한 시점의 TCP 위치(m)다. start는 원래 상태·제어·목표 해시이고 command는 30 Hz 명령의 해시다. duplicate는 동일 명령 실행을 공유한 경우다. unrun이 있는 후보는 실제 성패 미상이다. 앞선 동일 방법에서 이미 엄격한 성공을 확인했고 어떤 예산에서도 선택되지 않은 경우다. 제어기 비교 점수는 사전 선택한 한 개만 사용한다.

## 가중치

가중치는 저장소에 커밋하지 않는다. 로컬 위치는 `/workspace/SO-101-learning/results/local/phase109-route/`이다. 단일 회귀는 `mse-109.pt`, 방향 조건부 회귀는 `directional-109.pt`, Diffusion은 `diffusion-109.pt`다. 209와 309 시드도 같은 규칙이다. [로드 함수](../../research/phase109_routefit.py)는 정규화 통계와 파라미터를 CPU에 읽는다. 저장소 루트에서 위 환경을 설정하면 `from phase109_routefit import load` 후 `load('diffusion',109)`로 읽을 수 있다. 이 모델은 고정 지그의 경유점만 제안하며 독립적인 제어 권한이 없다.
