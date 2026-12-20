# Phase 9r-g · 실물 시연 4,367개로 BC와 ACT를 연속 학습하기

2026-12-20에 [비공개 v1](https://www.kaggle.com/code/geekdele/so101-bc-act-4367-offline/versions/1)을 코드만 저장했다. [Diffusion 1에폭 완료본](phase09_vault.md)은 보존한다. 이후 사용자가 [v2](https://www.kaggle.com/code/geekdele/so101-bc-act-4367-offline/versions/2)에 두 모델과 전체 학습 상태를 저장했다. [저장 기록](../results/phase09-pair-v1/pair.json)에서 실행 셀과 입력 목록이 v1과 동일함을 확인했다.

## 저장본 검증 결과

BC와 ACT가 각각 Step 0에서 9,793까지 한 번씩 학습했다. 두 모델과 기존 Diffusion 모두 시연별 사용표와 영상 정합 기록이 일치했다. 각 모델의 두 GPU는 1,235,450개와 1,230,493개 표본을 처리했다. 두 영상이 유효한 시연은 4,356개, 한 영상은 5개, 관절만 쓴 시연은 6개다. [검증 결과](../results/phase09-pair-v1/training.json)와 [블록별 손실](../results/phase09-pair-v1/training.csv)은 저장된 로그에서 복원했다.

| 모델 | 1에폭 손실 | 마지막 48블록 평균 | 모델 시작부터 최종 블록 저장 | 초당 프레임 | 입력 대기 비율 |
|---|---:|---:|---:|---:|---:|
| BC | 0.003759 | 0.003175 | 31분 25초 | 1,308.2 | 67.9~68.0% |
| ACT | 0.071865 | 0.061876 | 32분 53초 | 1,249.7 | 56.0~56.1% |
| Diffusion | 0.131364 | 0.118087 | 최종 192블록만 26분 17초 | 해당 구간 1,034.35 | [기존 기록](phase09_vault.md) |

![시점별 훈련 손실](../figures/phase09/pair/curves.png)

마지막 48블록은 411,789시점에 가중 평균했다. 처음 48블록의 BC 0.005364, ACT 0.105435보다 낮다. 97블록 이후 BC의 48블록 단위 평균은 0.003297, 0.003270, 0.003430, 0.003175였고 ACT는 0.064544, 0.060511, 0.064049, 0.061876이었다. 후반에는 등락이 있고 각 구간의 시연 구성이 다르다. 수렴이나 추가 학습 효과는 확정할 수 없다. Diffusion의 회색 영역은 이전 세션이며 [후반 기록](../results/phase09-pair-v1/diffusion_suffix.csv)만 그렸다. 세로축과 손실 정의는 각 그래프에서 다르다.

두 모델 합계 64분 18초는 작업자 초기화 전과 마지막 내보내기 시간을 제외한다. 이번 처리량에서 각각 1에폭을 추가할 경우의 시간 추정도 약 31분과 33분이다. Diffusion은 캐시 처리량을 전체에 적용하면 약 40분이다. 이 추정에는 새 세션의 입력 대기 변동이 반영되지 않는다. 추가 학습은 실행하지 않았다.

## 한 번 실행하고 저장하기

1. [Kaggle 편집 화면](https://www.kaggle.com/code/geekdele/so101-bc-act-4367-offline/edit)에서 T4 두 장과 입력 여섯 개를 확인한다. 첫 실행은 `REQUIRE_RESUME = ""` 그대로 **Run All**을 누른다. 세션 한도 설정은 두 모델 합계 9.5시간이다.
2. 목차 **BC · ACT 학습 진행률**에서 전체와 현재 모델의 진행률을 확인한다. BC가 100%일 때 전체는 50%다. 두 GPU가 BC를 함께 학습한 다음 ACT를 새로 초기화한다. 각 모델은 1에폭으로 고정했다.
3. 마지막에 `Verified BC + ACT`와 각 모델의 저장 확인, 9,793 Step, 2,465,943프레임을 확인한다. **Save Version → Quick Save → Advanced Settings → Save Output**을 선택하고 저장 버전에서 두 출력 폴더를 확인한 뒤 세션을 종료한다.

실행 파일은 `/home/rokey/Downloads/SO101_3316/04_SO101_BC_ACT_4367_Offline.ipynb`다. Kaggle에 이미 연결한 버전을 사용하면 파일을 따로 가져올 필요가 없다.

## 브라우저나 학습이 중단됐을 때

- 먼저 기존 세션에 다시 연결한다. Step이 늘고 있으면 그대로 둔다. 학습이 멈췄으면 출력 폴더를 확인하고 세션을 종료하기 전에 **Save Output**으로 저장한다. 자동 저장은 세션 디스크에만 이뤄진다. 서버 세션까지 소실되면 마지막으로 보존한 버전만 복원할 수 있다.
- 동일 세션의 작업 폴더는 자동 탐색한다. 새 세션에서는 마지막 저장 버전의 Output을 **Add Input**으로 추가한다. 첫 실행 셀에서 `REQUIRE_RESUME`을 반드시 복원할 모델로 지정하고 Run All을 누른다. BC 완료 후 ACT의 첫 저장 전까지는 `"bc"`, ACT 저장본이 생긴 뒤에는 `"act"`를 쓴다. ACT 복원에는 완료한 BC도 함께 연결한다.
- 블록마다 임시 파일을 쓴 뒤 교체한다. 두 번째 저장부터 직전 정상본도 유지한다. 읽을 수 없는 파일은 건너뛰고 호환되는 가장 높은 Step에서 이어간다. 설정·진행 위치가 모순되면 중단한다. 이미 완료한 모델은 갱신 없이 재검사한다. 저장 전에 중단된 블록은 다시 계산한다.

| 모델 | 출력 폴더 | 전체 학습 상태 | 직전본 | 통에 넣는 작업 추론용 |
|---|---|---|---|---|
| BC | `/kaggle/working/real_bc_offline/` | `real4367_bc_resume.pt` | `real4367_bc_previous.pt` | `real4367_bc_bin.pt` |
| ACT | `/kaggle/working/real_act_offline/` | `real4367_act_resume.pt` | `real4367_act_previous.pt` | `real4367_act_bin.pt` |

[저장 및 복원 코드](../research/phase09_pair_state.py)는 파라미터, AdamW, 일정한 학습률 스케줄러, GradScaler, 각 작업자의 Python·NumPy·Torch·CUDA 난수 상태, 에폭·Step·다음 블록, 사용량, 손실 이력, 정규화와 실행 설정을 보존한다. 1에폭 완료 시 추론용 파일에 해당 작업 임베딩을 첫 상태층 편향으로 합친다. `torch.load(path, map_location="cpu", weights_only=True)`로 읽은 `state_dict`와 `stats`를 함께 사용한다. 실물 단위는 [기존 변환](../research/phase09_adapt.py)의 `zero_stats`와 축별 보정값으로 검증한 뒤 MuJoCo에 적용한다.

## 연구 질문과 조건

소규모 실물 시연 34개에서 전체 시연으로 확대했을 때 손목 역회전과 잘못된 폐쇄가 줄어드는지 묻는다. 학습 업데이트 수도 달라지므로 시연 수만의 인과 효과는 별도 비교가 필요하다. 이전 Validation·Test도 학습에 포함한다. 손실 추세는 훈련 진단에만 쓰고 새 독립 배치로 일반화를 평가한다.

[원본](https://huggingface.co/datasets/5hadytru/so101_bench_real)의 리비전과 [오프라인 캐시](../results/phase09-vault-v1/benchmark.json)를 유지한다. Repair 01 v2와 Part 02~06 v2의 타임라인 및 289블록만 마운트한다. [입력 공급기](../research/phase09_pair_feed.py)는 압축 블록과 복원한 픽셀의 해시를 사용 시점에 대조한다. 두 개의 메모리 매핑 버퍼, 다음 블록 선행 읽기, 고정 호스트 메모리와 별도 전송 스트림을 사용한다. 외부 다운로드와 MP4 디코딩은 수행하지 않는다.

- 모델당 30 Hz의 2,465,943시점을 한 번씩 처리한다. [Diffusion v2](../results/phase09-vault-v1/offline.json)와 동일하게 두 영상 2,460,174시점, 한 영상 2,757시점, 관절만 3,012시점이 기준이다. 두 작업자의 방문 횟수 합이 각 시점마다 정확히 1인지 검사한다.
- [모델](../research/phase09_real_models.py)은 현재 6축과 과거 8시점 대비 차이 48개를 표준화하고 지시 임베딩을 더한다. 두 RGB 영상은 배치 B에 대해 B×2×3×96×128이며 255로 나누고 평균 0.5, 표준편차 0.25로 정규화한다. 누락된 카메라의 특징은 마스크한다. 목표는 현재 관절값에서 각 행동 명령까지의 변위를 축별 명령 표준편차로 나눈 값이다.
- [학습기](../research/phase09_pair_train.py)에서 BC는 상태와 두 CNN 특징을 합친 192차원으로 한 시점의 6축을 예측하고 평균제곱오차를 최소화한다. ACT는 CVAE 없이 4헤드 Transformer로 8×6개를 예측한다. 각 시작점에서 에피소드 경계 안의 유효한 명령들만 평균절대오차에 반영한다. 손실 정의가 달라 모델 순위에 쓰지 않는다.
- 시드 43, PyTorch DDP, FP16, 전역 배치 최대 256, 카드당 최대 128, AdamW 가중치 감쇠 0.0001, 기울기 노름 상한 1이다. 학습률은 기존 설정을 따라 BC 0.001, ACT 0.0005다. 홀수 배치도 전체 샘플 수로 가중한다.
- [진행 화면](../research/phase09_pair_progress.py)은 tqdm으로 현재 속도와 ETA를 갱신하고 축별 손실, 카드별 처리량·입력 대기·GPU 시간, 사용률·메모리, 마지막 저장 시각을 표시한다. Diffusion 재개 구간 1,034.35 frame/s를 그대로 적용한 단순 추정은 합계 약 79.5분이다. 실측은 앞의 저장본 검증 결과에 기록했다.

## 보관 검증과 재현

[생성기](../research/phase09_pair_notebook.py)는 아래 명령으로 노트북과 입력 메타데이터를 만든다. 기존 v1에 다시 제출할 필요는 없다.

```bash
python3 research/phase09_pair_notebook.py /tmp/so101-bc-act-4367
.venv/bin/python -m unittest discover -s tests -p 'test_phase09_pair.py' -v
```

등록 시 `kaggle kernels push --no-run --accelerator NvidiaTeslaT4`를 사용했다. 원격 v1을 다시 받아 셀과 입력 목록을 대조했다. [소프트웨어 검사 6개](../tests/test_phase09_pair.py)에서 내장 모듈, 버퍼 재사용, 쓰기 중단, 데이터 위치, 손상본 모의 복원과 모델 전환 표시를 확인했다. 실제 GPU 복원은 남아 있다.

저장 후 각 출력 폴더의 `verified.json`, `progress.json`, `coverage.csv`, `alignment.json`, `blocks.jsonl`, `rank0.jsonl`, `rank1.jsonl`, `gpu.jsonl`을 확인한다. 실제 가중치는 Kaggle에 둔다. 로컬의 두 버전별 폴더에는 해당 지표와 원격 출력 상대 경로를 한 줄씩 적은 `files.txt`를 둔다. [검사기](../research/phase09_pair_audit.py)를 실행하면 세 모델의 사용량·정합 일치 여부를 검사하고 BC·ACT의 손실 곡선과 표를 만든다.

```bash
.venv/bin/python research/phase09_pair_audit.py "$PAIR_METRICS" "$SAVED_VERSION" "$DIFFUSION_V2_METRICS" "$REPORT_DIR"
```

전체 저장본과 그래프를 확인한 명령은 아래와 같다. `PAIR_ROOT`는 `job`, `saved`, `out2`가 있는 상위 폴더로, 앞의 두 폴더에는 제출본과 저장된 노트북 소스를 둔다.

```bash
.venv/bin/python research/phase09_pair_training.py "$PAIR_ROOT" "$DIFFUSION_V2_METRICS" 2
```

## 검증 이후의 평가

- [세 모델의 실제 저장과 재로딩](phase09_pair_eval.md)을 확인했다. 같은 전문가 시점에서 관절별 명령 RMSE·MAE, 손목 회전 방향, 그리퍼 개폐와 오폐쇄, 속도·가속도·저크, 시퀀스 오차, 추론 지연, RGB·관절 이력 의존도를 비교한다. 기존 소규모 실물·합성·전이 모델과 고전 FSM을 대조한다.
- 개발 안전 검증을 통과하면 집게만, 하강과 폐쇄, 접근부터 인양, 전체 6축 순으로 따로 평가한다. 기존 범위·큐브·통·양쪽 위치 무작위화 각 30개에 같은 초기 상태와 30초, Strict와 독립 감독기를 적용한다. 11·23·37·53·71은 별도 회귀군이며 예약 시드 3101000~3101099는 쓰지 않는다. 출발 보류도 분모에 두고 인식·파지·인양·운반·안착·HOME, 충돌·낙하·미끄러짐과 안전 정지를 구분한다.
- [Ubuntu Viewer](../research/phase09_pair_viewer.py)는 `trials.csv`와 `replay.zip`이 있는 폴더를 읽는다. `.venv/bin/python research/phase09_pair_viewer.py "$RECORDINGS"`로 저장 궤적을 연다. Z로 정책, A/S로 시드, Y/N으로 성공·실패를 바꾼다. Space는 재생, G/L/V/P/H는 구간 이동이다. 기존 [grid_a 80건](../results/phase09-adapt-v1/grid_a_trials.csv)의 [실제 기록](../figures/phase09/adapt/grid_a_replay.zip)으로 마지막 자세를 검사했다. 새 모델의 [개발 판정과 재생 방법](phase09_pair_eval.md)을 따로 기록했다.

[결정 기록](../DECISIONS.md)과 [검증 범위](../GAP_ANALYSIS.md)에 따라 추가 에폭과 미세조정은 보류한다.
