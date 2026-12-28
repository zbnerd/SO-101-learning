# Phase 10.10 · 카메라와 관절 이력으로 경로를 만들 수 있는가

[연구 보고서](../../reports/phase10_action.md) · [실행 환경](environment.json) · [판정](../../DECISIONS.md)

## 자료와 실행 순서

실행 위치는 Cloud CPU의 `/workspace/SO-101-learning`, 비공개 작업 경로는 `/workspace/scratch/phys110`이다. 다시 실행할 때는 결과를 보존하기 위해 별도 복제 트리와 새 작업 디렉터리를 사용한다. 네트워크 접속과 실기 제어는 재현 명령에 없다. 이번에 사용자가 허용한 Kaggle 작업은 기존 전처리 자료 읽기였다. 원본 영상, 시점별 관절·센서, 가중치, 비공개 HTML과 접근 정보는 저장소에 넣지 않았다.

1. 실물 원본은 SO-101 Bench의 [기존 전처리](../../reports/phase09_vault.md)다. `cache/0/phase01/episode_split.json`은 `geekdele/so101-phase01-pca/1`에서, `cache/1/rgb4367`은 `geekdele/so101-cache-cpu-4367-repair-01/2`에서, `cache/2`부터 `cache/6`의 같은 하위 디렉터리는 `geekdele/so101-cache-cpu-4367-part-02/2`부터 `part-06/2`에서 읽었다. 각각 카메라 색인 1개가 있고 첫 묶음에는 timeline.npz도 있다. [색인 해시](../phase09-vault-v1/contract.json), [분할과 입력 규격](real_input.json), [기본 25블록](rgb_blocks.json), [추가 6블록](transfer_blocks.json)의 SHA-256과 일치해야 한다. 각 블록은 part 번호에 해당하는 색인 옆에 둔다. 모든 블록을 받을 필요는 없다.
2. 별도의 MuJoCo 평가에는 EGL과 `.venv/so101-assets` 아래 [기존 XML과 STL](../phase09-scene-check-v1/scene_check.json)이 필요하다. 기존 `weights/depth.joblib`은 비공개 로컬 사본을 재사용했다. [regions.json](../phase09-multi-v1/regions.json)과 [locations.csv](../phase09-multi-v1/locations.csv)를 포함해 [기준 해시](lock.json)를 검사한다. 이 검출기는 다시 학습하지 않았다.
3. 아래는 저장소 루트 기준이다. scikit-learn 1.6.1 호환 경로를 이 환경에서만 별도로 지정했다. 전처리에서 블록이 빠지거나 체크포인트 지문이 다르면 진행을 중단한다. 검산용 CSV·그림은 이 디렉터리에, 압축 원본과 가중치는 비공개 루트에 생긴다.

```bash
source .venv/bin/activate
p=/workspace/scratch/phys110
export PYTHONPATH="/workspace/scratch/loop110/compat:$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase110_clips.py "$p"
python research/phase110_rgbpath.py "$p"
python research/phase110_camera_check.py "$p"
python research/phase110_transfer.py "$p" index
python research/phase110_transfer.py "$p" run
python research/phase110_action_plot.py real
python research/phase110_preview.py "$p" /workspace/SO101_Action_Viewer.html
```

실물 모델은 [체크포인트 목록](rgb_checkpoints.csv)에 있는 8개다. 예를 들어 `$p/rgb_100_110.pt`와 `$p/rgb_100_2110.pt`를 [추론 코드](../../research/phase110_infer.py)의 `run(Path(p), q, rgb, manifest)`에 사용한다. manifest는 이 디렉터리의 rgb_checkpoints.csv 경로다. 100은 이번 표본 231시연을 모두 쓴 모델이다. 비공개 `/workspace/SO101_Action_Models.zip`을 푼 폴더에서는 `python phase110_infer.py observations.npz predictions.npz`로 동일한 두 모델을 읽는다. q는 과거부터 현재까지 [B,6,6], rgb는 동시점의 상단·손목 [B,2,96,128,3] 또는 축소된 [B,2,3,24,32]다. 출력 predicted는 [B,30,6]이다. 원래 단위로 정합한 데이터만 사용한다.

```bash
for split in train val
do
  python research/phase110_explore.py "$p" "$split" --mode allocate
  python research/phase110_explore.py "$p" "$split"
  python research/phase110_labels.py "$p" "$split"
done
python research/phase110_value.py "$p"
python research/phase110_explore.py "$p" test --mode allocate
python research/phase110_evaluate.py "$p"
python research/phase110_task_score.py "$p"
python research/phase110_action_plot.py sim
python -m unittest discover -s tests -p 'test_phase110_action.py' -v
make test
```

- 기존 물리 실행의 검산만 할 때는 task_score부터 실행한다. 평가 실행 시 [모델 동결본](freeze.json)의 코드·라벨·가중치와 [실험 사양](lock.json)이 일치해야 한다. `Predictor(Path(p))`는 `value_mlp_100_{110,2110,4110}.pt`의 확률을 평균한다. 같은 분할의 완료 원본이 있으면 재사용하므로 새 모델을 평가할 때는 원본 경로를 분리한다.
- pilot은 형상 처리 수정 전 기록이다. [옛 사양](pilot_protocol.json)과 같은 소스는 비공개 루트의 pilot 아래에 보관했다. 학습·평가에는 들어가지 않으며 위 명령은 pilot을 덮어쓰지 않는다. 추가 연결 점검용 2회도 본 평가에서 제외했다.

## 원장 읽기

- [실물 시연별 사용 여부](real_episodes.csv) · [분할·설정](rgb_design.json) · [학습 곡선](rgb_learning.csv) · [지연](rgb_cpu.csv). val은 선택, held는 같은 지시의 별도 Validation, probe는 다른 지시 1건이다. Test 437시연은 보호했다. [구간 집계](rgb_metrics.csv), [시연 단위](rgb_episodes.csv), [시간별](rgb_horizon.csv), [축별](rgb_axes.csv) 오차와 [짝지은 차이](rgb_pair_effect.csv)를 구분한다. [추가 지시별](transfer_episodes.csv) 결과와 [집계](transfer_effect.csv)는 모델 선택 후에 얻었다.
- pilot, train, val, test의 draws는 초기 추첨 기록이다. slot은 순번, retry는 재추첨 횟수, XY는 m다. train과 val의 rollouts에는 후보 부족으로 수집만 끝낸 screen_only도 있다. choices에 적힌 실제 두 행동의 결과만 학습·선정에 쓴다. [반복별 Brier 오차](value_history.csv)와 [점수 비교](value_metrics.csv)에서 upper는 두 후보 중 하나라도 성공한 장면 수다.
- [물리 원본별 요약](physical.csv)의 한 행은 한 실행이다. steps는 600 Hz 표본 수, frames는 30 Hz 제어 수, sim_s는 가상 시간, total_s는 저장을 포함한 개별 경과 시간이다. [정책별 대응](policies.csv)에서 source는 결과를 가져온 실제 실행이다. 모형의 후보 선택은 고정된 두 행동을 실행한 결과에서 선택하며 별도 실행 수에 더하지 않는다. 선택지가 없는 경우 rule 이력을 공유한다.
- [대응표](paired.csv), [요약](summary.csv), [손익](changes.csv), [중단 사유](stops.csv), [관측·판정 기록](events.csv), [예측 확률](probabilities.csv), [생성 명령 검증](paths.csv), [원장 해시](audit.json)를 함께 본다. recovered가 최종 성공이다. 빈 접촉 판정은 해당 단계 기록이 없다는 뜻이다. summary의 *_recorded는 값이 실제로 기입된 행 수다. distinct는 새 각도가 두 원래 각도와 모두 다른 경우, confirmed는 명령 해시와 600 Hz 제어값을 대조한 경우다. 성공해도 두 후보 중 하나가 이미 성공했다면 새롭게 가능한 장면 수에는 더하지 않는다.

## 같은 양쪽 무작위 장면에서 실물 모델을 직접 검사하기

사용자가 요청한 9o D와의 대조에 [기존 단위 변환](../../research/phase09_trajectory.py)을 적용했다. `$p/lerobot_calibration.py`는 [SO-101 Bench 고정 소스](https://raw.githubusercontent.com/5hadytru/so101_bench/470e09e2b66658049e1248378f20ce39bd134ad6/source/so101_bench/so101_bench/utils/lerobot_calibration.py)다. [사양](direct_protocol.json)에 적힌 SHA-256으로 검증한다. 이 분기의 절차는 시뮬레이션 후보 고정 후 추가했으며 기존 선택과 학습에 사용하지 않았다.

```bash
python research/phase110_direct.py "$p"
python research/phase110_smoothness.py "$p"
python research/phase110_compare.py
python research/phase110_action_plot.py comparison
```

[출발 검사](direct.csv)는 동일 초기 상태 지문에서 관절 전용과 실물 RGB 모델을 대조한다. 출발 거부는 완료 0, 승인은 후속 실행 전까지 미상이다. 전부 거부된 이번 실행에서는 독립 물리 실행 72회에 이 60개 제안 검사를 더하지 않는다. [내부 차분](smoothness.csv)은 맨 앞·끝 패딩을 빼고 계산했다. [동일 분모 비교](comparison.csv)의 complete는 9o 일반 완료, strict는 이번 실험에서 최종 성공으로 인정한 횟수다. strict_rate의 Wilson 구간은 개별 비율 기준이다. historical은 과거 기록이며 retrospective는 사후 상한이다. 과거 4개 조건은 [9o 원장](../phase09-range-v1/rates.csv)에서 읽었다.
