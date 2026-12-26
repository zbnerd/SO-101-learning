# Phase 10.9 결과와 재현

[연구 보고서](../../reports/phase10_multipath.md) · [실행과 지표 해시](runs.json) · [원본 입력 해시](kaggle/mounts.json) · [결정](../../DECISIONS.md)

이 실행은 사용자 지정 비공개 Kaggle Notebook Output에 대한 한시적 접근을 사용했다. 가중치, 원본 블록, 센서와 고주파 물리 스트림을 Git에 포함하지 않는다. 이전 결과를 덮어쓰지 않도록 신규 실행은 별도 작업 사본과 빈 출력 폴더를 사용한다. 아래 명령은 저장소 루트에서 실행한다.

## 저장된 수치 검산

```bash
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
.venv/bin/python research/phase109_audit.py
.venv/bin/python research/phase109_audit.py --choices results/phase10-multipath-v1/choices.csv
.venv/bin/python -m unittest discover -s tests -p 'test_phase109.py' -v
make test PYTHON=.venv/bin/python
```

- [기존 집계](old/audit.json), [기존 행동표](old/matrix.csv), [기존 Train 선택](frozen.json), [전수 대조 Train 선택](frozen_all.json)과 [전수 대조 결과](archive_control.json)를 구분한다. 첨부 검산 스크립트와 동일한 계산을 [phase109_audit.py](../../research/phase109_audit.py)에 보존했다.
- [수집 지문](collection.json), [순열 검증](pilot.csv), [원장](choices.csv), [행동표](matrix.csv), [짝별 추가·손실](comparison.csv), [오차와 판정](audit.json), [그림](observation.png). 동일 키는 (seed, action)이다. [기존 실행 해시](kaggle/archive.csv), [카메라와 실행 수](kaggle/verified.json), [원본 계획 재생](kaggle/reobserved.csv), [대조 집계](kaggle/reobserved.json), [새 최종 자세 채점](kaggle/endpoints.csv), [기존 경유점 오차](kaggle/knots.csv)를 연결했다.
- [장면별 거부 분류](carry.csv), [최종 진단](carry_diagnosis.csv), [블록 대조](kaggle/proof.json), [원래 오프셋](kaggle/offsets.csv), [재생성 검사](kaggle/diagnosis.csv), [정밀 거리](kaggle/tight.csv), [여유 그림](clearance.png). 원래 rank는 2차 탐색에서 다시 0부터 시작한다. 최종 원장은 2차 후보에 6을 더하며 key의 second_ 접두어로 구별한다. 진단의 sim_s는 실제 검사 시각, min_s는 가상 경로상의 시각이다. [초기 근사 진단](carry_offsets.csv)은 원본이 연결되기 전에 수행한 민감도 분석으로 판정 근거에서 제외했다.
- [허용 보정 경로](train_valid.csv), [실패](train_failed.csv), [장면별 제안과 명령](scenes/), [전체 후보](proposals.csv), [실제 선택](selections.csv), [안전 경로 종류](transport.csv), [비용과 성적](methods.csv), [실측 통과점](kaggle/replica.csv), [그림](paths.png). 제안의 residual_mm, servo_mm는 원래 요구 거리 차감 후의 최솟값이다. q30은 계획 명령이며 미승인 경로도 있다. 검증기 없이 재생하지 않는다.
- [9n 원장 집계](nine.csv), [짝별 이력](nine_paired.csv), [전문가 재생](kaggle/expert.csv), [입력 교란](kaggle/inputs.csv), [민감도](sensitivity.csv), [개발 실행](kaggle/schedules.csv), [첫 이탈](schedules.csv), [프레임 증거](kaggle/onset.csv). 과거 원장은 처음 10프레임 이후 간격 표본이므로 집게 기준 통과 시각을 최초 기록 프레임으로 해석한다. 미발행 및 중단 이후 값은 비워 두었다.

## 물리 실행과 입력

이전 자료는 17c4a4b의 results/phase10-spatial-v1, phase09-multi-v1, phase09-scale-v1, phase09-pair-v1, phase09-scene-check-v1을 읽었다. CPU 실행은 Python 3.12.14, MuJoCo 3.3.7, NumPy 2.2.6, SciPy 1.18.1과 EGL을 사용했다. sim_assets 디렉터리에 기존 scene_check.json에 명시한 XML과 STL이 필요하다. 저장 결과 검산에는 로봇과 Kaggle 인증이 필요하지 않다.

```bash
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LP_NUM_THREADS=1
work=/workspace/scratch
out=results/phase10-multipath-v1
.venv/bin/python research/phase109_collect.py "$work/collect109" --assets "$PWD/.venv/so101-assets"
.venv/bin/python research/phase109_paths.py -1
for i in 0 1 2; do .venv/bin/python research/phase109_paths.py "$i"; done
```

[수집기](../../research/phase109_collect.py)는 별도 pilot/full 체크포인트를 사용한다. [지그](../../research/phase109_fixture.py)와 [장애물 경로](../../research/phase109_paths.py)의 −1은 시드 5910002의 보정 실험이다. 0·1·2는 5911000에서 분기한 6개 개발 장면의 작업 번호다. [초기 근사](../../research/phase109_carry.py)는 원본이 없던 시점의 별도 기록이다. 오프라인 가상 관절 경로는 실제 명령으로 보내지 않았다.

## 비공개 CPU에서 사용한 Notebook

[빌더](../../research/phase109_book.py)의 버전이 명시된 kernel_sources와 SHA-256을 모두 확인한다. 카메라는 phase09-region-test v1의 depth.joblib, regions.json, locations.csv가 같은 디렉터리에 있어야 한다. zo-proof v1 블록, zo-bank v1 센서와 turn 파일, phase09-scale-gpu v2의 scale_gpu.json 및 100개 시연 모델 세 개를 읽는다. MuJoCo는 scene-check v1의 오프라인 wheel과 보정 자산을 사용한다. 경유점 비교에만 zo-fit v1의 spatial.pt를 추가했다. 공개, 인터넷, 가속기와 학습은 모두 껐다.

| 실행 | 코드 | 회수 자료 |
|---|---|---|
| [evidence v1](https://www.kaggle.com/code/geekdele/so101-phase109-evidence/versions/1) | [원본 검증](../../research/phase109_evidence.py) | mounts.json, archive.csv, verified.json, proof.json, offsets.csv |
| [reobserve v1](https://www.kaggle.com/code/geekdele/so101-phase109-reobserve/versions/1) | [기존 계획 재생](../../research/phase109_reobserve.py) | reobserved.csv, reobserved.json |
| [endpoint v1](https://www.kaggle.com/code/geekdele/so101-phase109-endpoint/versions/1) | [새 최종 자세](../../research/phase109_endpoint.py) | endpoints.csv |
| [refusals v2](https://www.kaggle.com/code/geekdele/so101-phase109-refusals/versions/2) | [검사 계측](../../research/phase109_refusals.py) | diagnosis.csv |
| [distance v1](https://www.kaggle.com/code/geekdele/so101-phase109-distance/versions/1) | [거리 하한](../../research/phase109_distance.py) | tight.csv |
| [knots v1](https://www.kaggle.com/code/geekdele/so101-phase109-knots/versions/1) | [잔차 비교](../../research/phase109_knots.py) | knots.csv |
| [policies v1](https://www.kaggle.com/code/geekdele/so101-phase109-policies/versions/1) | [동결 정책](../../research/phase109_policies.py) | expert.csv, inputs.csv, schedules.csv, onset.csv |
| [replica v1](https://www.kaggle.com/code/geekdele/so101-phase109-replica/versions/1) | [실측 통과 방향](../../research/phase109_replica.py) | replica.csv |

작업별로 빌드한 별도 Notebook을 실행했다. 아래 예는 빌드와 기존 버전의 선택적 회수 절차다. 재실행하면 기존 버전을 보존하고 새 실행 ID를 쓴다. 비공개 입력과 실행 권한은 별도이며 현재의 환경 지침을 따른다.

```bash
job=endpoint
.venv/bin/python research/phase109_book.py "$work/$job" "$job" "$work/collect109"
id=geekdele/so101-phase109-$job
kaggle kernels status "$id"
kaggle kernels files "$id/1"
kaggle kernels output "$id/1" -p "$work/endpoint-v1" --file-pattern '^endpoints.csv$'
```

빌드된 endpoint에는 새 모의실험의 렌더 자세가 들어 있어 비공개 영역에만 둔다. 메타데이터와 제출 코드는 kaggle kernels pull -m으로 대조했고, Kaggle 내부에서 입력을 검증한 후 표에 기재한 지표만 kaggle/ 아래에 복사했다. 아래는 원본 실행 중간물이 있는 경우의 순서다. 기존 원장과 다른 디렉터리에서 진행한다.

```bash
.venv/bin/python research/phase109_score.py "$work/collect109"
.venv/bin/python research/phase109_score.py lock
.venv/bin/python research/phase109_score.py
.venv/bin/python research/phase109_metrics.py
.venv/bin/python research/phase109_figures.py
.venv/bin/python research/phase109_receipts.py "$work"
```

[결합 검산](../../research/phase109_score.py) · [비용·진단 집계](../../research/phase109_metrics.py) · [시각화](../../research/phase109_figures.py) · [제출본과 지표 검증](../../research/phase109_receipts.py) · [후속 후보 예산 인터페이스](../../research/phase109_budget.py) · [테스트](../../tests/test_phase109.py)
