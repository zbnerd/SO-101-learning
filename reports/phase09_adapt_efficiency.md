# 9r-e · 합성 시연 수와 갱신 예산

> 후속 기록 · 사용자 저장본 [adapt-progress v2와 개발·독립 제어 비교](phase09_adapt_grid.md)에서 40개 학습의 기록과 체크포인트를 확인했다. 아래 준비 및 미실행 상태는 v1 당시 기록이다.

[5개 시연 학습과 집게축 인계](phase09_adapt.md) · [검증 기반 선택](../research/phase09_adapt_design.py) · [고정한 후보](../research/phase09_adapt_selection.py) · [비공개 CPU v2](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/2)

## 질문 두 가지

1. 실물 영상 인코더로 시작하면 제한된 갱신 횟수에 합성 전문가의 다음 명령을 더 정확히 맞출까?
2. 실제 안착·HOME 성공률 목표를 달성하는 데 필요한 합성 시연 수가 줄어들까?

두 질문의 평가 단위가 다르다. 첫 질문의 단위는 검증 시연 속 관찰 시점이다. 두 번째 질문은 물체를 직접 조작하는 전체 에피소드가 단위다. 초기화와 혼합의 효과가 한 가지 결과에 섞이는 문제는 먼저 별도의 폐루프 대조로 다뤘다.

## 추가 폐루프 대조

개발 6배치에서 합성 신규 Diffusion과 실물 초기화 후 혼합 Diffusion의 차이가 컸다. 이에 [사후 2×2 대조](../research/phase09_adapt_factor.py)에서 기존 v1 두 조건을 그대로 두고 다음 조건을 추가했다.

- **실물 사전학습만** 적용한 뒤 합성 미세조정. 5개 시연의 합성 관측을 16행씩 48번 사용했다.
- **혼합만** 적용한 무작위 초기화. 위와 동일한 합성 768행에 실물 384행을 더했다. 합성과 실물의 각 출처 안에서만 표준화와 시연 경계 처리를 수행했다.

두 조건은 무작위 초기화 여부만 다른 경우 $\epsilon$과 노이즈 시점 표본까지 같게 만들었다. 실물 쪽의 난수는 별도의 상태에서 만들어 합성 쪽의 이후 잡음이 달라지지 않도록 했다. 무작위 초기화 대 실물 가중치 비교의 단위는 동일한 5개 시연과 한 개 학습 시드다. 총 갱신 횟수와 합성 노출 횟수는 같지만 혼합 학습의 연산량과 총 관측 수는 더 크다. 원래의 고전 집게 기준도 같은 6개 장면에서 다시 실행해 회귀 여부를 점검했다.

| Diffusion 초기화 | 미세조정 배치 | 검증 6축 RMSE ° | 폐쇄 F1 | 안착·HOME | Wilson 95% |
|---|---|---:|---:|---:|---:|
| 무작위 | 합성만 | .6301 | .050 | 0/6 | 0~39.0% |
| 무작위 | 합성+실물 | .6151 | .073 | 0/6 | 0~39.0% |
| 실물 | 합성만 | .2300 | .110 | 4/6 | 30.0~90.3% |
| 실물 | 합성+실물 | .2480 | .138 | 5/6 | 43.6~97.0% |

실물 가중치로 초기화한 뒤 합성만 사용해도 같은 장면에서 4건을 더 완료했다. 여기에 실물 시연을 섞어 추가로 얻은 성공은 한 건이다. 무작위 초기화에서는 혼합만으로 여섯 건 중 하나도 완료하지 못했다. 따라서 이 시드에서는 실물 가중치로 시작한 상태와 가장 큰 차이가 연관됐다. 영상 인코더, 집게의 출력 바이어스, 동작 분포 중 어느 부분이 주효했는지는 분리하지 못했다.

시드 3301004에서는 실물 초기화 후 합성만 쓰면 폐쇄 지속 검증에서 `unstable`로 끝났다. 혼합형은 인양과 안착을 통과했다. 3301003은 두 방식 모두 `plan_forecast_lower_link`로 멈췄다. 혼합형에서 6축 RMSE가 .018° 커졌음에도 실제 완료가 한 건 늘었다. 개발 장면을 공유한 여섯 건과 학습 시드 한 개의 결과라서 독립적인 재현이 필요하다. 양측 대응 정확 검정에서 합성 단독 학습의 초기화 효과는 $p=0.125$, 실물 초기화에서 혼합 효과는 $p=1$이다. 6건에서 유의성을 얻기 어려워 시연의 사후 진단 근거로만 쓴다.

## 중첩 표본과 대조

[9n의 고정 접두 분할](../research/phase09_scale.py)에서 원형 통과 사각 통을 섞어 교대 배정한 100개의 처음 5·10·17·30·50·100개를 썼다. 17개는 [9p Goal BC](phase09_goal.md)의 별도 Train 집합과 다르다. [접두 표본 전처리](../research/phase09_adapt_prefix.py)는 그 크기까지의 관절 상태·이력·행동과 두 카메라 RGB의 평균·표준편차를 다시 계산한다. 각 시연 시작 전 이력은 시작 관절로 채우며 시연 간에 이력을 연결하지 않는다.

CPU pilot에서 추가 데이터와 동결층 수가 결과를 바꾸는 교란을 줄이기 위해 ① 실물 전체 초기화 ② 영상 분기 초기화 ③ 상태 분기 초기화 중 전 계층을 같은 예산으로 학습한 결과만 비교했다. 계열별 검증 폐쇄 F1 최대, 동률이면 거짓 폐쇄율 최소, 다시 동률이면 집게 RMSE 최소를 적용했다. BC는 비전 전이, ACT와 Diffusion은 전체 초기화가 선정됐다. 그중 BC 비전 전이가 F1 0.260으로 가장 높아 표본 규모 실험은 이 후보를 우선했다. 실물 가중치 전체에 영상·관절 분기와 출력층이 함께 있으므로 영상 분기 전이의 효과와 혼동하지 않는다.

[CPU 규모 진단](../research/phase09_adapt_efficiency.py)은 6개 크기 × 초기화 2종 × 학습 시드 43·47·53으로 구성했다. 각 실행마다 에피소드당 한 관측 이상을 먼저 배정하고 남은 관측은 합성 프레임 전체에서 복원 추출하여 순서를 섞는다. 동일 시드와 크기의 두 초기화에서 순서까지 동일하다. 합성 노출량은 48회 × 16행이다. 100개 시연의 모든 프레임을 모델 학습에 넣지 않는다. 따라서 표본 수가 늘수록 한 시연에서 평균적으로 보게 되는 프레임 수가 줄어든다.

검증의 691개 시점에서 6축 RMSE·MAE와 폐쇄 F1·거짓 폐쇄율을 집계한다. 이 중 4개마다 한 시점은 예측 명령과 정답 명령을 각각 빈 팔의 FK에 넣어 패드 중심 오차와 손목 회전 오차 $\arccos((\mathrm{tr}(R_1^\top R_2)-1)/2)$를 계산한다. 좌표 단위는 mm, 회전은 °다. 실제 제어 추종 오차와 별개의 값이다. 3개 시드 평균의 불확실성은 $t_{0.975,2}s/\sqrt{3}$를 제시한다. 초기화와 샘플링만 달리한 세 번의 시도라서 장면 일반화 신뢰구간으로 해석하지 않는다.

[민감도](../research/phase09_adapt_probe.py)는 검증 시점을 48프레임마다 하나씩 사용하고 경계 프레임을 제거한다. 첫 학습 시드·5개 접두 집합에서 두 BC와 위 Diffusion 추가 두 조건을 본다. 영상만 검게 하거나 과거 변위만 제거했을 때 집게축 명령 차이의 RMS와 폐쇄 판정 변화를 비교한다. 이 검사는 무작위 장면에서 물체가 없을 때의 거짓 폐쇄율을 알려주지 않는다.

![초기화와 혼합 학습을 바꾼 집게 명령 및 입력 대조](../figures/phase09/adapt/factor.png)

추가 시험의 [18회 물리 기록](../results/phase09-adapt-v1/factor_trials.csv)을 [30 Hz 재생본](../figures/phase09/adapt/factor_replay.zip)과 대조했다. 무작위 초기화 두 조건은 양쪽 접촉부터 0/6이었다. 실물 초기화 두 조건은 양쪽 접촉 6/6, 인양 유지 5/6과 6/6, Strict 3/6과 4/6이었다. 여섯 장면의 고전 집게 재실행은 5/6, Strict 4/6이었고 이전 v1과 명령, 관절각, 큐브 자세 및 FSM 상태 배열까지 같았다. [인계 명령](../results/phase09-adapt-v1/factor_steps.csv) 600개도 재생본의 시점과 일치했다. 추가 18회에서 오접근, 비의도적 충돌, 낙하 및 후퇴 재접촉은 각각 0건이다. [집계](../results/phase09-adapt-v1/factor_rollup.csv)와 [대응 변화](../results/phase09-adapt-v1/factor_changes.csv)는 같은 시드를 재사용했으므로 독립 표본 수를 늘리지 않는다.

[입력 대조의 Diffusion](../results/phase09-adapt-v1/factor_probe.csv)에서 실물 초기화·합성 학습 조건은 검증 230시점 중 전문가 폐쇄 13건을 정상 입력에서 6건 맞혔다. 검은 영상과 이력 제거에서는 각각 0건이었다. 정상 입력에서도 나머지 217건 중 85건을 폐쇄로 잘못 분류했다. [BC 영상 전이](../results/phase09-adapt-v1/prefix_probe.csv)에서는 5/13이 1/13과 0/13으로 감소했다. 검은 영상에서 BC의 거짓 폐쇄가 110건에서 9건으로 줄었지만 폐쇄 자체가 115건에서 10건으로 감소했다. 입력을 바꾸면 동작이 변한다는 증거다. 검은 화면은 훈련 분포 밖이라 대상의 위치를 파악한다는 근거로는 부족하다.

## BC 시연 수별 검증

![시연 수별 관절 명령, 집게 사건과 FK 오차의 세 학습 시드 평균 및 표준편차](../figures/phase09/adapt/efficiency.png)

| 시연 | 신규 RMSE ° | 비전 전이 RMSE ° | 대응 차이 95% CI ° | 개선 시드 | 폐쇄 F1 신규 → 전이 | 거짓 폐쇄율 신규 → 전이 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | .4365 | .4391 | −.066~+.071 | 1/3 | .125 → .121 | .421 → .429 |
| 10 | .4333 | .4602 | −.064~+.117 | 1/3 | .132 → .149 | .249 → .205 |
| 17 | .3650 | .3703 | −.103~+.114 | 2/3 | .201 → .188 | .243 → .222 |
| 30 | .4047 | .3975 | −.054~+.039 | 2/3 | .090 → .091 | .354 → .317 |
| 50 | .4665 | .3652 | −.259~+.056 | 3/3 | .125 → .138 | .345 → .457 |
| 100 | .3988 | .3413 | −.319~+.204 | 2/3 | .157 → .196 | .357 → .247 |

차이는 시드마다 비전 전이에서 무작위 초기화 성적을 빼고 평균했다. 5·10·17개에서는 평균 RMSE가 올라갔다. 시연 5개에서 처음 관측한 개선도 미니배치 추출 방식을 바꾸고 시드를 확장하자 평균적으로 사라졌다. 50개에서는 세 시드 모두 RMSE가 낮아졌지만 거짓 폐쇄율은 11.2%p 증가했다. 100개에서는 6축 오차가 평균 14.4% 감소했다. 집게축 오차만 보면 .1755°에서 .1750°로 비슷했다. [시드별 차이의 구간](../results/phase09-adapt-v1/paired.csv)은 6개 크기 모두 0을 포함한다. 예측치가 일부 좋아진 현상과 합성 시연 수를 실제로 줄일 수 있는지는 별도 문제다.

[크기별 원시 기록](../results/phase09-adapt-v1/prefix.csv)과 [평균·표준편차](../results/phase09-adapt-v1/estimates.csv)에서 시연 100개 조건의 6축 MAE는 .2267°에서 .2005°, 패드 FK 위치 오차는 2.333 mm에서 1.807 mm, 자세 오차는 .723°에서 .667°였다. 36개 모델 각각 173시점의 FK 표본 중 관절 한계 이탈은 0건이었다. 이 표본으로 관절 속도나 실행 시의 안전성을 검증할 수 없다. [36회 실행의 전체 시간](../results/phase09-adapt-v1/prefix.json)은 634.9초였다. [1,728회 갱신](../results/phase09-adapt-v1/loss.csv)을 포함한 학습 구간 합계는 291.5초다. 나머지 비용에 입력 정합 검사와 검증 추론, FK 및 모델 저장 등이 포함된다. 이 수치는 10h 검증을 함께 담은 노트북 전체 실행 시간과 다르다.

## GPU 확장 실험의 조건

**실행 대기** · [비공개 T4 × 2 편집 화면](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-gpu/edit) · [코드 저장본 v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-gpu/versions/1)

2026-12-19 07:47~07:53 KST에 새 노트북 생성이 HTTP 429로 거절됐다. 중복 생성을 확인하고 대기한 뒤 08:30에 `kaggle kernels push -p /tmp/soadapt/gpu --accelerator NvidiaTeslaT4 --no-run`으로 저장했다. 업로드 전 원본과 회수한 125개 셀이 일치했고 비공개·인터넷 차단·GPU 유형을 확인했다. 이 버전의 COMPLETE 표시는 노트북 변환 종료다. 출력 파일 0개이고 학습 로그가 없다. 할당 잔여 시간은 CLI에서 검증할 수 없었다.

사용자가 잔여 시간과 활성 세션을 확인한 뒤 Draft의 **Run All**로 실행한다. 정상 종료 시 `Verified checkpoints 40`이 나온다. **Save Version → Quick Save → Advanced Settings → Save Output**으로 `/kaggle/working/adapt_gpu.json`, `progress.json`, 모델별 `*.pt` 및 `*_curve.json`을 포함해 저장한다. 사용자 저장본의 버전·출력 검증과 후속 CPU 시험은 미실행이다.

[GPU 학습 코드](../research/phase09_adapt_gpu.py)는 T4 두 장과 분산 프로세스 두 개를 확인하고 DDP로 합성 128행을 64행씩 나눈다. 같은 무작위 순열을 겹치지 않게 읽는다. 한 번의 학습에서 800회 갱신, 102,400행을 사용해 Train 접두 집합의 모든 관측을 최소 한 번 읽는다. 표본이 작으면 반복 횟수가 많아져 과적합 가능성이 있다. 100번마다 별도의 Train 및 Validation RMSE를 보존하고 마지막에는 13개 Validation의 11,053개 관측을 평가한다. 모델 40개는 BC 6크기 × 2초기화 × 3시드와 ACT·Diffusion 각 17개 × 2초기화 × 1시드다. Rank별 행 수와 peak MiB, 최종 가중치 일치 및 저장본 재로딩을 검사한다.

[9n의 T4 두 장](../results/phase09-scale-v1/training.json)에서 6회 학습 루프 합계 약 2,288초 동안 약 538만 행을 처리했다. 같은 처리율을 가정하면 409.6만 행은 약 29분이다. 40회 모델 초기화·시연 읽기·저장 비용을 고려한 예상은 35~60분이며 이번 실행에서 직접 측정한 시간이 아니다. CPU의 48회 결과와 800회 GPU 결과를 같은 갱신 예산에서 얻은 결과로 비교하지 않는다.

합성 시연 절감률은 동일 권한·예산의 독립 평가에서 사전 고정한 작업 성공률 $\tau$에 도달한 최소 시연 수 $N(\tau)$로 정의한다. 두 초기화가 모두 달성해야 $100(1-N_{\mathrm{pre}}/N_{\mathrm{scratch}})$를 계산한다. 5개 시연의 좁은 배치 여섯 건에서 얻은 인계 성적만 가지고 절감률을 계산할 수 없다. 500·1,000개 확대나 다중 물체 전문가 시연 전이는 채택하지 않았다.

## GPU 출력 저장 뒤의 개발 시험 계획

[GPU 영수증 검사](../research/phase09_adapt_eligibility.py)는 40개 조건의 중복·누락, 시연 수별 분할 해시와 중첩, 시드·작업자별 노출량, T4 두 장의 각 작업량과 최종 가중치 일치를 점검한다. [별도 CPU 실행기](../research/phase09_adapt_dose.py)는 그 뒤 모델의 SHA-256을 확인하고 아래 조건만 좁은 범위 개발 배치 3302000~3302005에서 검사하도록 준비했다. 아직 물리 시험을 실행한 조건은 아니다.

- 학습 시드 43을 사전에 고정한다. BC 여섯 시연 수와 ACT·Diffusion 각 17개에서 초기화 두 종류씩 16개 정책의 집게축을 비교한다. 학습 시드 47·53은 오프라인 분산 분석에만 사용한다.
- BC의 두 초기화 각각에 대해 검증 F1 최댓값, 동률이면 거짓 폐쇄율, 집게 RMSE, 시연 수가 작은 순으로 시연 규모 한 개를 고른다. 이 두 모델의 권한을 하강만, 폐쇄 6축만, 하강과 폐쇄 6축 모두로 추가 분리한다. 하강만 학습한 조건은 도달한 실제 관절 상태에서 기존 안전검사를 거친 고전 집게 계획으로 이어진다. ARM 5축 고전 제어와 집게 1축 인계는 기존 조건 그대로다.
- 같은 6개 초기 배치에서 고전 기준 하나와 위 22개 조건을 함께 평가할 계획이다. 30초 제한, 시간 초과, 미위임과 위임 직후 차단, 인양·안착·HOME, 위험 접촉과 복구를 따로 기록한다. 총 138회는 예정 수다. 안전사고가 관측된 조건을 독립 평가에 넣지 않는다.
- 개발 단계에서는 대응되는 실제 궤적을 확인한다. 이후 승인된 두 초기화가 같은 분포와 평가 규칙에서 독립 성공률 80%에 도달하는 최소 시연 수를 비교하도록 제안한다. 6개 개발 배치에서의 성공 여부로 합성 시연 절감률을 판정하지 않는다.

## 재현과 결과 보존

프로젝트 루트는 `/home/rokey/SO101-Robot-Learning/`이다. [비공개 v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/1)과 [비공개 v2](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/2)의 `/kaggle/working`에 학습 결과와 600 Hz 원본이 남는다. 집게 명령과 사건 대조에는 30 Hz 압축본을 쓴다. 체크포인트와 원본 영상은 회수 대상에서 제외한다. [실행 지문](../results/phase09-adapt-v1/runs.json), [기록 대조](../research/phase09_adapt_archive.py), [진단 그래프 코드](../research/phase09_adapt_report.py), [자동 검사](../tests/test_phase09_adapt.py)를 함께 확인한다.

v2는 새 비공개 노트북 생성 시 HTTP 429를 받아 전이 연구의 기존 v1을 남기고 같은 연구 노트북에 추가했다. [생성기](../research/phase10_notebook.py)에서 `imitation`을 선택하면 9r의 2×2 대조와 표본 규모 비교 뒤 10h 대조군을 실행한다. 10h에서 동결한 전이 후보는 **v1**의 `diffusion_mix.pt`다. v2의 진단 결과로 독립 평가 후보를 바꾸지 않았다. 아래는 보존본 회수와 분석 재현용이다. 10h의 시험용 코드가 이후 바뀌었으므로 셀 지문 대조에는 Kaggle 보존본과 배포된 실행 지문을 쓴다. 제출 직후에는 당시 생성본도 함께 대조했다.

```bash
cd /home/rokey/SO101-Robot-Learning
T=$(mktemp -d)
K=geekdele/so101-phase09-adapt-pilot/2
mkdir -p "$T/efficiencyout"
kaggle kernels pull "$K" -m -p "$T/efficiencysrc"
kaggle kernels files "$K" --page-size 180 > "$T/efficiencyout/files.txt"
kaggle kernels output "$K" -p "$T/efficiencyout" --file-pattern '^(prefix[.]csv|loss[.]csv|prefix[.]json|factor_trials[.]csv|factor_steps[.]csv|factor_events[.]csv|factor[.]json|factor_curve[.]csv|factor_probe[.]csv|prefix_probe[.]csv|factor_replay[.]zip)$'
.venv/bin/python research/phase09_adapt_archive.py "$T" efficiency
.venv/bin/python research/phase09_adapt_report.py
.venv/bin/python tests/test_phase09_adapt.py
```

## 2026-12-19 · Table of contents에서 학습 진행률 확인

- [기존 40개 조건 Draft](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-gpu/edit)의 세션과 출력은 그대로 둔다. 이미 시작한 학습에 새 출력 셀이 자동으로 붙지는 않는다.
- [진행률을 추가한 40개 조건용 v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-progress/versions/1)은 비공개 `--no-run` 저장본이다. 원래 학습과 중복 실행하지 않는다. 다음에 학습할 때 [편집 화면](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-progress/edit)에서 Table of contents → **학습 진행률**로 이동한다. 목차 이동 자체는 학습을 시작하지 않는다.
- [진행률 출력](../research/phase09_adapt_progress.py)은 노트북 프로세스에서 `tqdm.format_meter`와 IPython의 같은 출력 영역을 사용한다. 두 작업자 중 rank 0 하나만 이벤트를 전달한다. 위쪽은 검증한 체크포인트 수, 아래쪽은 현재 모델의 800회 갱신 중 완료한 횟수다. 20회마다 경과 시간과 예상 잔여 시간을 갱신하고 100회마다 Loss, 검증 표본의 관절 목표 RMSE와 폐쇄 F1을 제시한다. 초기에는 추정할 속도가 없어 `?`가 보일 수 있다. 모델마다 계산량이 달라 전체 예상 시간은 바뀐다.
- [학습 코드](../research/phase09_adapt_gpu.py)는 두 작업자의 처리량과 최종 파라미터 일치를 확인하고 검증 전체를 채점한 뒤 가중치를 저장한다. 저장한 가중치를 다시 읽고 파라미터 일치 및 `progress.json` 기록을 마친 뒤 모델 수를 올린다. 마지막 완료 문구와 실제 출력 파일을 모두 확인한다. 기존 CLI의 저장 버전 상태와 사용자의 실시간 Draft 진행률은 구분한다.

### 단일 GPU 제출 검증

사용자의 일회 실행 요청에 따라 [별도 비공개 T4 × 2 실행](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-check/versions/1) 한 건을 제출했다. 40개 조건에서 Diffusion의 초기화 시드는 43이다. [별도 시드 47](../research/phase09_adapt_design.py)을 골라 기존 실행과 겹치지 않게 했다. 같은 17개 합성 시연과 같은 순서의 배치에서 무작위 초기화와 실물 가중치 전체 미세조정을 비교한다. 입력·전처리·목표·DDP 갱신 수는 고정한다. 한 시드의 검증 지표이며 폐루프 조작 시험과 구분한다.

두 노트북의 저장본이 각각 제출한 127개 셀과 일치했다. 비공개, 인터넷 차단, T4 설정과 입력 노트북 목록을 대조했다. [생성기](../research/phase09_adapt_notebook.py)는 기존 9p 양식에서 `gpu-progress` 및 `gpu-check`로 두 종류를 생성한다. [표시 테스트](../tests/test_phase09_adapt_progress.py)는 두 조건의 분리, 목차와 실행 셀의 순서, 800회 갱신과 저장 검증 완료의 구분, 모델 교체 및 오류 전달을 확인한다.

### GPU 확인 결과

2026-12-19 13:08 KST에 제출했다. 로그 끝까지 258.18초, 학습 코드 안에서 전체 자료 준비와 두 조건의 검증을 마치기까지 208.38초가 걸렸다. 실행 전 할당 잔여 시간은 43.02시간, 직후 42.95시간이었다. 계정 단위의 반올림 값이다. PyTorch 2.11.0+cu130에서 두 프로세스 모두 Tesla T4를 보고했다. 각 모델에서 한 장당 51,200행(800 × 64)을 처리했고 작업자별 최대 할당 메모리는 무작위 초기화 7,503.5 MiB, 전체 미세조정 7,505.0 MiB였다. 각 모델의 두 최종 파라미터 벡터가 같았고 저장본 재로딩 검사 후 `Verified checkpoints 2`가 출력됐다.

|초기화|모델별 학습·검증 초|RMSE(°)|MAE(°)|집게 RMSE(°)|폐쇄 F1|거짓 폐쇄율|
|---|---:|---:|---:|---:|---:|---:|
|무작위|53.13|0.2101|0.1136|0.2265|0.0792|21.19%|
|실물 Diffusion 29 epoch 가중치에서 시작|52.43|0.1108|0.0584|0.1057|0.4438|4.99%|

17개 Train 시연 14,566개 관측을 반복 표본화했다. 두 조건 모두 별도 Validation 13개 시연의 11,053개 시점에서 최종 6축 오차를 측정했다. 관절 RMSE 상대 감소율은 `1 − 0.110797 / 0.210089`로 47.3%다. 거짓 폐쇄율은 정답 비폐쇄 10,468개에서 각각 2,218개와 522개다. 폐쇄 여부는 연속된 시점의 전문가 직전 명령과 비교해 집게 목표가 0.001 rad 이상 감소했는지로 정했다. 한 시드의 오프라인 결과로 시연 절감이나 파지 성공을 확정할 수 없다. 40개 조건의 모델 선정 및 후속 제어 권한에는 반영하지 않는다.

![초기화에 따른 관절 오차](../figures/phase09/adapt/gpu_pair.png)

그래프는 100회마다 계산한 Train 표본과 Validation 16프레임 간격 표본이다. 표의 최종 채점은 전체 Validation을 사용한다. CLI 로그는 실행 중의 IPython 화면 갱신을 보여주지 않았다. 목차·소스와 Jupyter의 단일 출력 갱신은 확인했다. Kaggle 웹 화면의 실시간 표시는 직접 확인하지 못했다.

**재현과 보존.** 원격 v1의 `/kaggle/working/`에 `adapt_pair.json`, `progress.json`, `diffusion_{scratch,full}_17_47.pt`와 각각의 `_curve.json`이 있다. 아래 명령은 가중치를 내려받거나 재학습하지 않고 [저장본 대조](../research/phase09_adapt_pair_report.py)를 수행한다.

```bash
cd /home/rokey/SO101-Robot-Learning
T=$(mktemp -d)
K=geekdele/so101-phase09-adapt-check/1
kaggle kernels pull "$K" -m -p "$T/checksrc"
kaggle kernels files "$K" --page-size 100 > "$T/kfiles"
kaggle kernels output "$K" -p "$T/saved" --file-pattern '^(adapt_pair[.]json|progress[.]json|diffusion_(full|scratch)_17_47_curve[.]json)$'
.venv/bin/python research/phase09_adapt_pair_report.py "$T"
```

[검증 수치 및 저장 지문](../results/phase09-adapt-v1/gpu_pair.json) · [학습 곡선 수치](../results/phase09-adapt-v1/gpu_pair_curve.csv) · [업데이트 순서 및 추가 시드](../research/phase09_adapt_design.py) · [노트북 생성기](../research/phase09_adapt_notebook.py)
