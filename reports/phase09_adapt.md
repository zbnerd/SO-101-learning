# 9r-c·d · 실물 학습이 시뮬레이션 집게 제어에 도움이 되는가

[출처와 기본 검증](phase09_source_audit.md) · [단위 및 입력 대조](phase09_domain_probe.md) · [시연 수별 비교](phase09_adapt_efficiency.md) · [비공개 CPU pilot](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-pilot/versions/1)

## 가설과 정보 경계

실물 시연으로 초기화한 정책이 적은 합성 시연에서 폐쇄 동작의 시작과 크기를 더 정확히 예측하는지 검토했다. 실제 제어 권한은 카메라로 위치를 정렬한 뒤의 집게 한 축으로 제한했다. 검증 영상에서의 예측과 30초 이내 안착·HOME은 따로 채점했다. 새 시험의 대상은 주황색 큐브와 빈 통 한 개다.

- 원본 `5hadytru/so101_bench_real`, 표본 `geekdele/so101-bench-real-sample`은 관절 4,367개 시연·2,465,943프레임이다. 분할은 3,493·437·437개다. 이 중 영상 정합은 34·5·4개다. [full-video](https://www.kaggle.com/code/geekdele/so101-phase09-full-video) Train 23,289쌍만 혼합 학습에 사용할 수 있다. 관절만 있는 나머지 에피소드를 영상 모델의 추가 시연으로 세지 않는다.
- 동결 가중치는 [9r-a 원본 지문](../results/phase09-source-audit-v1/lineage.csv)과 [이번 실행](../results/phase09-adapt-v1/pilot.json)에서 비교한다. 실물 BC `video_bc_best.pt` epoch 8, ACT `no_cvae_43.pt` epoch 14, Diffusion `epoch_29.pt` epoch 29다. ACT는 7단계에서 추출한 파일이며 43은 학습 시드다. [합성 시연 100개 학습본](phase09_scale.md)은 장기 학습 참고 대조다. 고정된 9n Train 순서의 처음 5개와 별도 검증 13개를 사용했다. 검증 시연 11,053시점 중 매 16번째인 691시점에서 점수를 냈다. 검증 세트를 여러 번 활용했으므로 독립 Test 결론을 내릴 수 없다.
- [단위 보정](../research/phase09_trajectory.py)은 축별로 $q=s p+b$다. 5개 팔 관절과 집게는 눈금 범위가 다르다. 실물 모델의 상태 평균은 $s\mu+b$, 변위 평균과 표준편차는 각각 $s\mu_\Delta$와 $s\sigma$로 바꾼다. 집게 개구각은 관절각이다. 패드 사이 간격 mm와 구분한다. 카메라 보정과 실물 영점 오차는 추가 측정이 필요하다. 9r-b에서 개방·폐쇄별 지연이 달라 전체 프레임에 일괄 시차를 추가하지 않았다.
- 입력은 $[q_t,q_t-q_{t-1},\dots,q_t-q_{t-8}]$의 [B,54], 상단·손목 RGB [B,2,96,128,3]이다. 영상은 채널 우선 [B,2,3,96,128]로 바꾸고 255로 나눈다. 출처별 Train 통계로 상태와 RGB를 각각 표준화한다. 합성 명령은 30Hz 간격의 마지막 600Hz 명령이며, 모델의 차분 출력을 현재 관절에 더한다. 실물 시연의 실제 서보 보간은 미상이다.
- [기존 모델](../research/phase09_models.py)에서 BC는 6축 차분의 표준화 MSE를 줄인다. ACT는 8개 목표의 유효 구간 L1, Diffusion은 8개 명령 묶음의 유효 구간 잡음 MSE를 줄인다. 시연 경계 뒤는 손실에서 마스킹한다. ACT·Diffusion 모두 첫 명령만 사용한다. Diffusion의 대응 시점 초기 잡음은 시드 803으로 고정했다. 목적함수가 달라 모형 간 손실 크기로 우열을 판단하지 않는다.

[분포 대조](../results/phase09-domain-probe-v1/distribution.csv)에서 실물 검증과 합성 간 1차 Wasserstein 거리는 집게 명령 자체에서 26.61°, 명령과 현재 각도 차이에서 1.30°였다. 그래서 절대각을 바로 회귀할 때보다 출처 간 분포가 덜 벌어지는 차분을 선택했다. [시차](../results/phase09-domain-probe-v1/lag_minima.csv)는 실물 전체에서 전 축 3프레임, 합성 전체에서 팔 1프레임·집게 3프레임이다. 이 통계만으로 물리 지연을 동등하게 맞출 수는 없다. 합성의 주황색 큐브 28 mm와 실물의 다양한 형상·크기, 합성 128×96과 실물 원본 640×480, 실물 카메라의 미확인 외부 자세도 남은 차이다.

## 5개 시연, 48회 갱신

[CPU 학습](../research/phase09_adapt.py)에서 시드 43, AdamW, 가중치 감쇠 $10^{-4}$, 기울기 노름 상한 1을 썼다. 학습률은 기존 BC 0.001, ACT·Diffusion 0.0005를 유지했다. 모델당 16행씩 같은 48번의 합성 미니배치를 뽑았다. 총 노출량은 768행이며 복원 추출이라 고유 관측 수는 더 적다. 전 프레임 반복 학습은 GPU 연구 범위다. 모든 모델에서 키와 텐서 크기를 비교한 뒤 정합된 계층만 적용했다.

| 조건 | 가중치 초기화와 갱신 |
|---|---|
| zero | 기존 실물 모델의 입력과 출력을 축별 보정한 동결 추론 |
| scratch | 무작위 초기화 후 합성 학습 |
| full | 실물 가중치 전체를 읽고 합성에서 전 계층 갱신 |
| head | 실물 가중치에서 BC head, ACT out, Diffusion out만 갱신 |
| vision | 실물 영상 인코더만 복사하고 전 계층 갱신. ACT는 공간 위치 임베딩 포함 |
| mix | 실물 초기화, 합성 16행과 실물 8행의 손실을 2대 1로 합산. 실물 384행 추가 노출 |
| state | 실물 영상 정책의 관절 상태 분기만 복사하고 전체 갱신 |
| sim100 | 9n의 100개 합성 시연으로 학습한 기존 모델 |

직전 전문가 명령보다 0.001 rad 이상 감소한 경우를 폐쇄로 채점한다. 직전 명령은 정답 비교에만 쓴다. 시연 시작을 제외한 표본은 양성 35건, 음성 654건이다. $F_1=2TP/(2TP+FP+FN)$, 거짓 폐쇄율은 $FP/(FP+TN)$이다. [원시 집계](../results/phase09-adapt-v1/pilot.csv)에는 RMSE·MAE, TP·FP·TN·FN, 추론 비용과 복사한 텐서 수가 있다. [갱신별 손실](../results/phase09-adapt-v1/curve.csv)도 보존했다.

![5개 시연의 초기 학습과 검증](../figures/phase09/adapt/pilot.png)

**학습 전 실물 BC는 비폐쇄 시점 654건 중 653건에서 집게를 닫으려 했다.** 합성 100개 모델은 10건이다. 실물 ACT는 640건, 실물 Diffusion은 324건이었다. 이 결과는 앞선 시연 분포 차이와 일치한다. 사전학습으로 얻는 효과는 갱신 후의 대응 비교로 살펴야 한다.

| 모델 | 합성 신규 F1 | 전 계층 미세조정 F1 | 실물 비전 전이 F1 | head F1 | 혼합 F1 | 상태 전이 F1 |
|---|---:|---:|---:|---:|---:|---:|
| BC | .157 | .166 | .260 | .267 | .221 | .233 |
| ACT | .083 | .205 | .080 | .206 | .128 | .124 |
| Diffusion | .050 | .110 | .058 | .050 | .138 | .049 |

BC 비전 전이는 합성 신규보다 6축 RMSE가 0.3555°에서 0.3401°로 4.3% 낮았다. ACT 전체 미세조정은 1.7333°에서 1.1876°로 31.5%, Diffusion 전체 미세조정은 0.6301°에서 0.2300°로 63.5% 낮아졌다. 한 개 초기화 시드에서 얻은 결과다. BC·ACT에서 head의 폐쇄 F1이 조금 높았지만 전체 명령 RMSE는 각각 0.8697°, 2.2929°로 악화됐다. 이력과 영상에 대한 민감도도 [동결 모델 진단](phase09_domain_probe.md)과 이번 학습본을 구분해야 한다.

![모델별 폐쇄 결정의 혼동행렬](../figures/phase09/adapt/confusion.png)

집게 인계에 사용한 여섯 조건의 비용을 비교했다. 첫 8회와 마지막 8회의 손실은 해당 합성 미니배치 손실 평균이다. 혼합 모형의 전체 목적식에는 실물 쪽 손실도 추가된다.

| 모델 | 합성 손실 처음 → 마지막 | 학습 구간 초 | 검증 추론 ms/행 |
|---|---:|---:|---:|
| BC scratch | .0070 → .0003 | 13.76 | 3.32 |
| BC head | .0066 → .0003 | 2.46 | 3.31 |
| ACT scratch | .8152 → .2002 | 9.38 | 3.74 |
| ACT head | .0788 → .0729 | 3.12 | 3.53 |
| Diffusion scratch | 2.7377 → 1.4764 | 8.34 | 3.72 |
| Diffusion mix | .4996 → .3258 | 12.83 | 3.75 |

ACT head는 시작부터 합성 손실이 낮고 이후 감소도 작았다. 그런데 검증 RMSE는 합성 신규보다 높았다. 이 실험은 48회 학습 뒤에만 검증했으므로 시점별 학습·검증 격차나 수렴 여부는 추정하지 않는다. CPU 학습 구간에는 모델 준비와 첫 호출 비용이 포함된다. 추론 단가는 최대 48행을 모아서 얻은 값이다. 1행씩 카메라 관측, 경로 검사와 제어를 합쳐 33.3 ms 안에 처리한다는 실시간 보장은 없다.

## 폐쇄축을 실제로 맡겼을 때

각 계열에서 추가 실물 학습을 활용한 후보 중 폐쇄 F1 최대, 동률이면 거짓 폐쇄율과 집게 RMSE 최소로 골랐다. BC와 ACT에서는 head, Diffusion에서는 mix다. 학습 조건마다 [같은 초기 물리 상태](../results/phase09-adapt-v1/trials.csv)로 3301000~3301005의 좁은 배치 6개를 실행했다. 원형과 사각 통이 각 3개다. 모든 시험에서 하강 및 폐쇄 시작의 관절 상태 해시와 이전 전체 명령 해시가 같았고 9q-g와 장면 지문이 겹치지 않았다. `3301000~3301005`는 **개발 시험**으로만 사용한다.

[폐루프 실행](../research/phase09_adapt_roll.py)은 [9q-g E](../research/phase09_payload_task.py)의 인식·전략·경로·감시를 유지한다. 이 비교의 기준 제어기는 E이며 9q-g A는 별도의 고전 기준선이다. [인계기](../research/phase09_grasp_handoff.py)는 30 Hz 매 시점에서 양쪽 RGB와 실측 관절 이력을 다시 읽는다. 6축 제안 중 팔 5축을 기존 계획값으로 교체하고 집게만 예측값을 유지한다. [사전 검사](../research/phase09_stream_pinch.py)는 변화율, 테이블·자기 충돌과 관측한 큐브 외곽 간섭을 검사한다. 실제 명령은 [독립 안전 감독](../research/phase09_fsm_core.py)과 600 Hz 적분을 통과해야 한다. 실패하면 대체 명령으로 완료 처리하지 않는다.

![같은 초기 상태에서의 인양·안착·HOME과 실제 집게 명령](../figures/phase09/adapt/handoff.png)

| 방식 | 순간 양쪽 접촉 | 폐쇄 검증 및 인양 유지 | 안착·HOME | 95% Wilson CI | Strict | 마지막 집게 명령 중앙값 rad |
|---|---:|---:|---:|---:|---:|---:|
| E 고전 집게 | 6 | 6 | 5/6 | 43.6~97.0% | 4 | .2807 |
| BC scratch | 6 | 6 | 5/6 | 43.6~97.0% | 4 | .2840 |
| BC head | 5 | 0 | 0/6 | 0~39.0% | 0 | .8216 |
| ACT scratch | 5 | 5 | 4/6 | 30.0~90.3% | 3 | .2804 |
| ACT head | 6 | 0 | 0/6 | 0~39.0% | 0 | .9791 |
| Diffusion scratch | 0 | 0 | 0/6 | 0~39.0% | 0 | .3929 |
| Diffusion mix | 6 | 6 | 5/6 | 43.6~97.0% | 4 | .2811 |

- [양쪽 접촉](../research/phase09_compare.py)은 어느 시점이라도 같은 큐브에 양쪽 패드가 닿았는지 본다. ACT head는 6건 모두 순간 양쪽 접촉을 기록했다. [집게 명령 추적](../results/phase09-adapt-v1/jaw.csv)에서 0부터 센 최소 명령 시점 중앙값은 11번이고, 최소각 중앙값은 0.273 rad였다. 49번에서는 0.979 rad까지 다시 벌어져 `no_contact`로 정지했다. 실제 폐쇄 성공은 지속적 검증과 인양 유지로 보아야 한다. 단일 시점 F1이 높아도 폐루프 위임에는 부족했다.
- [실제 인계 명령](../results/phase09-adapt-v1/steps.csv)은 6개 모델마다 6건×50개씩 모두 1,800개다. 위임 전 실패와 대체 실행은 없었다. 42건의 의도하지 않은 충돌·오접근·낙하·후퇴 재접촉은 각각 0건이다. 통계적 안전 보장은 아니다.
- 실물 사전학습에 혼합 학습을 더한 Diffusion은 합성 신규보다 다섯 건 더 완료했다. 반대로 head만 갱신한 BC는 다섯 건, ACT는 네 건을 잃었다. `3301003`은 네 방식에서 인양 후 `plan_forecast_lower_link`로 멈췄다. `3301004`에서 ACT scratch는 한쪽 접촉으로 정지했다. `3301002`는 복구 후 완료한 방식도 Strict에서 제외됐다. [전체 전이](../results/phase09-adapt-v1/events.csv)와 [시간·개별 점수](../results/phase09-adapt-v1/rollup.csv)를 남겼다.
- [재생 기록](../figures/phase09/adapt/replay.zip)은 42개 실행의 30 Hz 관측·마지막 명령·감사 결과다. 로컬에서는 시각·큐브 자세·실제 명령과 종료 상태를 대조했다. 원본 `full.zip`과 모델 18개는 비공개 Kaggle에 보존했다. 18회 학습 구간 시간 합계는 155.6초, 가중치 로딩·추론과 폐루프 비용은 별도다.

[대응 변화](../results/phase09-adapt-v1/handoff_changes.csv)는 배치별 성공으로 바뀐 횟수 $b$, 실패로 바뀐 횟수 $c$를 집계한다. 차이가 없는 가설에서 $b+c$건 중 한쪽 방향의 횟수가 $\operatorname{Bin}(b+c,1/2)$을 따른다고 둔 양측 정확 McNemar 검정을 참고했다. Diffusion 혼합의 $(b,c)=(5,0)$은 $p=0.0625$다. BC head의 반대 결과도 같다. 조건과 지표가 여럿인 개발 진단이며 우월성이나 열등성을 입증한 확증 시험으로 해석할 수 없다.

[추가 2×2 비교](phase09_adapt_efficiency.md)에서는 무작위 초기화 후 혼합, 실물 초기화 후 합성만 사용한 모델도 같은 장면에 넣어 이 두 요인을 분리했다. 9r-c에서 주의할 점은 명령 예측 오차와 실제 위임 기회가 별개라는 것이다. 예를 들어 합성 100개 Diffusion의 집게 오차는 0.0557°로 혼합형의 0.2372°보다 작았다. 이 차이는 폐쇄 전 관절 상태에 도달하는 능력이나 명령을 반복 적용할 때의 안정성을 측정하지 않는다.

**조건부 채택**은 Diffusion mix의 동일한 집게축 위임 후보에 한정한다. 5개 시연의 짧은 CPU 학습으로 관측된 성과이며, 수렴한 합성 정책 대비 시연 절감의 증거는 아직 없다. 기존 [9n 전 축](phase09_scale.md), [9p 하강·폐쇄](phase09_goal.md), [9q 잔차](phase09_payload_goal.md)는 서로 다른 모델·시드·권한을 썼다. 이번 전이 가중치의 6축 자율 제어, 접근·하강·운반 전담, 잔차 제어는 미검증이다. 또한 이 연구의 상태 분기는 영상 모델에서 추출해 순수 관절 3,493개 시연의 전이와 구별한다.

## 재현

[생성기](../research/phase09_adapt_notebook.py)가 기존 9p 서식에 [분할](../research/phase09_scale.py)과 전이 코드를 묶는다. 생성된 `kernel-metadata.json`에서 비공개·인터넷 차단·CPU를 확인한다. 보존된 버전을 분석할 때는 재제출 없이 `/1`을 지정한다. [실행 지문](../results/phase09-adapt-v1/runs.json)은 저장본과 제출본을 셀별로 비교한 결과다.

```bash
cd /home/rokey/SO101-Robot-Learning
kaggle kernels pull geekdele/so101-phase09-goal-viewer/1 -m -p /tmp/soadapt/base
python3 research/phase09_adapt_notebook.py /tmp/soadapt/base /tmp/soadapt/pilot pilot
K=geekdele/so101-phase09-adapt-pilot/1
mkdir -p /tmp/soadapt/pilotout
kaggle kernels pull "$K" -m -p /tmp/soadapt/pilotsrc
kaggle kernels files "$K" --page-size 150 > /tmp/soadapt/pilotout/files.txt
kaggle kernels output "$K" -p /tmp/soadapt/pilotout --file-pattern '^(curve[.]csv|pilot[.]json|pilot[.]csv|trials[.]csv|events[.]csv|steps[.]csv|replay[.]zip)$'
.venv/bin/python research/phase09_adapt_archive.py /tmp/soadapt pilot
.venv/bin/python research/phase09_adapt_report.py
```
