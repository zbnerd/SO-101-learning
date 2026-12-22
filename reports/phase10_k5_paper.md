# ICROS 2027 원고 반영안 · 목적지 마스크 경계와 폐루프 완료

[연구 보고서](phase10_k5.md) · [실험과 통계](phase10_k5_repro.md) · [산출물](phase10_k5_index.md)

## Abstract

A segmentation mask can exclude depth samples needed to verify a destination bin even when its overlap with the bin is high. We evaluated this failure mode in closed-loop SO-101 pick-and-place simulations in MuJoCo. A frozen YOLO11n-seg model proposed a single bin from each requested RGB observation. The controller retained the full-scene depth checks and required rim evidence in at least 31 of 32 angular sectors. On 120 previously examined layouts, changing one dilation of the 96 × 128 mask from a 3 × 3 to a 5 × 5 kernel increased task completions from 35 to 48, recovering 13 of 14 completions lost relative to the depth baseline. Nine recoveries followed a change in initial approval, and four occurred after that check. On 120 new, paired layouts, depth alone and the 5 × 5 pipeline completed the same 45 tasks (37.5% each, paired difference 0.0 percentage points, 95% CI −1.79 to 1.79). Neither completed a task when both object and bin positions were randomized. The results identify a recoverable loss at the interface between segmentation and geometric verification. They do not establish superiority over depth alone, statistical equivalence, or a safety benefit.

## 결과

동일한 고전 유한 상태 기계와 동결한 Whole 모델을 사용하고, 목적지 관측 요청마다 상단 RGB 영상에서 마스크를 새로 추론하였다. 깊이 전경과의 교집합을 계산하기 전 96×128 마스크에 정사각 팽창을 1회 수행하였다. 테두리 관측 기준은 32개 구간 중 31개 이상으로 고정하였다. 성공은 안착과 후퇴 후 HOME 복귀를 포함한 전체 작업 완료로 정의하였다. 미출발 배치를 포함하여 모든 시도를 집계하였다.

**표 1. 기존 120개 배치에서의 팽창 크기별 폐루프 완료율** · [CSV](../results/phase10-k5-v1/table1.csv)

|방법|최초 통 승인|기준|큐브 랜덤|통 랜덤|양쪽 랜덤|전체 완료율 (Wilson 95% CI)|Strict|
|---|---:|---:|---:|---:|---:|---:|---:|
|원본 깊이|92|29|15|3|2|49/120, 40.8% [32.5, 49.8]|46|
|Whole 3×3|77|22|9|2|2|35/120, 29.2% [21.8, 37.8]|33|
|Whole 5×5|90|29|15|2|2|48/120, 40.0% [31.7, 48.9]|45|

표 1에서 위치별 분모는 각 30개이다. 기존 120개는 가설 도출에 사용한 배치이며 5×5의 효과는 사후 분석으로 해석하였다. 3×3 대비 5×5의 완료율 차이는 +10.83%p(대응 95% CI +5.02~+16.59%p, 양측 exact McNemar p=0.000244)였다. 원본 깊이 대비 차이는 −0.83%p(−3.18~+1.51%p)였다. 7×7은 최초 관측에 대한 사후 민감도 자료만 있어 본 표에서 제외하였다.

**표 2. 신규 120개 배치의 조건별 대응 평가** · [CSV](../results/phase10-k5-v1/table2.csv)

|배치|n|최초 승인 깊이 / 5×5|완료 깊이 / 5×5|두 방법의 각 완료율|Strict 깊이 / 5×5|신규 성공 / 손실|5×5−깊이 95% CI (%p)|
|---|---:|---:|---:|---:|---:|---:|---:|
|기준|30|30 / 30|29 / 29|96.7%|27 / 27|0 / 0|[−12.25, +12.25]|
|큐브 랜덤|30|30 / 30|15 / 15|50.0%|13 / 13|0 / 0|[−6.15, +6.15]|
|통 랜덤|30|15 / 15|1 / 1|3.3%|1 / 1|0 / 0|[−12.25, +12.25]|
|양쪽 랜덤|30|16 / 16|0 / 0|0.0%|0 / 0|0 / 0|[−11.35, +11.35]|
|전체|120|91 / 91|45 / 45|37.5%|41 / 41|0 / 0|[−1.79, +1.79]|

시드와 장면 지문이 중복되지 않는 별도 평가군을 사전에 고정하였다. 두 방법의 전체 완료율은 각각 37.5%(Wilson 95% CI 29.4~46.4%)였다. 완료 45쌍과 미완료 75쌍으로 대응 차이는 0.00%p였다. 결과가 불일치한 쌍이 없어 McNemar 검정의 p값을 1로 기록하였다. 사전 동등성 한계는 설정하지 않았다. 배치별 하위 분석은 탐색적이다.

**표 3. 기존 원본 깊이 성공 중 3×3 적용 후 미완료된 14개 배치의 경과** · [CSV](../results/phase10-k5-v1/table3.csv)

|3×3 종료 사유|해당 배치|최초 승인 3×3 / 5×5|5×5 완료|잔여 미완료|
|---|---:|---:|---:|---:|
|초기 통 가림|9|0 / 9|9|0|
|대상 장면 확인 실패|2|2 / 2|2|0|
|인양 후 목적지 상실|3|3 / 3|2|1|
|합계|14|5 / 14|13|1|

기존 120개에서 5×5 적용 후 최초 승인과 완료가 각각 13건 증가하였다. 최초 승인이 회복된 13건 중 실제 완료는 9건이었다. 나머지 4건의 완료 회복은 최초 승인 이후 대상 재확인과 인양 후 재관측 단계에서 나타났다. 유일한 잔여 손실은 인양 후 두 차례 모두 복수 검출로 단일 목적지를 확정하지 못한 경우였다. 신규군에서는 최초 통 승인 91건 중 45건(49.5%)만 최종 완료하였다.

## 결론

세그멘테이션 경계에서 누락되는 깊이 근거는 작업 시작과 인양 이후 모두에서 완료를 제한하였다. 기존 테두리 승인 조건을 유지하면서 영상 후보 영역을 확장하면 사후 분석군에서 초기 통 가림에 따른 손실 9건 전부와 후속 확인에 따른 손실 5건 중 4건이 회복되었다. 신규군에서 5×5 방식과 깊이 기준선의 완료 결과는 모두 일치하였다. 이 결과는 경계 처리와 물리적 작업 완료를 함께 분석할 필요성을 보여 준다. 신규군에 3×3 대조가 없고 단일 큐브와 빈 통 환경만 다루었으므로 커널 변경 효과의 독립 재현, 마스크 자체의 우월성, 실물 전이 또는 안전성 향상을 결론 내릴 수 없다. 향후 복수 목적지와 실제 방해물이 포함된 새 평가군에서 잘못된 출발 승인과 불필요한 거부를 함께 측정할 필요가 있다.
