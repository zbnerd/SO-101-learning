# Phase 10.2 · 전체 적격 실물과 합성 혼합 학습 결과

2026-12-22 KST · [학습 및 복구 설계](phase10_whole.md) · [파일별 경로와 실행본](phase10_whole_index.md) · [판정](../DECISIONS.md)

## 결과 요약

[Whole Resume v2](https://www.kaggle.com/code/geekdele/so101-rpl-whole-resume/versions/2)의 목적지 통 분할 학습 한 에폭과 저장 검증이 완료됐다. 무작위화한 MuJoCo 영상 240장에서 통을 모두 찾았다. 같은 배치에서 통을 제거하면 1건을 통으로 오인했다. 기본 렌더링에서 놓친 통 8개는 모두 위치가 달라졌고, 정답에 맞는 마스크의 점수가 판정 기준보다 낮았다.

**조건부 채택** 범위는 후속 개발 비교에 사용할 RGB 통 분할 후보다. 로봇 출발 승인, 3D 안착점, 폐루프 동작이나 실제 SO-101 전이를 평가하지 않았다. 실물의 통 부재 검수 자료도 없다. 기존 제어기와 안전 기준을 유지한다.

## 학습과 파일 검증

[저장 지표](../results/phase10-rpl-v1/whole-resume-v2/progress.json)와 [실행 기록](../results/phase10-rpl-v1/whole-resume-v2/run.json)의 코드 해시는 수동 실행용 v1과 동일하다. 두 T4의 로그에 45,400스텝과 검증 위치 0 복원이 각각 기록됐다. 기존 분할 및 입력 해시, 데이터 순서, 배치 64, 스케줄러와 AMP 복구 규칙을 유지했다. 자세한 입력 형상과 손실 정의는 [원래 설계](phase10_whole.md)에 있다.

|항목|최종 확인값|
|---|---:|
|Train|74,160/74,160스텝|
|상단 실물 적격 표본|2,084시연에서 1,186,545장|
|합성 노출 수|2,000개 기본 장면에서 3,559,635회|
|GPU 0 / GPU 1|2,373,092 / 2,373,088장|
|누적 학습 손실|1.40691|
|Validation|3,923스텝, 125,507장|
|자동 라벨 검증 손실|1.78401|
|자동 라벨 IoU 0.5 이상|125,505/125,507|
|자동 라벨 평균 IoU|0.94892|

모든 4,367시연 중 기존 Train 3,493시연의 적격 상단 영상만 학습했다. 손목, 부재 미확인 프레임과 Test는 제외했다. 위 수치는 자동 교사 마스크와의 일치도다. 기존 [실물 전용 Full](../results/phase10-rpl-v1/full-continue-v2/progress.json)의 같은 검증 평균 IoU는 0.93321이었다. 증가량 0.01572는 실물 배포 성능의 추정치로 쓸 수 없다.

[재개 후 저장 이력](../results/phase10-rpl-v1/whole-resume-v2/history.jsonl) 167건을 검토했다. AMP 기울기 이상에 따른 동일 배치 FP32 재시도는 누적 7회다. [재개 후 상세 기록](../results/phase10-rpl-v1/whole-resume-v2/precision.jsonl)의 세 건은 54,385·63,241·72,957스텝이다. 초기 세션의 상세 로그는 없다. 재개 구간의 전체 처리율은 초당 263.38장이다. 학습과 검증 1,966,087장을 이 속도로 처리한 시간은 약 124분이다. 전체 학습의 실제 벽시계 시간은 미확인이다.

![복구 이후의 Train 및 고정 모델의 Validation](../figures/phase10/rpl/whole_curve.png)

왼쪽은 복원 시점 누적 평균 1.48719부터 표시했다. 인접 저장본의 누적 평균에 각 처리 수를 곱한 후 차이를 구간 처리 수로 나눠 구간 평균을 구했다. 오른쪽은 74,160스텝 모델을 고정한 채 검증 영상을 순차로 추가한 누적 손실이다. 오른쪽 곡선의 후반 상승은 학습 진행에 따른 과적합의 증거로 쓰지 않는다.

[Whole-Verify v1](https://www.kaggle.com/code/geekdele/so101-rpl-whole-verify/versions/1)에서 Torch 2.11.0 CPU로 네 파일을 다시 읽었다. [검증표](../results/phase10-rpl-v1/whole-verify/whole_receipt.json)에 해시와 크기가 있다. resume-0.pt는 검증 3,800스텝, resume-1.pt는 검증 완료 3,923스텝이다. 두 파일의 모델은 동일하고 각각 옵티마이저 상태 290개와 양쪽 난수 상태가 있다. final.pt와 best.pt는 단일 종료점의 동일한 가중치다. 종료본 추론은 기존 [단일 클래스 모델](../research/phase10_rpl_bin.py)의 model()에 final.pt의 net을 strict=True로 불러온다. 설정 서명, 스케줄러, GradScaler, 파라미터와 옵티마이저 텐서 유한성을 확인했다. GPU 재학습과 CPU 최적화는 수행하지 않았다.

## 같은 1,024장 비교

실물 검토 영상 64장과 합성 Validation 배치 240개에서 기본·무작위화, 통 유무를 짝지었다. 128×96 RGB만 모델에 입력했다. 클래스는 목적지 통 하나다. 384×512로 보간한 뒤 NMS의 IoU 기준은 0.70, 판정 신뢰도는 0.25다. 최고 점수 마스크와 기준의 IoU가 0.5 이상이면 적중으로 집계한다. 통 부재에서 신뢰도 기준을 통과한 검출이 하나라도 있으면 오경보다. 실제 윤곽은 64개 시연의 근사 다각형이다. 합성의 기준은 객체 ID로 생성한 가시 마스크다. 이 정보는 채점에만 썼다.

|모델|실물 검토 적중 /64|기본 적중 /240|기본 오경보 /240|무작위화 적중 /240|무작위화 오경보 /240|
|---|---:|---:|---:|---:|---:|
|Full 실물 전용|63|0|240|0|210|
|E 혼합 파일럿|61|240|0|225|0|
|Screen 소규모 25% 실물|59|240|0|233|4|
|Whole 전체 혼합|62|232|0|240|1|

![동일 검증 이미지에서 적중과 오경보](../figures/phase10/rpl/whole_scores.png)

[기존 Full과 E](../results/phase10-rpl-v1/full-shift/shift.csv), [Screen의 screen_common_025_1](../results/phase10-rpl-v1/mix-screen-audit/screen_pairs.csv), [전체 혼합](../results/phase10-rpl-v1/whole-verify/whole.csv)의 영상 ID, 정답 면적, 그룹과 형상을 대조했다. E는 실물 1,668장과 합성 576장으로 6에폭, Screen은 실물 500장과 합성 1,500장으로 125스텝을 학습했다. 배치 크기, 노출량, 증강, 라벨과 초기화 조건 차이가 있어 개선을 데이터 규모 하나의 효과로 해석할 수 없다. 기본·무작위화는 동일 배치에서 비롯된 측정이다. 모델 선별에 쓴 검증 장면을 독립 시험으로 다시 세지 않았다.

- [조건별 Wilson 95% 구간](../results/phase10-rpl-v1/whole-resume-v2/comparison.csv)은 Whole의 기본 적중률 96.67%에 대해 93.56~98.30%, 무작위화 100%에 대해 98.42~100%다. 무작위화에서 통 유무를 모두 맞힌 배치는 239/240이다.
- [양측 정확 McNemar 검정](../results/phase10-rpl-v1/whole-resume-v2/paired.csv)에서 E 대비 무작위화 적중은 15건 증가, 0건 손실로 +6.25%p였다. p=0.000061이다. 기본 적중은 0건 증가, 8건 손실로 −3.33%p, p=0.00781이다. 실물 검토는 E 대비 1건 증가, Full 대비 1건 손실이며 두 비교 모두 p=1이다. 오경보 행의 gain은 오경보가 새로 발생한 수다. 다중 비교 보정 전의 탐색적 결과다.
- [CPU 집계](../results/phase10-rpl-v1/whole-verify/whole.json)는 8장 배치에서 추론과 후처리 및 채점에 72.04초, 장당 평균 70.35ms였다. 30Hz 단일 영상 폐루프 추론 지연은 별도 계측이 필요하다.

## 통 크기와 낮은 검출 점수

[면적 비교](../results/phase10-rpl-v1/whole-resume-v2/areas.csv)에서 기본 환경 Full의 검출 233건 중 225건이 정답 면적의 두 배를 초과했다. Whole은 232건 중 0건이다. 검출된 양성만 집계한 마스크 중앙 면적은 Full 1,414픽셀에서 Whole 613.5픽셀로 바뀌었다. 각 검출 집합의 정답 중앙값은 604와 605픽셀이다. Full에서 관측된 면적 편향이 크게 줄었지만 어떤 단서에 의존했는지는 특정할 수 없다.

|Whole 양성 적중|기존 위치|큐브 이동|통 이동|두 위치 이동|
|---|---:|---:|---:|---:|
|기본|60/60|60/60|57/60|55/60|
|무작위화|60/60|60/60|60/60|60/60|

[Whole-Errors v1](https://www.kaggle.com/code/geekdele/so101-rpl-whole-errors/versions/1)은 공식 점수를 그대로 두고 합성 오류 9개 시드의 네 가지 조합 36장을 기존 배치 순서로 다시 검사했다. [상세 결과](../results/phase10-rpl-v1/whole-errors/diagnostic.csv)에서 진단용 후보 하한은 0.01이다.

1. 기본 환경 미검출 8건은 원형 6건과 사각 2건이다. 전부 정답과 겹치는 마스크가 있었지만 점수 0.0162~0.2114로 기준에 미달했다. IoU는 0.7235~0.8592였다. 카메라·조명·재질 등 여러 조건이 함께 달라지는 무작위화 환경에서는 같은 8개 배치를 모두 맞혔다.
2. 면적 500픽셀 이하에서 기본 환경은 29/37, 무작위화는 70/70이었다. [이 구분](../results/phase10-rpl-v1/whole-resume-v2/size.csv)은 실패를 본 뒤 만든 사후 진단이다. 크기 단독 원인으로 확정하지 않는다.
3. 통이 없는 무작위화 시드 4314542에서 신뢰도 0.703, 면적 596픽셀의 오경보가 발생했다. [오류표](../results/phase10-rpl-v1/whole-resume-v2/errors.csv)에서 같은 장면에 통을 둔 기준 마스크와 오경보 영역의 IoU는 0이다. 부재 장면에서 이 값은 위치 대조용이다. 오인 대상의 종류는 미확인이다.
4. 실물 검토에서 놓친 42번과 50번은 신뢰도가 0.888과 0.941로 높았지만 근사 윤곽과의 IoU가 0.451과 0.467이었다. 실물 검수 정밀도와 분할 오류의 영향을 분리해야 한다.

후속 개발에서는 새로운 소형·원거리 통과 부재 장면을 짝지어 점수와 형상 검증을 분리한다. 점수 기준의 일괄 완화는 채택하지 않는다. 출발 승인에는 별도 깊이·공간·경로 검증이 필요하다.

## 재현

[비공개 GPU 저장본](https://www.kaggle.com/code/geekdele/so101-rpl-whole-resume/versions/2)의 출력 폴더는 `/kaggle/working/rpl_whole_mix/`다. 검증과 보고서는 저장된 결과로 재생성한다. 원본 학습과 두 CPU 작업은 다시 제출할 필요가 없다.

```bash
python research/phase10_whole_report.py
python -m unittest discover -s tests -p 'test_phase10_whole*.py' -v
```

[수집 및 노트북 구성](../research/phase10_whole_saved.py)은 v2src에 버전 지정 pull 결과와 메타데이터, remote.csv에 버전 지정 files의 CSV, v2out에 progress.json, history.jsonl, precision.jsonl, backup.json, train.log를 원래 상대 경로로 둔다. 보관 지표로 코드만 재생성할 때는 빈 작업 폴더를 사용한다. [CPU 검증](../research/phase10_whole_eval.py)과 [오류 진단](../research/phase10_whole_diagnose.py)의 실험별 입력과 소스 해시는 [검증](../results/phase10-rpl-v1/whole-verify/run.json)과 [진단](../results/phase10-rpl-v1/whole-errors/run.json)에 각각 보존한다.

```bash
python research/phase10_whole_saved.py "$WORK" --errors
python research/phase10_whole_report.py
```

[결과 재집계](../research/phase10_whole_report.py) 및 [회귀 테스트](../tests/test_phase10_whole_saved.py)를 포함한 프로젝트 전체 자동 테스트 603개가 통과했다.
