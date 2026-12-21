# Phase 10.2 · Full-Real v2 중단 기록과 학습 재개

2026-12-21 KST · [전수 학습 설계](phase10_full.md) · [실행·파일 색인](phase10_resume_index.md) · [결정](../DECISIONS.md)

## 저장본 확인

[Full-Real v2](https://www.kaggle.com/code/geekdele/so101-rpl-full-real/versions/2)의 20개 셀은 v1과 일치한다. 원격 목록 586개에서 라벨 289쌍, 재개 파일 2개와 수치 기록을 확인했다. 저장된 진행률은 학습 16,200/74,160스텝, 456/2,084시연과 259,200/1,186,545장이다. 두 rank가 각 129,600장을 처리했다. 검증은 0/125,507장이다. 사용자 화면은 Step 16,325까지 표시됐다. 표시 간격이 25스텝이므로 예외가 난 정확한 배치는 알 수 없다. 저장 지점 이후 화면에 표시된 125스텝은 다시 계산한다.

[비공개 CPU 검사 v1](https://www.kaggle.com/code/geekdele/so101-rpl-resume-audit/versions/1)에서 라벨별 SHA-256·크기와 원장을 대조했다. 두 파일의 모델 및 AdamW 텐서가 모두 유한하고 옵티마이저 상태가 각 290개다. 두 rank의 난수 상태가 있고 스케줄러와 데이터 커서가 일치했다. 검사 중 파라미터 갱신은 0회였다. [실측 기록](../results/phase10-rpl-v1/resume-audit/audit.json)을 남겼다.

|파일|저장 Step|바이트|LR|AMP 스케일|
|---|---:|---:|---:|---:|
|resume-0.pt|16,000|34,648,380|0.000447502|16,384|
|resume-1.pt|16,200|34,648,380|0.000446234|16,384|

저장 시 두 GPU 합산 133.9장/초, 입력 대기는 52.93초와 60.60초, CUDA 구간은 1,844.26초와 1,837.62초다. 같은 속도에서 남은 927,345장 학습과 125,507장 검증은 약 2시간 11분이다. 초기 파일 확인, FP32 재시도와 검증 속도 차이는 반영하지 않았다. 오류 후 보인 VRAM 3MiB만으로 GPU 장애를 추정하지 않는다.

![저장 시점으로 한정한 학습 손실과 사용량](../figures/phase10/rpl/full_partial.png)

[학습 곡선](../results/phase10-rpl-v1/full-real-v2/curve.csv)은 200스텝마다 저장한 마지막 배치와 누적 평균을 구분한다. 마지막 저장 시 배치 손실 1.14807, 누적 평균 2.31427이다. 검증 미실시로 과적합 여부나 파일럿 대비 성능 개선을 판정하지 않는다.

## 중단 원인과 처리 방법

두 rank에서 역전파 후 스케일을 해제하고 L2 노름을 검사하는 단계에서 NaN 또는 Inf가 감지됐다. 그 배치의 옵티마이저 갱신 전 종료다. FP16 역전파에서의 오버플로, 개별 데이터, 특정 연산과 노름 합산 중 어디에서 처음 발생했는지는 확인되지 않았다. 큰 손실이 관측됐다는 이유만으로 원인을 특정하지 않는다.

[Full-Continue v1](https://www.kaggle.com/code/geekdele/so101-rpl-full-continue/versions/1)은 기존 서명과 복구 코드 해시를 분리한다. 원본 설정·분할·라벨·배치 순서와 AdamW, LR, 난수 상태를 복원한다. 첫 복구에만 AMP 스케일의 상한을 원래 초깃값 64로 두고 증가 카운터를 초기화한다. 이후 복구본이 있으면 해당 상태를 우선한다. 이 변경으로 원래 학습과 비트 단위 일치를 기대하지 않는다.

1. 양쪽 rank에서 동일 스텝을 실행하고 DDP 역전파와 unscale 후 유한성 검사를 한다. 기존 L2 제한 10과 비유한 경사 예외를 유지한다. 정상 경사는 g × min(1, 10/(‖g‖₂ + 10⁻⁶))로 제한한다.
2. 한쪽이라도 손실 또는 경사 노름이 비유한 경우, 두 rank의 신호 최댓값으로 재시도 여부를 합의한다. 두 rank가 해당 경사를 폐기하고 각자의 Torch 난수와 BatchNorm 등 등록 버퍼를 되돌린다. 원본 입력을 보존하고 AMP 스케일을 max(1, min(64, 이전값/2))로 낮춘다.
3. 같은 배치를 FP32로 한 번 다시 계산한다. 정상 갱신 후에만 스케줄러·데이터 위치·누적 손실·표본 수를 한 번 진행한다. 재실패하면 다음 배치로 넘어가지 않고 정지한다. 재시도 사유는 precision.jsonl에 남긴다. Step 16,400까지 25스텝마다, 그 이후 200스텝마다, 재시도 성공 직후에 교대로 저장한다.

[복구본 편집 화면](https://www.kaggle.com/code/geekdele/so101-rpl-full-continue/edit)에서 T4 × 2로 Run All을 누른다. 첫 라벨 화면에서는 v2 저장본을 복사·검증한다. 파일 누락 시 처음부터 다시 학습하지 않는다. 저장 경로는 /kaggle/working/rpl_full_real/ 이다. Save Version → Quick Save → Advanced Settings → Save Output을 사용한다. 추가 세션은 원본 v2와 최신 복구 Output을 함께 연결한다. 처음 제출한 v1은 --no-run이다.

## 라벨과 검수

자동 라벨 생성은 전체 고유 Train·Validation RGB 4,387,514장에서 완료됐다. 압축 블록은 303,118,419바이트다. [조건별 집계](../results/phase10-rpl-v1/full-real-v2/counts.csv)는 우선순위에 따른 첫 보류 사유다. 여러 사유의 독립 인과 효과로 해석하지 않는다.

- 상단 Train 1,928,642장 중 1,186,545장(61.52%)이 적격이다. 마스크가 있어도 지시에 plastic bin이 없는 578,237장은 보류했다. 낮은 점수 107,782장, 교사 불일치 24,078장, 추적 단절 16,714장, 미검출 14,979장, 모호한 후보 307장도 제외됐다.
- 상단 Validation 158,673개 후보에서 검토 시연 33,166장을 격리해 215시연 125,507장이 남았다. 손목은 두 분할 모두 학습·검증 정답으로 쓰지 않았다. Test 사용량은 0장이다.
- [검수용 CPU 작업](https://www.kaggle.com/code/geekdele/so101-rpl-review-parent/versions/1)은 완성된 라벨 블록만 사용한다. Train에서 뷰·사유를 조합한 7개 층에 각 48장, 총 336장을 뽑았다. 상단 192장과 손목 144장이다. 원격 영상과 모델 판정 키는 비공개다. 사람 검수는 0건이며 잘못된 라벨 비율은 미확인이다.

## 합성 자료 생성 재개

앞서 429로 제출이 보류됐던 [Mix-Bank v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-bank/versions/1)을 계정 목록과 상태 확인 후 비공개 CPU에서 실행했다. [배치](../results/phase10-rpl-v1/mix-bank.json)는 그대로 유지했다. Train 2,000장면과 Validation 240장면에서 기본·시각 무작위화 영상을 생성했다. Validation에는 각 조건별로 통이 없는 대조 240장도 있다. 총 4,960장, 압축 데이터 115,116,968바이트다. 각 조건의 Train 2,000개와 Validation 240개 양성 모두 마스크가 한 픽셀 이상이고 조건 내 RGB가 고유하다. 분할 사이의 시드·장면 지문·RGB 해시 교집합은 비어 있다. 센서와 교사 파일 72쌍과 두 원장 파일을 원격 목록에서 확인했다.

Train 평균 밝기의 중앙값은 기본 148.72, 무작위화 101.74다. 이전 실물 표본 123.41과 절대 차이는 25.31과 21.67이다. 무작위화한 영상은 중앙값이 실물보다 어둡다. 밝기 차이만으로 도메인 전이 효과를 결론 내릴 수 없다. [결과](../results/phase10-rpl-v1/mix-bank/bank_info.json)는 정적 영상이며 물리 명령은 0건이다. 혼합 학습과 물리 검증은 선행 학습 완료 이후로 유지한다.

## 재현과 검증 상태

저장소 루트에서 아래 명령으로 준비한 소스를 재구성한다. WORK는 저장소 외부의 비공개 작업 폴더다. 원격 버전의 원본은 다시 제출하지 않는다.

```bash
python research/phase10_resume_book.py resume-audit "$WORK/resume-audit"
python research/phase10_resume_book.py full-continue "$WORK/full-continue"
python research/phase10_resume_book.py review-parent "$WORK/review-parent"
python research/phase10_resume_report.py
python -m unittest discover -s tests -v
```

Phase 10 전수 보고서의 의존성 환경에서 회귀 테스트 573개가 통과했다. 합성 텐서 단위 검사에는 정상 경사, 비유한 경사, 상대 rank의 비유한 신호 모의, FP32 재실패와 버퍼·난수 롤백을 포함했다. v2와 등록된 복구본의 소스, 입력, 상태 파일을 분리했다. CPU 검증은 재개 파일의 내용과 무결성에 한정한다. 실제 T4 재개, 최종 완료와 Validation, 정답 검수, MuJoCo 폐루프 성적은 아직 확인하지 않았다. 저장 후 full-continue 검증에는 기존 지표 목록에 recovery.json을 포함한다.
