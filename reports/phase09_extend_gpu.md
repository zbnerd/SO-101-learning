# 9r-f · 실물 사전학습과 합성 시연 규모의 효과를 분리하는 실험

2026-12-19 · [비공개 Kaggle v1](https://www.kaggle.com/code/geekdele/so101-phase09-extend-ddpm/versions/1) · [실행용 Draft](https://www.kaggle.com/code/geekdele/so101-phase09-extend-ddpm/edit) · [129개 셀과 입력 대조 기록](../results/phase09-extend-v1/gpu_notebook.json)

## 실행과 확인

v1은 `--no-run`으로 저장했다. 준비 시점의 COMPLETE는 코드 저장 완료를 가리킨다. 출력은 0개다. 비공개, 인터넷 차단, T4 두 장 설정, 입력 11개, 제출 전후 129개 셀의 유형과 본문을 대조했다. 기존 두 원본은 COMPLETE였고 필요한 파일 이름 4개를 확인했다. CLI에서 주간 GPU 잔여량을 확인할 수 없었다.

1. Kaggle 편집 화면에서 남은 GPU 시간을 확인하고 T4 × 2로 **Run All**을 누른다. 과거 모델당 48~53초와 데이터 준비 시간을 기준으로 약 14~18분을 예상했다. 신규 체크포인트 저장 시간과 세션 기동 시간에 따라 달라진다.
2. Table of contents에서 **학습 진행률**을 누른다. 첫 번째 tqdm 막대는 새 모델 14개의 저장·재로딩 확인 수, 두 번째 막대는 갱신 800회의 진행도다. 꺾쇠 뒤는 예상 잔여 시간이다. GPU별 사용률과 VRAM은 nvidia-smi로 조회한다. GPU 0의 중간 손실은 20회마다, 양쪽 작업자의 평균과 검증 손실은 100회마다 갱신한다.
3. `/kaggle/working/extend/` 폴더가 보존된 환경에서는 중단 후 Run All로 재개할 수 있다. 100회마다 두 장치의 난수 상태, 모델, AdamW 상태, 곡선을 `.resume` 파일에 교체 저장한다. 조건·분할이 달라지면 중단한다. 완료한 모델은 해시를 대조하고 다시 읽는다. 저장하지 않고 세션을 폐기하면 중간 파일을 잃을 수 있다.
4. 마지막 줄의 `Verified checkpoints 18 (14 new + 4 reused)`를 확인하고 **Save Version → Quick Save → Advanced Settings → Save Output**으로 저장한다. 결과 카드는 `/kaggle/working/extend/extend_gpu.json`이다. 두 GPU 사용과 최종 파라미터 일치는 저장한 출력의 작업자별 행 수와 메모리로 다시 확인한다.

## 검증할 가설과 데이터

[9r-e](phase09_adapt_grid.md)에서 실물 가중치로 시작한 Diffusion은 집게 폐쇄만 위임받아 20/30을 완료했다. 무작위 초기화는 14/30이었다. 이번 가설은 이 차이가 시연 수를 늘리거나 학습 난수열을 바꿔도 유지된다는 것이다.

[9n 훈련 순서](../results/phase09-adapt-v1/prefix.json)의 앞 17·50·100개와 동일한 검증 시연 13개를 쓴다. 실물 Train 34개 시연에서 학습한 epoch 29 모델의 73개 텐서를 모두 복사하고 모든 층을 갱신하는 A2를 무작위 초기화 A0와 비교한다. 시연 17개의 시드 43과 47은 각각 [기존 v2](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-progress/versions/2)와 [대조 v1](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-check/versions/1)의 원본 4개를 재사용한다. 원본의 체크포인트 해시·분할·장치별 처리량을 다시 확인하고 나머지 14개만 학습한다. 같은 숫자 43·47·53을 초기화와 별도의 NumPy 순열 생성기에 각각 주고, 두 작업자의 확산 잡음은 시드에 rank를 더한다. 이로써 A0/A2 간 행 순서는 일치한다. 시드 간 차이에는 초기화와 데이터 순서 효과가 함께 들어 있다. 물리 환경 시드 3601000~3601005는 별도의 개발용이다.

[입력](../research/phase09_adapt_prefix.py)은 현재 관절각 6개와 과거 8시점 대비 변위 48개를 연결한 [B,54], 상단·손목 RGB [B,2,3,96,128]이다. Train 구간에서만 표준화하고 첫 프레임 이전 이력은 첫 자세로 채운다. 시점 t의 목표는 실제 적용한 매 20번째 저수준 명령과 현재 관절각의 차이를 표준화한 최대 8시점의 [B,8,6] 청크다. [기존 손실](../research/phase09_models.py)은 확산 단계 k에서 $z_k=\sqrt{\bar\alpha_k}z_0+\sqrt{1-\bar\alpha_k}\epsilon$에 섞은 표준 가우스 잡음 $\epsilon$을 복원하는 평균제곱오차다. 에피소드 끝을 넘는 명령은 제외한다.

[학습](../research/phase09_extend_gpu.py)은 AdamW, 학습률 0.0005, 가중치 감쇠 0.0001, 기울기 노름 상한 1, 전역 배치 128과 800회 갱신을 유지한다. 총 102,400행을 보므로 화면의 Epoch 값은 누적 노출 행 수를 각 Train 프레임 수로 나눈 값이다. 같은 갱신 수로 비교하며 충분히 수렴했는지 별도로 판정해야 한다. 검증 손실은 16시점 간격과 고정 잡음으로 계산하고 난수 상태를 복원한다. 최종 6축 및 집게 RMSE와 폐쇄 F1은 검증 11,053시점에서 별도로 측정한다. 초기·중간 곡선과 실제 파지 성적을 구분한다. L1은 첫 명령의 집게 한 축만 위임한다. Wrist Roll이나 다른 단계 위임은 별도 개발 검증 대상으로 남긴다.

## 재현과 관측 범위

저장본과 [생성기](../research/phase09_extend_notebook.py), [진행 표시](../research/phase09_extend_progress.py), [수신 검증](../research/phase09_extend_receipt.py), [테스트](../tests/test_phase09_extend.py)를 대조할 수 있다. 로컬에서는 합성 진행 이벤트로 300단계 재개와 400단계 손실 갱신, 재로딩 후 완료 수 변경 및 하위 프로세스 오류 전파를 확인했다. 실제 T4 실행·중단 복구·화면 갱신과 성능은 사용자 실행 및 저장본이 필요하다. 신규 실행 판정은 **추가 검증 필요**다.

```bash
kaggle kernels pull geekdele/so101-phase09-goal-viewer/1 -m -p /tmp/so9qg/base
.venv/bin/python research/phase09_extend_notebook.py /tmp/so9qg/base /tmp/so9ext/new
kaggle kernels pull geekdele/so101-phase09-extend-ddpm/1 -m -p /tmp/so9ext/saved
.venv/bin/python research/phase09_extend_receipt.py /tmp/so9ext
.venv/bin/python -m unittest discover -s tests -p 'test_phase09_extend*.py'
```
