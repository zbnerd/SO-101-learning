# 9r-g · 실물 4,367개 시연의 Diffusion 사전학습

2026-12-20 [비공개 GPU v2](https://www.kaggle.com/code/geekdele/so101-diffusion-4367-offline/versions/2)에 **1에폭 전체 학습과 모델 저장을 완료했다.** 브라우저의 마지막 표시가 Step 9,767에서 멈췄지만 저장된 `progress.json`과 마지막 블록은 모두 Step 9,793이다. 학습을 다시 실행할 필요가 없다.

## 저장 결과 검증

[실측 요약](../results/phase09-vault-v1/offline.json)과 `coverage.csv`에서 4,367개 시연의 처리 횟수가 각각 1이고 관절 시점 합이 2,465,943임을 확인했다. 메타데이터 검사에서 제외한 카메라 구간 17개의 마스크를 유지했다. 디코딩 중 추가로 제외된 구간은 없었다.

| 유효 입력 | 시연 | 프레임 |
|---|---:|---:|
| 양쪽 영상과 관절 | 4,356 | 2,460,174 |
| 한쪽 영상과 관절 | 5 | 2,757 |
| 관절만 | 6 | 3,012 |

[훈련기](../research/phase09_resume_train.py)는 Step 3,316 저장본 이후 192개 블록, 1,630,762프레임을 1,576.61초에 처리했다. 두 T4의 신규 표본 수는 각각 816,992개와 813,770개다. 마지막 블록 저장 시점까지 초당 1,034.35프레임으로 [이전 세션](../results/phase09-vault-v1/baseline/summary.json)의 233.44보다 4.43배 높았다. 처리 구간과 분량이 다르고 이전 세션의 저장 후 다운로드 정체, CPU 캐시 생성 시간은 제외했다. 입력 대기는 GPU별로 약 1,163초로 세션의 73.7%였다. 이 비율을 GPU 유휴율로 해석하지 않는다.

[모델](../research/phase09_real_models.py)은 8시점 × 6축 명령에 넣은 잡음을 예측한다. 유효 구간의 축별 제곱오차를 시점별로 평균한 뒤 전체 프레임에 걸쳐 평균했다. 이전 누적값과 이후 블록별 표본 수로 재계산한 0.131364가 최종 기록과 일치했다. 기존 평가 분할도 학습에 포함했으므로 일반화와 파지 성능은 새 독립 데이터로 확인해야 한다.

![재개 이후 블록별 훈련 손실과 이전 세션을 포함한 누적 평균](../figures/phase09/vault/offline.png)

### 저장 위치와 재사용

v2의 `/kaggle/working/real_diffusion_offline/`에서 9개 출력을 확인했다. v1과 v2의 코드 셀, 입력 8개와 실행 파일 14개 및 입력 명세의 해시를 대조했다. [저장 코드](../research/phase09_resume_train.py)는 최종 체크포인트를 다시 읽고 마지막 Step과 프레임 수, 모델의 각 텐서 일치를 확인한 뒤 지정 작업용 파일을 생성한다. 원격 저장 후에는 두 파일의 HTTP 범위 응답에서 전체 길이를 확인했다. 가중치는 로컬에 내려받지 않았다.

- `real4367_diffusion_resume.pt` 5,639,403바이트에 모델과 옵티마이저, 난수, 정규화 상태를 보존했다.
- `real4367_diffusion_bin.pt` 1,570,301바이트에는 통에 물체를 넣는 지시의 임베딩을 반영했다. Kaggle에서 `torch.load(path, map_location="cpu", weights_only=True)`로 읽고 [Diffusion("rgb8")](../research/phase08_diffusion.py)에 `state_dict`를 엄격하게 로드한다. 전처리에는 함께 저장한 `stats`를 사용한다. 내보낸 파일로 추론하는 시험은 아직 진행하지 않았다.
- ACT와 BC는 아래 CPU 출력 6개를 재사용할 수 있다. 두 모델의 학습은 이번 실행에서 제외했다.

지표만 재집계하려면 다음 명령을 사용한다. [실험 이력](../EXPERIMENTS.md)과 [채택 근거](../DECISIONS.md)에 적용 범위를 기록했다.

```bash
kaggle kernels output geekdele/so101-diffusion-4367-offline/2 -p /tmp/so101-vault-v2 --file-pattern '^(.*/)?(progress[.]json|coverage[.]csv|alignment[.]json|blocks[.]jsonl|rank[01][.]jsonl|gpu[.]jsonl)$'
python3 research/phase09_vault_report.py /tmp/so101-vault-v2/real_diffusion_offline
```

## 재현 절차와 이전 실행 이력

### 수동 실행

프로젝트 루트에서 다음 명령으로 [실행 파일과 한국어 안내](../research/phase09_vault_manual.py)를 생성한다.

```bash
python3 research/phase09_vault_manual.py "$HOME/Downloads/SO101_3316"
```

이미 01을 실행했다면 위 명령 뒤에 `--keep-raw`를 붙여 01 파일을 보존한다. 새로 만든 02, 03 파일은 아직 실행하지 않은 구간부터 가져온다. 이미 실행 중인 Kaggle 셀에는 로컬 변경이 적용되지 않는다.

각각 **새 비공개 Kaggle 노트북**에서 File → Import Notebook으로 `.ipynb` 한 개를 선택한다. ZIP은 보관용이다. 새 02 CPU 구간은 입력 확인 후 **Save Version → Save & Run All**로 한 번 실행하는 것을 권장한다. 이미 직접 Run All을 누른 세션은 **Save Version → Quick Save → Advanced Settings → Save Output 켜기 → Save**로 보존한다. 두 방식을 연달아 쓰면 중복 실행될 수 있다. 저장한 버전의 Output 탭에서 기대한 파일을 확인한 뒤 세션을 종료한다. 03 GPU는 사용자가 직접 Run All 한다.

| 순서 | 파일 | 설정 | 완료 기준 |
|---|---|---|---|
| 01 | `01_SO101_Raw_CPU.ipynb` | CPU, Internet On | `Complete 290 290`과 `receipt.json`, 저장본 감사 결과 `anchor.json` |
| 02 | `02_SO101_Preprocess_CPU_01.ipynb`부터 `_06.ipynb`까지 | CPU, Internet Off | 각 노트북의 `VERIFIED interval` 끝값과 요청한 끝값 일치, `rgb4367/` 저장 |
| 03 | `03_SO101_Diffusion_GPU_3317.ipynb` | T4 × 2, Internet Off | 재로딩 후 `Verified`, Step 9,793, 2,465,943프레임, `real_diffusion_offline/` 저장 |

### 01 원본 확보

2026-12-19에 [01 v1](https://www.kaggle.com/code/geekdele/01-so101-raw-cpu/versions/1)의 `/kaggle/working/receipt.json`과 `anchor.json`을 확인했다. [비공개 원본 Dataset v1](https://www.kaggle.com/datasets/geekdele/so101-bench-real-av1-4367/versions/1)은 `ready` 상태다. [등록 대조 결과](../results/phase09-vault-v1/inventory.json)는 상단 230개와 손목 60개, 총 59,608,057,019바이트다. 전송 시 확인한 290건의 크기와 SHA-256이 고정 원본 목록과 일치했다. 등록 후에는 Dataset의 파일별 경로·크기와 전체 용량을 대조했다. 02는 읽는 원본의 해시를 다시 확인한다.

[원본 확보](../research/phase09_vault_send.py)는 고정된 290개 파일 중 이미 확보한 155개를 재사용한다. 처음 가져올 때는 기존 비공개 입력과 이번 작업에 할당한 업로드 권한이 필요하다. 권한이나 토큰을 실행 파일에 포함하지 않는다. `PARTIAL`이 나와도 출력을 저장한다. 저장한 노트북의 주소와 버전으로 영수증을 확인한다. 전체 성공 후 [소유자 등록 코드](../research/phase09_vault_publish.py)로 비공개 원본 Dataset을 등록하고 ready를 확인해야 다음 단계에 진입할 수 있다.

### 02 전처리

#### 첫 구간 저장본 검증과 복구

[1구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-01/versions/2)의 실행 화면과 `rgb4367/rgb-part-000.json`은 48블록 413,387프레임 검증을 기록했다. 38분 48초, 177.5프레임/초, 목록 자체를 제외한 49개 파일 9,335,946,500바이트다. 2026-12-19 20시 24분 KST 조회에서 0~24번 25개 파일은 HTTP 범위 응답의 전체 길이가 일치했다. 25~47번 23개와 `timeline.npz`는 보이지 않았다. 저장이 부분적으로 끝난 이유는 확인되지 않았다. [실행 측정과 저장 상태](../results/phase09-vault-v1/benchmark.json)를 구분한다.

[비공개 복구 v1](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-repair-01/versions/1)은 기존 1구간 Output과 두 Dataset을 연결해 실행 없이 등록했다. `/kaggle/working/rgb4367/`에 별도 결과를 만든다. 원본 목록 해시와 일치하는 입력에서 파일 크기와 SHA-256을 검증하며 복사한다. 재사용할 수 없는 블록만 AV1에서 생성해 기존 픽셀 해시와 오류 마스크를 대조한다. 기존 출력이 마운트되지 않으면 해당 구간 전체를 복원한다. 시계열도 재생성 후 기존 해시를 확인한다. 23개 블록의 최초 처리 시간 합은 1,121초로, 복사·검사·영상 경계 재디코딩과 저장 비용은 별도다.

[복구 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-repair-01/versions/2)의 코드 셀은 v1과 일치했다. 첫 실행의 목록과 일치하는 입력이 마운트되지 않아 비공개 원본 영상에서 48개 블록을 모두 다시 만들었다. 블록별 처리 시간의 합은 39분 33초였다. 업로드와 세션 준비 시간은 이 합계에서 제외했다.

2026-12-19 21시 07분 KST에 상태가 `COMPLETE`로 바뀌고 `/kaggle/working/rgb4367/`의 출력 50개를 확인했다. [저장 확인 기록](../results/phase09-vault-v1/benchmark.json)의 `repair_v2`는 560개 시연, 413,387프레임이다. 두 목록의 블록별 픽셀 해시, 시연 경계, 프레임 수, 오류 마스크와 49개 파일 해시가 일치했다. 원격 RGB 파일 48개와 시계열 파일 1개는 HTTP 범위 응답에서 전체 길이를 확인했다. 대용량 파일을 로컬로 내려받아 다시 해시하지 않았다. 03은 읽을 때 파일과 복원 픽셀을 검증한다.

다른 구간에서도 생성 당시 목록은 완전하지만 파일이 빠졌다면 그 버전에서 JSON 한 개만 받아 같은 방법을 적용할 수 있다.

```bash
kaggle kernels output geekdele/so101-cache-cpu-4367-part-01/2 --file-pattern '^(.*/)?rgb-part-000\.json$' --page-size 100 -p /tmp/so101-part01
python3 research/phase09_vault_manual.py ~/Downloads/SO101_3316 --repair /tmp/so101-part01/rgb4367/rgb-part-000.json
```

03에 1구간 입력으로는 검증한 복구 v2 하나만 연결한다. 부분 저장본과 복구본을 동시에 연결하면 중복 검사에서 중단한다.

첫 512프레임에서 무손실 차분 Zstd는 11.71 MB, NumPy는 37.75 MB였다. 순차 읽기는 각각 5,330 및 41,122프레임/초였다. Zarr는 라이브러리가 없어 측정하지 못했다. 이 결과는 페이지 캐시를 포함한 소규모 CPU 검사다. 실제 학습 처리량은 03에서 확인한다.

2026-12-19에 기존 첫 구간에서 `phase09_real_media`를 찾지 못해 전처리 함수 호출 전에 중단됐다. 당시 Kaggle 원본과 로컬 파일의 코드 셀은 일치했다. 실행 시 파일 상태나 셀 실행 순서는 확인할 수 없었다. 수정한 02와 03은 각각 실행 셀 하나에 필요한 소스와 영상 목록을 압축해 넣었다. 실행할 때 SHA-256과 파일 복원 결과를 확인하고 새 임시 폴더를 모듈 검색 경로 맨 앞에 추가한다. 모듈이 해당 폴더에서 로드되는지 확인한 뒤 기존 처리 코드를 호출한다. 01은 그대로 보존했다.

#### 2구간과 후속 CPU 노트북

2026-12-19 [2구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-02/versions/2)의 코드 셀은 사용자에게 전달한 파일과 일치했다. `/kaggle/working/rgb4367/`의 `rgb-part-048.json`과 48~95번 RGB 파일 48개를 확인했다. 저장 파일의 길이는 48개 모두 목록과 일치했다. 총 8,910,182,321바이트이며 목록 자체는 제외했다. 블록별 처리 시간 합은 39분 47초로, 세션 준비·업로드는 제외했다. 실제 파일의 전체 SHA-256은 03에서 읽을 때 검증한다.

[저장 확인 기록](../results/phase09-vault-v1/benchmark.json)의 2구간은 597개 시연 413,399프레임이다. 1구간 복구 v2와 합치면 블록 0~95와 시연 0~1,156이 연속이며 누적 826,786/2,465,943프레임(33.5%)이다. GPU 재개 지점은 97개 블록을 소비한 Step 3,316으로 유지한다. 전처리 진행률과 학습 진행률을 구분한다.

3구간의 최초 저장 요청은 HTTP 429로 중단됐다. 이후 [3구간 v1](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-03/versions/1) · [4구간 v1](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-04/versions/1) · [5구간 v1](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-05/versions/1) · [6구간 v1](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-06/versions/1)을 각각 비공개 CPU로 실행 없이 저장했다. 원본 데이터 두 개, GPU와 인터넷 비활성화, 실행 셀이 배포본과 일치하는지 확인했다. 각 구간을 한 번씩만 실행한다. `내장 파일 10개 검증 완료`는 소스 준비 단계다. 완료 여부는 구간 끝값과 저장된 결과로 판단한다.

#### 3구간과 학습 재개 지점

2026-12-19 [3구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-03/versions/2)에서 배포한 코드 셀과 실행본이 일치했다. `/kaggle/working/rgb4367/rgb-part-096.json`과 96~144번 RGB 49개를 확인했다. 949개 시연 411,910프레임이며 블록 처리 시간 합은 35분 9초다. 원격 파일 49개 모두 목록에 기록된 길이와 일치했다. RGB 용량은 9,172,006,552바이트다. 전체 파일 해시와 복원 픽셀은 학습 시 읽으면서 검증한다.

[누적 기록](../results/phase09-vault-v1/benchmark.json)의 0~144번 블록은 시연 0~2,105에 공백과 중복 없이 대응한다. 누적 1,238,696/2,465,943프레임(50.2%)이다. 96번 블록 끝에서 835,181프레임과 1,177개 시연을 확인했다. [Step 3,316 저장본](../results/phase09-vault-v1/anchor.json)의 다음 블록 97과 일치한다. 전체 289개 블록 확인 후 Step 3,317부터 재개한다. 실제 GPU 재개는 아직 검증하지 않았다.

#### 4구간 저장 확인

2026-12-19 [4구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-04/versions/2)의 실행 코드가 배포본과 일치했다. 145~192번 블록에 880개 시연, 404,981프레임이 포함됐다. 블록 처리 시간 합은 40분 52초였다. 실행 로그에 전처리 완료가 표시된 뒤에도 원격 출력은 한동안 일부만 보였다. 23시 29분 KST에 상태가 `COMPLETE`로 바뀐 뒤 `/kaggle/working/rgb4367/rgb-part-145.json`과 RGB 48개를 확인했다. RGB 파일 길이는 48개 모두 목록과 일치했고 합계는 8,828,477,158바이트다. 전체 파일 및 복원 픽셀 해시 대조는 03에서 읽을 때 수행한다.

[누적 검증 기록](../results/phase09-vault-v1/benchmark.json)에서 블록 0~192와 시연 0~2,985가 중복과 공백 없이 이어졌다. 누적 1,643,677/2,465,943프레임(66.7%)이며 시계열을 포함한 용량은 목록 파일을 제외하고 36,246,612,531바이트다. 5·6구간의 96블록, 822,266프레임이 남았다. GPU 학습은 재개하지 않았다.

#### 5구간 저장 확인

2026-12-20 [5구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-05/versions/2)의 코드 셀이 배포본과 일치했다. 193~240번 블록의 706개 시연과 410,477프레임을 처리했다. 블록별 처리 시간 합은 48분 8초다. Kaggle이 `COMPLETE`를 표시한 뒤 `/kaggle/working/rgb4367/rgb-part-193.json`과 RGB 48개를 확인했다. 원격 파일 길이는 48개 모두 목록과 일치했고 합계는 9,310,184,875바이트다. 실제 파일 및 복원 픽셀의 SHA-256은 학습 시 읽으면서 검증한다.

[누적 기록](../results/phase09-vault-v1/benchmark.json)에서 블록 0~240과 시연 0~3,691이 공백과 중복 없이 이어졌다. 누적 2,054,154/2,465,943프레임(83.3%)이며 목록을 제외한 RGB와 시계열 합계는 45,556,797,406바이트다. 6구간에서는 241~288번 블록의 675개 시연, 411,789프레임을 확인해야 한다. GPU 재개는 전체 캐시 확인 후 진행한다.

#### 6구간과 전체 저장 검증

2026-12-20 [6구간 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-06/versions/2)의 코드 셀이 배포본과 일치했다. 241~288번 RGB 파일 48개 모두 원격 파일 길이가 `/kaggle/working/rgb4367/rgb-part-241.json`과 일치했다. 이 구간의 블록 처리 시간 합은 49분 16초다.

| 학습용 CPU 출력 | 블록 | 시연 | 프레임 | 파일 길이 일치 수 |
|---|---:|---:|---:|---:|
| [복구 01 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-repair-01/versions/2) | 0~47 | 560 | 413,387 | 49/49 |
| [02 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-02/versions/2) | 48~95 | 597 | 413,399 | 48/48 |
| [03 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-03/versions/2) | 96~144 | 949 | 411,910 | 49/49 |
| [04 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-04/versions/2) | 145~192 | 880 | 404,981 | 48/48 |
| [05 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-05/versions/2) | 193~240 | 706 | 410,477 | 48/48 |
| [06 v2](https://www.kaggle.com/code/geekdele/so101-cache-cpu-4367-part-06/versions/2) | 241~288 | 675 | 411,789 | 48/48 |
| 합계 | 289개 | 4,367 | 2,465,943 | 290/290 |

[저장 기록](../results/phase09-vault-v1/benchmark.json)에서 시연과 블록의 경계가 연속이고 데이터 버전 및 저장 형식이 일치했다. RGB 289개, 시계열 1개와 목록 6개를 포함해 55,249,231,559바이트다. 블록 처리 시간 합은 약 4시간 13분이며 업로드와 세션 준비, 미채택 부분 저장본의 처리 비용은 제외했다. 관절 시점 수는 2,465,943이다. 원래의 카메라 오류 마스크를 유지하므로 두 영상이 유효한 시점 수는 학습 결과의 `coverage.csv`에서 별도 집계한다.

각 CPU 실행에서 압축을 풀어 원본 픽셀과 비교했다. 로컬에서는 원격 파일의 길이와 목록의 해시를 비교했다. 바이너리를 로컬에 받지 않았다. GPU에서 실제 읽을 블록은 압축 파일과 복원 픽셀의 해시를 다시 대조한다.

#### 구간별 실행 참고

목차 **02 · 전처리 진행률**에서 현재 구간의 블록 수, 검증을 마친 프레임 수, 처리 속도, 저장량과 남은 공간을 확인한다. [진행 표시](../research/phase09_vault_progress.py)는 노트북에서 2초마다 갱신하고 표시 기능이 없는 실행 환경에서는 30초 간격으로 로그를 남긴다. 상단·손목 카메라의 막대는 각 파일의 디코딩 상태다. 파일이 바뀌면 해당 막대만 다시 시작한다. 첫 블록 저장 후 구간 ETA를 남은 프레임 수 ÷ 시작 이후 평균 검증 속도로 계산한다. 다른 노트북의 진행량은 포함하지 않는다.

`geekdele/so101-bench-real-sample`과 `geekdele/so101-bench-real-av1-4367`을 연결한다. 6개 파일은 순서와 무관하며 각각의 저장 결과가 필요하다. [CPU 전처리](../research/phase09_vault_preprocess.py)의 시작 번호와 끝 번호는 아래와 같다. 끝 번호는 포함하지 않는다.

| 01 | 02 | 03 | 04 | 05 | 06 |
|---|---|---|---|---|---|
| 0~48 | 48~96 | 96~145 | 145~193 | 193~241 | 241~289 |

공간 부족으로 조기 종료되면 현재 출력을 저장하고 새 노트북에서 같은 파일의 START_BLOCK을 출력된 다음 번호로 설정한다. 최초 구간의 `timeline.npz`에는 관절·명령·시각·작업·시연과 카메라 유효 정보가 들어간다. 두 카메라의 RGB는 프레임마다 2 × 96 × 128 × 3바이트다. [무손실 코덱](../research/phase09_vault_codec.py)은 64프레임 단위로 첫 프레임과 후속 차분을 uint8 모듈러 연산으로 저장하고 복원 후 픽셀 해시를 확인한다. 최종 목록을 포함한 용량은 55.25 GB다.

### 03 재개와 후속 연구

[비공개 GPU v1](https://www.kaggle.com/code/geekdele/so101-diffusion-4367-offline/versions/1)은 `--no-run`으로 저장했고 다시 내려받은 코드와 8개 입력 이름, 인터넷 끄기, `NvidiaTeslaT4` 설정을 대조했다. 원격 메타데이터에 입력의 버전 번호가 생략되므로 실행 직전에 [고정한 입력 해시](../results/phase09-vault-v1/contract.json)를 재검사한다. 목록 6개와 시계열의 해시, 전체 파일 목록의 해시, 재개 체크포인트 해시가 다르면 분산 학습을 시작하지 않는다. v2에서 두 GPU의 처리량을 확인했다.

[생성기](../research/phase09_vault_manual.py)를 이용해 같은 입력을 지정한 노트북과 등록 메타데이터를 다시 만들 수 있다. 저장된 노트북을 실행하려면 이 단계는 생략한다.

```bash
python3 research/phase09_vault_manual.py ./experiments/so101-diffusion-4367-offline-v1 --offline
```

처음 97개 블록까지 835,181프레임과 3,316회 업데이트를 확인했다. 남은 192개 블록은 1,630,762프레임과 6,477회 업데이트다. 기존 세션 화면의 188.4프레임/초를 유지한다면 약 2시간 24분이다. [기존 마지막 정상 저장 시점](../results/phase09-vault-v1/baseline/summary.json)의 233.44프레임/초에는 후속 다운로드 정체 시간이 들어가지 않는다. 실제 재개 구간의 소요 시간은 약 26분 17초였다.

목차 **03 · 캐시 검증 진행률**에서 입력 목록에 있는 블록 수와 시계열·저장본 확인 단계를 본다. 목록 289개를 모두 확인한 다음에도 저장본 검사가 남는다. **03 · GPU 학습 진행률**의 [학습 화면](../research/phase09_resume_progress.py)은 누적 Step과 프레임, 실제 저장된 Step을 구분한다. 처리 속도와 ETA는 재개 후 새로 처리한 프레임을 기준으로 계산하며, 두 GPU의 처리 샘플 수, 대기 시간, 사용률과 VRAM을 함께 표시한다.

앞 표의 CPU 출력 6개와 원본 [v2](https://www.kaggle.com/code/geekdele/so101-phase09-real4367-diffusion/versions/2), 재개 [v4](https://www.kaggle.com/code/geekdele/so101-phase09-real4367-resume/versions/4)를 연결한다. [01의 체크포인트 확인값](../results/phase09-vault-v1/anchor.json)을 03에 내장해 01을 별도로 연결할 필요가 없다. [입력 확인](../research/phase09_vault_state.py) 단계에서 v4 해시, 버전별 동반 파일, 모델·옵티마이저, 학습 위치 및 시연별 사용량을 확인한다. [오프라인 로더](../research/phase09_vault_loader.py)는 289개 블록의 연속성과 크기를 검사하고 학습에 쓸 각 블록의 압축 파일과 복원 픽셀을 읽는 시점에 검증한다.

첫 재개 시 `Resume Step 3316`과 `Next Step 3317`을 확인한다. 다른 세션에서 다시 이어갈 때는 직전 03 Output도 추가한다. 목차의 학습 진행률에서 두 GPU의 처리량을 확인한다. 종료 후 `real4367_diffusion_resume.pt`와 최종 `real4367_diffusion_bin.pt`, `progress.json`, `coverage.csv`, `alignment.json` 및 양쪽 GPU의 기록을 점검한다. 전체 관절 프레임과 양쪽 영상이 유효한 프레임을 분리한다. [기존 실측](../results/phase09-vault-v1/baseline/summary.json)과 같은 구간 정의로 처리량을 비교한다. ACT·BC는 같은 전처리 자료를 재사용할 후속 학습 대상이다. 사전학습에는 기존 평가 시연도 포함되므로 일반화 성능을 판단할 때 새 독립 평가 자료를 사용한다.

## 확인 범위

[기본 소프트웨어 검사](../tests/test_phase09_vault.py)에는 배포 파일 생성, 기존 소스 해시, 누락·중복 구간 차단, 무손실 왕복이 포함된다. 이 검사만으로 Kaggle의 전처리 완료나 GPU 재개 성공을 판정하지 않는다.
