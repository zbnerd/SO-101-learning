# Kaggle 세션 운영

## 지원 인터페이스

Kaggle CLI 2.2.5에서 `kaggle quota --format json`, `kernels push -p ... --timeout ... --accelerator NvidiaTeslaT4`, 버전별 `status`·`logs`·`files`·`output`·`pull`을 확인했습니다. 실험 모니터링에는 `owner/notebook/version`을 사용합니다. 단발 로그와 스트리밍은 각각 `kaggle kernels logs owner/notebook/version`, `kaggle kernels logs owner/notebook/version --follow`입니다. `NvidiaTeslaT4`는 T4 두 장을 요청합니다. Phase 0에서 두 장을 확인하고 초기 ACT는 한 장만 사용합니다. [Kaggle Kernels CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), [가속기 메타데이터](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).

2.2.5의 CLI에서 계정의 모든 Interactive 세션 또는 버전 목록을 조회하는 명령은 확인되지 않았습니다. 이 프로젝트는 Batch로 운영합니다. 웹에서 별도 세션을 시작했다면 Kaggle의 **Active Events**에서 확인하고 종료합니다. `CHECKED=1`은 별도로 확인한 사실을 실행 기록에 남깁니다. 스크립트는 Notebook의 현재 Batch와 미수집 로컬 제출 영수증의 정확한 버전을 조회합니다. 조회 실패 및 알 수 없는 상태에서는 제출이 차단됩니다. 동일 체크아웃의 제출은 파일 잠금으로 직렬화됩니다. 확인 뒤에는 같은 계정의 다른 탭이나 머신에서도 제출을 시작하지 않습니다. [Kaggle GPU 절약 및 세션 관리](https://www.kaggle.com/docs/efficient-gpu-usage), [버전 목록 CLI 기능 요청](https://github.com/Kaggle/kaggle-cli/issues/1070).

### 취소

공식 Kaggle SDK와 Kaggle MCP 문서에는 취소 인터페이스가 있습니다. 설치된 CLI의 `kernels --help`에는 취소 명령이 없으며, 이 하네스는 웹에서 종료합니다. Notebook 편집기의 세션 표시에서 **Stop Session**을 사용하거나 **Active Events**에서 Interactive 세션을 중지합니다. Batch는 해당 Notebook의 **Versions**에서 대기 또는 실행 중인 버전의 **Cancel Run**을 사용합니다. 종료 요청 후 `make status TARGET=owner/notebook/version`에서 `CANCEL_ACKNOWLEDGED` 등 종료 상태를 확인합니다. `kernels delete`는 Notebook 자체를 삭제하는 명령입니다. [Kaggle SDK 취소 및 CLI 기능 요청](https://github.com/Kaggle/kaggle-cli/issues/1172), [Kaggle MCP](https://www.kaggle.com/docs/mcp), [Kaggle 세션 시작·종료 UI](https://www.kaggle.com/product-feedback/152669).

## 실행 절차

1. `make quota`로 GPU·TPU 사용량과 KST 초기화 시각을 조회합니다. 현재 값은 Kaggle의 JSON 응답을 사용합니다.
2. `make preflight CONFIG=...` 또는 `make smoke`로 계산된 예산, Batch 상태, 계획 SHA-256을 확인합니다. `make smoke`는 기본 Dry Run입니다.
3. 예산 안의 정상 실험을 `make submit CONFIG=... EXECUTE=1`로 시작합니다. 작업별 승인은 생략하며 제출 직전에 상태와 할당량을 다시 읽고 페이로드 해시를 남깁니다. 초기 GPU 스모크는 600초를 넘기지 않습니다.
4. `make monitor RUN=<run_id>`는 상태 전이를 기록하고, 종료 시 소형 산출물과 로그를 수집해 실패 원인과 전후 quota를 보고합니다. `scripts/logs.sh owner/notebook/version --follow`로 실행 중 로그를 볼 수 있습니다.
5. `make collect RUN=<run_id>`와 `make report RUN=<run_id>`로 기록을 확인합니다. 과금 반영이 늦으면 계정에 다른 GPU 작업이 없을 때 `make collect RUN=<run_id> REFRESH_QUOTA=1`로 다시 조회합니다.

`QUEUED`, `RUNNING`, `CANCEL_REQUESTED`는 활성 상태입니다. `COMPLETE`, `ERROR`, `CANCEL_ACKNOWLEDGED`에서 수집을 시도하며, `NEW_SCRIPT`는 실행 전 상태입니다. 상태 확인은 연속 세 번 실패하면 종료합니다. 재시도는 동일 작업의 종료 및 실패 원인이 확인된 경우에만 합니다. 구현을 고친 뒤 다음 순번의 실행 ID와 `REPAIR="원인 및 수정 내용"`을 사용합니다. 하네스는 실패 서명, 수정 여부와 최대 3회 한도를 검사합니다.

## 시간과 예산

| 종류 | 제한 |
|---|---:|
| Smoke Test | 10분 |
| 시뮬레이션 검증 | 20분 |
| 모델 추론 평가 | 30분 |
| 소규모 학습 | 1시간 |
| 중간 규모 학습 | 3시간 |
| 본학습 | 6시간 |

전체 GPU 주간 할당량의 10%를 남겨 현재 잔여량에서 항상 복구 여유를 확보합니다. 초기 예산은 T4 두 장에 대해 최악의 차감 가정으로 실행 시간의 두 배를 적용합니다. 성공한 동일 종류·프로필·가속기 작업의 중앙값으로 예상 런타임을 업데이트하고, 제출 판단에는 최대 실행 시간으로 계산한 예산을 씁니다. GPU 예상 잔여량과 최악의 경우 잔여량을 모두 표시합니다.

같은 초기화 주기 내의 GPU 사용량 차이와 Notebook 런타임을 기록합니다. CLI quota는 0.01시간 단위이며, 계정 단위 사용량에는 다른 작업, 반영 지연 및 Kaggle 준비 시간이 포함될 수 있습니다. 차감 방식을 검증할 때는 다른 GPU 작업 없이 전후 샘플을 여러 번 채집하고, 1배와 2배 가설을 오차 구간과 함께 비교합니다. 정책에 반영할 때까지 예산에는 두 장 기준을 사용합니다.

## 장애와 복구

| 관측 | 대응 |
|---|---|
| 예약 또는 대기 | 기존 Batch 버전과 Active Events 확인 |
| CLI 인증/권한 또는 불명확한 상태 | 인증, 대상 slug, 버전 및 계정 권한 확인 |
| 제출 요청 후 결과 불명확 | 버전을 UI에서 확인하고 `python3 scripts/status.py --run <run_id> --adopt-version <version>`으로 원본 페이로드와 대조 |
| CUDA OOM | 로그와 사용 메모리 확인 후 더 작은 배치로 새 실험 계획 |
| 비정상 loss/gradient | 데이터와 입력 정규화 및 이전 정상 체크포인트 확인 |
| 데이터 손상/권한 | 게시 버전과 매니페스트 비교 후 CPU 게시 또는 입력을 점검 |
| 종료 시각 접근 | ACT는 240초 전에 다음 가능한 단계에서 체크포인트를 게시하고 일시중지 |

Push 요청이 Kaggle에서 거절됐고 새 버전이 생성되지 않았음이 확인되면, 감사 기록을 보관한 채 해당 `experiments/<run_id>` 디렉터리를 `experiments/archive/`로 이동해 잠금을 해소합니다. 확인 없이 미결 영수증을 지우면 중복 제출이 발생할 수 있습니다.

## 체크포인트

Phase 0-D의 100스텝 스모크는 비공개 Kaggle 출력으로 체크포인트를 게시하고 전용 새 GPU Notebook에서 복구합니다. 복구 작업은 스텝 100 및 AdamW 상태를 대조한 뒤 스텝 101을 실행합니다. 두 작업 모두 10분 제한을 사용하고, 로컬에는 체크포인트 매니페스트 포인터만 수집합니다.

본학습 전에 사용자 소유의 비공개 Hugging Face 모델 저장소를 준비하고 Notebook에 해당 저장소에만 쓰기 권한이 있는 `HF_CHECKPOINT_TOKEN`을 Kaggle Secrets로 연결합니다. [Kaggle Secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), [Hugging Face 파일 업로드](https://huggingface.co/docs/huggingface_hub/en/guides/upload).

ACT는 LeRobot 형식에 모델, 프로세서, Optimizer, 학습 스텝, RNG 및 구성된 Scheduler를 저장합니다. 각 체크포인트를 별도 커밋으로 게시하고 서버 파일 크기와 해시를 대조한 다음 소형 포인터를 기록합니다. 강제 종료나 일시적 출력 손실 시 비공개 저장소의 이전 검증 커밋과 로그의 `CHECKPOINT` 항목으로 복구합니다. 데이터로더의 순회 위치까지 재현되는 것은 보장되지 않습니다. [LeRobot 체크포인트 소스](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/utils/train_utils.py).

```bash
make resume CONFIG=configs/next-act.json FROM=phase3-act-001
make resume CONFIG=configs/next-act.json CHECKPOINT=path/to/checkpoint.json
```

새 설정에는 새로운 ID와 저장 스텝보다 큰 목표 총 스텝이 필요합니다. 재개는 별도 Batch입니다. `EXECUTE=1`로 실행하고 첫 Phase 0-D 복구 Notebook에는 `CREATE=1`을 함께 사용합니다. 스모크는 고정된 Notebook Output을 마운트하고, 본학습은 HF의 고정 커밋을 사용합니다. 파일 해시와 학습 설정을 검증한 뒤 재개합니다.
