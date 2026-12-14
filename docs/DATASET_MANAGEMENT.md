# 데이터셋 영구 저장 및 재사용

## 권장 경로

`Hugging Face 고정 리비전 → Kaggle CPU Batch → 비공개 Notebook Output → Kaggle GPU 읽기 전용 입력`

`configs/datasets.yaml`은 원본 Hub 저장소, Git 커밋, 라이선스, 출력 상한, 게시 위치를 관리합니다. 현재 준비 후보는 `lerobot/so101_sim_blue_cube`의 `13510780bd0bd55b45d10dc6a14f0fb22d9e243f`입니다. 공개 Hub 메타데이터의 라이선스는 Apache-2.0입니다. 다운로드 전 Kaggle CPU가 해당 커밋의 라이선스를 다시 확인하고 원본 README와 NOTICE가 있으면 함께 보존하며 Apache-2.0 전문을 포함합니다. 다른 라이선스를 등록할 때는 허용 범위와 필수 고지 내용을 먼저 확인하고 게시기를 갱신합니다. [원본 데이터셋 카드](https://huggingface.co/datasets/lerobot/so101_sim_blue_cube/tree/13510780bd0bd55b45d10dc6a14f0fb22d9e243f), [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

| Notebook | 역할 | 자원 |
|---|---|---|
| `geekdele/so101-data-manager` | 고정 데이터 게시 | CPU |
| `geekdele/so101-robot-learning` | Phase 0 및 GPU 정책 학습 | T4 |
| `so101-evaluation` | Phase 2부터 비교 평가를 추가할 위치 | 평가 계획에 따라 결정 |
| `so101-preprocessing` | 향후 포맷 변환·분할 검증 도구를 추가할 위치 | 기본 CPU |

## 처음 게시

1. `make dataset-status`로 원격을 확인합니다. 정확한 상태 조회가 권한 오류를 반환하면 로그인 계정의 전체 Notebook 목록을 대조합니다. `NOT_LISTED_FOR_OWNER`일 때만 최초 생성 경로를 사용합니다. 기존 Notebook이 목록에 있는데 상태를 확인할 수 없으면 실행이 차단됩니다.
2. 처음에는 `make dataset-sync CREATE=1`로 CPU 계획을 확인하고, `make dataset-sync CREATE=1 EXECUTE=1`로 비공개 Notebook을 생성하며 실행합니다. 이미 있는 게시 Notebook에는 `CREATE=1`을 생략합니다.
3. `make monitor RUN=<run_id>`와 `make dataset-verify VERSION=<Kaggle 버전>`으로 결과와 매니페스트를 확인합니다.
4. `make dataset-mount CREATE=1 EXECUTE=1`로 별도의 비공개 오프라인 CPU Notebook을 처음 실행합니다. 같은 입력의 읽기 전용 권한, 전체 SHA-256, Parquet의 관절과 행동 샘플, 두 카메라의 AV1 영상 디코딩을 검사합니다.
5. 본학습은 Phase 0과 이후 연구 순서를 만족한 뒤 진행합니다.

CPU 게시기는 Hub 파일 목록에서 필요한 LeRobot v3 파일의 용량을 합산해 데이터셋 상한과 Kaggle 작업 디스크 여유를 확인합니다. 파일의 Git blob 해시 또는 LFS SHA-256과 크기를 원본 메타데이터와 대조합니다. 성공한 Notebook Output에는 `dataset-manifest.json`과 `lerobot-data/`가 남습니다. 동일 리비전의 확인된 매니페스트가 현재 출력에 있으면 `dataset-sync`가 재사용하며, 완료됐으나 검증하지 않은 버전은 먼저 검증하도록 표시합니다. 실패 원인을 수정한 뒤 `ATTEMPT=2 REPAIR="원인 및 수정 내용"`과 같이 다음 순번으로 재시도합니다. 같은 원인이 거듭 확인되면 자동 재시도를 중단합니다. [Kaggle Notebook Output 입력 지원](https://www.kaggle.com/docs/notebooks).

## 마운트와 선택적 Kaggle Dataset 승격

기본 연결은 공식 `kernel_sources`의 `owner/notebook` 형식입니다. 출처 slug만으로 리비전 고정을 가정하지 않습니다. 제출 전 최신 CPU 출력 매니페스트 SHA-256을 확인하고 GPU Notebook 내부에서 마운트된 매니페스트와 모든 파일을 다시 검증합니다. `/kaggle/input`의 경로는 Kaggle의 네임스페이스에 따라 다르므로 매니페스트로 유일한 입력을 찾아 `dataset.root`를 지정합니다. 쓰기 가능한 Hugging Face와 Arrow 캐시는 `/kaggle/temp`에 둡니다. 입력이 없거나 다르면 LeRobot 다운로드로 대체하지 않고 실패 처리합니다. [Kaggle 메타데이터 연결 방식](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md), [LeRobot Dataset 인자](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/configs/default.py).

Notebook Output에서 독립된 저장본이 필요하면 Kaggle UI로 해당 Output을 원본으로 골라 **Private Dataset**을 생성합니다. `dataset-manifest.json`과 `lerobot-data/` 구조를 유지합니다. 레지스트리의 `storage.kind`를 `private_dataset`, `storage.source`를 Dataset slug로 설정하고 현재 버전과 선택 내보내기한 작은 매니페스트를 `make dataset-verify VERSION=N MANIFEST=/path/to/dataset-manifest.json`으로 확인합니다. 이 모드는 `dataset_sources`로 마운트하며, 실행 전 현재 버전을 확인하고 마운트의 각 파일은 매니페스트와 대조합니다. Dataset 버전과 저장소의 사용량 상한은 계정 화면에서 확인합니다. [Kaggle Datasets](https://www.kaggle.com/docs/datasets).

Kaggle 비공개 Notebook Output 게시와 별도 오프라인 CPU 마운트는 통과했습니다. 독립된 Private Dataset 승격은 선택 경로입니다. 체크포인트 저장 방식은 [세션 운영](KAGGLE_SESSION_MANAGEMENT.md)에 정리했습니다.
