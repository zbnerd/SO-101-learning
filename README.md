# SO-101 Robot Learning

실제 SO-101 관절 상태, 제어 명령과 카메라 영상으로 로봇 학습을 연구합니다. 기존 Kaggle 분석 노트북을 보존하고 Phase별 비공개 Kaggle 실행에서 전처리, 학습 및 평가를 수행합니다. 검증된 지표와 그래프는 로컬 연구 보고서와 연결합니다. [연구 진행 상황](RESEARCH_SUMMARY.md)

## 현재 실데이터 연구

CPU 실험은 Kaggle CLI에서 자동 실행합니다. GPU 실험은 Codex가 비공개 노트북을 실행 없이 저장하고 사용자가 웹 Draft에서 시작합니다. 저장된 출력의 지표와 그래프만 회수합니다. [실행 규칙](AGENTS.md) · [실험 기록](EXPERIMENTS.md) · [채택 근거](DECISIONS.md)

[Phase 4 Dynamics](reports/phase04_dynamics_model.md)는 웹 Draft v2를 회수해 검증했습니다. 재학습 없이 저장된 지표와 Kaggle 체크포인트를 사용합니다. [Phase 5 컴퓨터 비전](reports/phase05_computer_vision.md)에서 두 카메라의 동일 시점 관측을 비교합니다.

Phase 5d의 12회 학습과 고정 후보 Test 평가를 마쳤습니다. [검증 곡선](figures/phase05/validation_sensitivity.png)에서 시드별 차이를 확인할 수 있습니다. 원래의 학습과 Test를 다시 실행하지 않습니다.

Phase 5e·5f 영상 후보 8,408개의 마스크 복원과 추적 비교를 마쳤습니다. [Phase 6 행동 복제](reports/phase06_behavior_cloning.md)에서 21개 학습 결과를 회수하고 고정한 후보를 Test 4개 에피소드에서 비교했습니다. 관절 이력에 두 카메라를 더하자 전체 명령 RMSE는 4.80% 줄고 팔 5축 오차는 1.77% 늘었습니다.

[Phase 7 ACT](reports/phase07_act.md)에서는 두 T4의 24개 학습과 최종 Test 검증을 마쳤습니다. CVAE를 제거한 K=8 모델의 6시점 RMSE가 0.134659로 시점별 Ridge보다 1.89% 낮았습니다. 팔 오차는 6.51% 높아 Ridge도 유지합니다.

[Phase 8 Diffusion Policy](reports/phase08_diffusion_policy.md)의 CPU 입력과 복원 검사를 마쳤습니다. 다음 실행은 [Phase 8b 비공개 노트북 v1](https://www.kaggle.com/code/geekdele/so101-phase08-diffusion-gpu/edit)입니다. GPU 잔여량과 중복 실행 여부를 확인하고 웹 Draft에서 **GPU T4 x2 → Run All**을 한 번 실행합니다. 12개 결과와 학습 곡선을 확인한 뒤 **Save Version → Quick Save → Advanced Settings → Save Output**에서 이번 버전의 출력을 포함해 저장합니다. 체크포인트는 Kaggle에 유지합니다.

Phase 6~8은 단일 지시 영상 43개 에피소드로 진행하는 초기 검증입니다. [Phase 9](DESIGN.md)에서 데이터를 확장하고 BC·ACT·Diffusion Policy를 입력별 전체 유효 Train 시점으로 학습한 뒤 MuJoCo에서 작업 성공률을 비교합니다.

## 기존 시뮬레이션 스모크 도구

아래 명령은 과거 시뮬레이션 프로젝트의 운영 기록입니다. 현재 실데이터 연구는 위 절차를 따릅니다.

로컬 관리 도구는 Python 3.12 표준 라이브러리, GNU Make, 인증된 Kaggle CLI 2.2.5를 사용합니다.

```bash
make test
make quota
make status
make preflight
make smoke
make dataset-list
make dataset-sync
```

`make smoke`, `make submit`, `make resume`, `make dataset-sync`, `make dataset-mount`의 기본 동작은 Dry Run입니다. `EXECUTE=1`은 지속 권한과 최신 상태·예산 검사에 따라 Batch를 시작합니다. `CHECKED=1`은 별도로 확인한 웹 세션 상태를 기록하는 옵션입니다. `make preflight`는 조건을 충족하지 않으면 종료 코드 2를 반환합니다. 예산 초과, 결제, 영구 삭제, 비공개 산출물 공개, 핵심 설계 변경과 실기 제어는 사용자 승인 대상입니다.

```bash
make smoke LOCAL=1 LOCAL_OUT=results/local/phase0-recheck
make status RUN=phase0-smoke-001
make monitor RUN=phase0-smoke-001
make collect RUN=phase0-smoke-001
make report
```

로컬 스모크는 Python 가상환경에 버전이 고정된 의존성을 설치하고 시뮬레이터 소스와 메시만 받습니다. 모니터링과 수집은 제출에 성공해 생성된 버전별 영수증을 사용합니다.

| 문서 | 내용 |
|---|---|
| [DESIGN.md](DESIGN.md) | 원본 분석, 연구 단계, 평가 정의 |
| [AGENTS.md](AGENTS.md) | Kaggle 실행 및 한국어 연구 보고 원칙 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 관측 결과와 실험 추적 방법 |
| [DECISIONS.md](DECISIONS.md) | 알고리즘 비교 기준 및 채택 근거 |
| [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md) | 단계별 진행 상황과 보고서 |
| [세션 관리](docs/KAGGLE_SESSION_MANAGEMENT.md) | 승인, 예산, 장애 진단, 체크포인트와 재개 |
| [데이터 관리](docs/DATASET_MANAGEMENT.md) | CPU 게시, 데이터 재사용, 버전과 무결성 검증 |
