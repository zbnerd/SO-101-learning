# Phase 9n · 동결 정책과 합성 전문가 시연 파일

[상세 보고서](phase09_compare.md) · [판단 근거](../DECISIONS.md) · [실험 버전](../results/phase09-compare-v1/runs.json)

GitHub 링크는 main을 가리킨다. 연구 당시 상태는 이 색인을 처음 추가한 커밋에서 확인한다. 센서 원본과 가중치는 비공개 Kaggle에만 둔다.

## 저장소

| 용도 | 파일과 GitHub | 로컬 절대 경로 |
|---|---|---|
| 촬영 원본 제외 및 지표 허용 | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) | `/home/rokey/SO101-Robot-Learning/.gitignore` |
| 9n 실행·종료 범위 | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) | `/home/rokey/SO101-Robot-Learning/AGENTS.md` |
| 정적 큐브의 제어기별 수행 범위 | [CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) | `/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md` |
| 채택 및 보류 판단 | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` |
| 동일 배치 비교와 시연 수 효과 설계 | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) | `/home/rokey/SO101-Robot-Learning/DESIGN.md` |
| 실험별 조건과 성적 | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` |
| 검증 수준과 미해결 항목 | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` |
| 입력과 제어 권한 | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` |
| 진입점 | [README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) | `/home/rokey/SO101-Robot-Learning/README.md` |
| 연구 요약 | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` |
| 완료율, 종료 시각, 명령과 접촉 유형 | [comparison.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/compare/comparison.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/compare/comparison.png` |
| 후퇴 목표 오차, 속도와 관측 지연 | [withdraw.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/compare/withdraw.png) | `/home/rokey/SO101-Robot-Learning/figures/phase09/compare/withdraw.png` |
| 상세 연구 보고서 | [phase09_compare.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_compare.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_compare.md` |
| 전체 산출물 색인 | [phase09_compare_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_compare_files.md) | `/home/rokey/SO101-Robot-Learning/reports/phase09_compare_files.md` |
| 공통 채점과 9m 실행 | [phase09_compare.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_compare.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_compare.py` |
| 쌍 검증, 표·그래프 재생성 | [phase09_compare_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_compare_report.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_compare_report.py` |
| 전문가 시연 별도 기록 및 복원 검사 | [phase09_experts.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_experts.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_experts.py` |
| 중첩 분할과 입력·경계 검사 | [phase09_scale.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_scale.py` |
| 전체 입력 검사 및 사용자 실행 학습 코드 | [phase09_scale_gpu.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_scale_gpu.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_scale_gpu.py` |
| 후퇴 전문가 이력에서 단일 명령 비교 | [phase09_shadow.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_shadow.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_shadow.py` |
| 기존 정책과 감시 대조 | [phase09_transfer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_transfer.py) | `/home/rokey/SO101-Robot-Learning/research/phase09_transfer.py` |
| 개발 4건 FSM | [classic_check.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/classic_check.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/classic_check.csv` |
| 독립 30건 FSM | [classic_test.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/classic_test.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/classic_test.csv` |
| 학습에서 제외한 기록 진단 6건 | [expert_probe.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/expert_probe.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/expert_probe.csv` |
| 학습 후보 A와 탈락 이력 | [expert_train_a.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/expert_train_a.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/expert_train_a.csv` |
| 학습 후보 B와 탈락 이력 | [expert_train_b.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/expert_train_b.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/expert_train_b.csv` |
| 고정 검증 후보의 품질 및 파일 해시 | [expert_validation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/expert_validation.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/expert_validation.csv` |
| 개발 24회 학습 정책 | [frozen_check.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/frozen_check.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/frozen_check.csv` |
| 개발 가중치 및 런타임 | [frozen_check.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/frozen_check.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/frozen_check.json` |
| 독립 180회 학습 정책 | [frozen_test.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/frozen_test.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/frozen_test.csv` |
| Test 가중치 및 런타임 | [frozen_test.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/frozen_test.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/frozen_test.json` |
| 첫 명령 이전 지문으로 교정한 개발 대조 | [initial_audit.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/initial_audit.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/initial_audit.csv` |
| 개발 첫 24구간의 지문과 목표 변위 | [onset_check.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/onset_check.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/onset_check.csv` |
| Test 첫 24구간의 지문과 목표 변위 | [onset_test.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/onset_test.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/onset_test.csv` |
| 비공개 실행 버전, 유효 소스 차이, 입력과 결과 해시 | [runs.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/runs.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/runs.json` |
| 진단 표본 3+2개 순전파·기울기 검사 | [scale_check.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/scale_check.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/scale_check.json` |
| 현재각 유지의 전체·움직임 구간별 오차 | [scale_reference.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/scale_reference.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/scale_reference.json` |
| 후퇴 구간별 비용과 오차 | [shadow.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/shadow.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/shadow.csv` |
| 후퇴 시점별 단일 명령 채점 | [shadow_frames.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/shadow_frames.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/shadow_frames.csv` |
| 후퇴 모델별 비교 | [shadow_metrics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/shadow_metrics.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/shadow_metrics.csv` |
| 50·100개 학습과 고정 검증 집합 확인용 해시 | [splits.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/splits.json) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/splits.json` |
| 정지 사유와 최종 접촉 분류 | [stops.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/stops.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/stops.csv` |
| 통 모양별·전체 성적과 Wilson 구간 | [summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-compare-v1/summary.csv) | `/home/rokey/SO101-Robot-Learning/results/phase09-compare-v1/summary.csv` |
| 공통 지표, 시각·쌍과 분할 회귀 테스트 | [test_phase09_compare.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_compare.py) | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_compare.py` |

## 비공개 Kaggle 버전

아래 CPU 실행은 인터넷과 GPU를 끄고 실행했다. 제출본과 회수본의 모든 셀을 개행·양끝 공백 정리 후 비교했다. 같은 파일을 두 번 쓴 경우 마지막 쓰기를 유효 소스로 보았다. CPU 기본 위치는 `/kaggle/working/`이고 노트북에 포함한 Python은 `/kaggle/temp/so101_full/`에 쓴다. 출력이 있는 버전은 파일별 절대 경로를 아래에 적는다.

| 저장 버전 | 상태 | 출력 위치 |
|---|---|---|
| [expert-probe v1](https://www.kaggle.com/code/geekdele/so101-phase09-expert-probe/versions/1) | COMPLETE | `/kaggle/working/expert_probe.csv`<br>`/kaggle/working/episode_{seed}.npz` × 5개. 개별 파일명은 같은 버전 CSV의 file 열 |
| [classic-compare v1](https://www.kaggle.com/code/geekdele/so101-phase09-classic-compare/versions/1) | COMPLETE | `/kaggle/working/classic_check.csv` |
| [frozen-compare v1](https://www.kaggle.com/code/geekdele/so101-phase09-frozen-compare/versions/1) | ERROR | Diffusion 입력 누락. 저장 버전 로그 참조 |
| [frozen-compare v2](https://www.kaggle.com/code/geekdele/so101-phase09-frozen-compare/versions/2) | COMPLETE | `/kaggle/working/frozen_check.csv`<br>`/kaggle/working/frozen_check.json`<br>`/kaggle/working/onset_check.csv` |
| [classic-compare v2](https://www.kaggle.com/code/geekdele/so101-phase09-classic-compare/versions/2) | COMPLETE | `/kaggle/working/classic_check.csv` |
| [frozen-compare v3](https://www.kaggle.com/code/geekdele/so101-phase09-frozen-compare/versions/3) | COMPLETE | `/kaggle/working/frozen_check.csv`<br>`/kaggle/working/frozen_check.json`<br>`/kaggle/working/onset_check.csv` |
| [scale-check v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-check/versions/1) | COMPLETE | `/kaggle/working/scale_check.json` |
| [expert-validation v1](https://www.kaggle.com/code/geekdele/so101-phase09-expert-validation/versions/1) | COMPLETE | `/kaggle/working/expert_validation.csv`<br>`/kaggle/working/episode_{seed}.npz` × 13개. 개별 파일명은 같은 버전 CSV의 file 열 |
| [expert-train-a v1](https://www.kaggle.com/code/geekdele/so101-phase09-expert-train-a/versions/1) | COMPLETE | `/kaggle/working/expert_train_a.csv`<br>`/kaggle/working/episode_{seed}.npz` × 54개. 개별 파일명은 같은 버전 CSV의 file 열 |
| [expert-train-b v1](https://www.kaggle.com/code/geekdele/so101-phase09-expert-train-b/versions/1) | COMPLETE | `/kaggle/working/expert_train_b.csv`<br>`/kaggle/working/episode_{seed}.npz` × 54개. 개별 파일명은 같은 버전 CSV의 file 열 |
| [classic-compare v3](https://www.kaggle.com/code/geekdele/so101-phase09-classic-compare/versions/3) | COMPLETE | `/kaggle/working/classic_test.csv` |
| [frozen-compare v4](https://www.kaggle.com/code/geekdele/so101-phase09-frozen-compare/versions/4) | COMPLETE | `/kaggle/working/frozen_test.csv`<br>`/kaggle/working/frozen_test.json`<br>`/kaggle/working/onset_test.csv` |
| [withdraw-shadow v1](https://www.kaggle.com/code/geekdele/so101-phase09-withdraw-shadow/versions/1) | COMPLETE | `/kaggle/working/shadow.csv`<br>`/kaggle/working/shadow_frames.csv` |
| [scale-verify v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-verify/versions/1) | COMPLETE | `/kaggle/working/scale_reference.json`<br>`/kaggle/working/scale_verified.json` |
| [scale-gpu v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-gpu/versions/1) | NO_RUN | [사용자 Draft](https://www.kaggle.com/code/geekdele/so101-phase09-scale-gpu/edit) 실행 전. 예상 파일은 아래에 구분 |

- 초기 classic-compare v1, frozen-compare v2는 지문 교정 전이므로 Kaggle에 보존한다. 저장소의 개발 CSV는 각각 v2와 v3이다.
- 원본 분할과 에피소드별 파일 해시는 scale-verify의 `/kaggle/working/scale_verified.json`에 있다. 집계용 로컬 분할 요약에는 원본 순서와 해시를 함께 검증할 수 있는 지문을 남겼다.
- 사용자 GPU 실행 후 확인할 예상 경로는 `/kaggle/working/scale_gpu.json`, `/kaggle/working/scale_curves.png`와 `/kaggle/working/{bc,act,diffusion}_{50,100}.pt` 여섯 개다. 아직 학습 결과로 집계하지 않는다.
