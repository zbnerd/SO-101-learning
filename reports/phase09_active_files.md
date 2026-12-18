# Phase 9q·9r 실행 기록과 산출물

[자기 가림 대조](phase09_active.md) · [실물·합성 가중치 비교](phase09_source_audit.md) · [실험 판단](../DECISIONS.md)

## 실행 위치

| 용도 | 비공개 Kaggle 저장본 | 원격 경로 |
|---|---|---|
| 9q 관측 | [active-view v1](https://www.kaggle.com/code/geekdele/so101-phase09-active-view/versions/1) | `/kaggle/working/views.csv`, `/kaggle/working/protocol.json` |
| 9r 실물 정책 후퇴 근거 | [withdraw-shadow v1](https://www.kaggle.com/code/geekdele/so101-phase09-withdraw-shadow/versions/1) | `/kaggle/working/shadow.csv`, `/kaggle/working/shadow_frames.csv` |
| 9r 합성 정책 후퇴 근거 | [scale-shadow v1](https://www.kaggle.com/code/geekdele/so101-phase09-scale-shadow/versions/1) | `/kaggle/working/scale_shadow.csv` |
| 기존 합성 전문가 검증 시연 | [expert-validation v1](https://www.kaggle.com/code/geekdele/so101-phase09-expert-validation/versions/1) | `/kaggle/working/expert_validation.csv` 및 해당 시연 NPZ |
| 합성 가중치·원본 분할 | [scale-gpu v2](https://www.kaggle.com/code/geekdele/so101-phase09-scale-gpu/versions/2) | `/kaggle/working/scale_gpu.json` 및 체크포인트 |
| 실물 BC | [bc-hybrid v2](https://www.kaggle.com/code/geekdele/so101-phase09-bc-hybrid/versions/2) | `/kaggle/working/video_bc_best.pt`, `/kaggle/working/policy.json` |
| 실물 ACT | [act-gpu v2](https://www.kaggle.com/code/geekdele/so101-phase07-act-gpu/versions/2) | `/kaggle/working/no_cvae_43.pt` |
| 실물 Diffusion | [diffusion-epochs v2](https://www.kaggle.com/code/geekdele/so101-phase09-diffusion-epochs/versions/2) | `/kaggle/working/epoch_29.pt` |
| 9r 전체 Validation 동결 대조 | [source-audit v1](https://www.kaggle.com/code/geekdele/so101-phase09-source-audit/versions/1) | `/kaggle/working/episode_errors.csv`, `/kaggle/working/source_audit.json` |

9r도 제출본과 저장본 100개 셀의 소스와 설정, 입력 목록이 일치했다. 9q는 비공개 CPU, 외부 인터넷 비활성, 작업자 3개, Python 3.13.18, NumPy 2.1.3, MuJoCo 3.3.7이다. 제출 소스와 다시 받은 저장본의 셀별 소스 문자열 양끝 공백을 정리해 순서와 내용 103건 일치, 입력 소스와 실행 설정 일치, 출력 두 파일의 SHA-256을 확인했다. 원본 영상·모델은 Kaggle에 보존한다. 이번에 GPU를 사용하지 않았다. 주간 GPU 잔량은 확인하지 못했다.

## 재현

저장한 실험을 중복 제출할 필요 없이 저장소의 CSV에서 지표와 그래프를 재생성할 수 있다. 프로젝트 루트에서 다음을 실행한다. 그림을 만들 때 한국어 글꼴이 필요하다.

```bash
.venv/bin/python research/phase09_active_report.py
.venv/bin/python research/phase09_active_plots.py
.venv/bin/python -m unittest discover -s tests -p test_phase09_active.py
```

신규 실행을 준비할 때만 아래 절차를 사용한다. [기존 템플릿](https://www.kaggle.com/code/geekdele/so101-phase09-goal-viewer/versions/1)을 읽고 이 커밋의 연구 소스를 삽입한다. 생성 위치는 저장소 밖의 임시 폴더다. 데이터와 가중치는 원격 입력으로 연결한다.

```bash
work=$(mktemp -d)
kaggle kernels pull geekdele/so101-phase09-goal-viewer/1 -m -p "$work/base"
.venv/bin/python research/phase09_active_notebook.py "$work/base" "$work/q" active-view
.venv/bin/python research/phase09_active_notebook.py "$work/base" "$work/r" source-audit
kaggle kernels list --mine --sort-by dateRun --page-size 5
```

실행 대상과 중복 여부를 확인하고 기존 버전을 보존한다. 실행할 폴더에 대해 `kaggle kernels push -p "$work/q"` 또는 `kaggle kernels push -p "$work/r"`를 사용한다. `kaggle kernels status`와 `kaggle kernels files`를 확인한 뒤 버전을 지정해 출력을 회수한다. 예를 들어 `kaggle kernels output geekdele/so101-phase09-active-view/1 -p "$work/out" --file-pattern '.*\.(csv|json)$'`로 관측 지표를 받을 수 있다. 실물 모델의 저장 위치는 [기존 실험 색인](phase09_compare_files.md)에 연결했다. 9r 전체 비교 지표는 출처·분할 지문과 시연별 원소 수를 대조한 후에만 집계한다.

## 이번 변경 파일

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 원본·가중치 제외 | `/home/rokey/SO101-Robot-Learning/.gitignore` | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) |
| 9q·9r 운영 범위 | `/home/rokey/SO101-Robot-Learning/AGENTS.md` | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| 기능별 근거 | `/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md` | [CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) |
| 채택 판단 | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| 가설과 비교 설계 | `/home/rokey/SO101-Robot-Learning/DESIGN.md` | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| 실험 이력 | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| 미연결 항목 | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| 관측·정책 입력 경계 | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) |
| 시작 안내 | `/home/rokey/SO101-Robot-Learning/README.md` | [README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) |
| 진척도 | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |
| 통 위치와 형상별 경계 | `/home/rokey/SO101-Robot-Learning/figures/phase09/active/boundary.png` | [boundary.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/active/boundary.png) |
| 시점별 이득과 손실 | `/home/rokey/SO101-Robot-Learning/figures/phase09/active/paired.png` | [paired.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/active/paired.png) |
| 전체와 폐쇄 구간 오차 | `/home/rokey/SO101-Robot-Learning/figures/phase09/source_audit/errors.png` | [errors.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/source_audit/errors.png) |
| 학습 출처와 후퇴 오차 | `/home/rokey/SO101-Robot-Learning/figures/phase09/source_audit/withdrawal.png` | [withdrawal.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/source_audit/withdrawal.png) |
| 9q 상세 보고서 | `/home/rokey/SO101-Robot-Learning/reports/phase09_active.md` | [phase09_active.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_active.md) |
| 실행·경로 색인 | `/home/rokey/SO101-Robot-Learning/reports/phase09_active_files.md` | [phase09_active_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_active_files.md) |
| 9r 상세 보고서 | `/home/rokey/SO101-Robot-Learning/reports/phase09_source_audit.md` | [phase09_source_audit.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_source_audit.md) |
| Kaggle 관측 비교 | `/home/rokey/SO101-Robot-Learning/research/phase09_active.py` | [phase09_active.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_active.py) |
| 배치·관측 조건 | `/home/rokey/SO101-Robot-Learning/research/phase09_active_layout.py` | [phase09_active_layout.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_active_layout.py) |
| 비공개 CPU 노트북 생성 | `/home/rokey/SO101-Robot-Learning/research/phase09_active_notebook.py` | [phase09_active_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_active_notebook.py) |
| 그림 생성 | `/home/rokey/SO101-Robot-Learning/research/phase09_active_plots.py` | [phase09_active_plots.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_active_plots.py) |
| 대응 비교·회귀 검증 | `/home/rokey/SO101-Robot-Learning/research/phase09_active_report.py` | [phase09_active_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_active_report.py) |
| 동결 정책 전체 시연 비교 코드 | `/home/rokey/SO101-Robot-Learning/research/phase09_source_audit.py` | [phase09_source_audit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_source_audit.py) |
| 시점별 대응 결과 | `/home/rokey/SO101-Robot-Learning/results/phase09-active-v1/paired.csv` | [paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-active-v1/paired.csv) |
| 해상도·잡음·버전 | `/home/rokey/SO101-Robot-Learning/results/phase09-active-v1/protocol.json` | [protocol.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-active-v1/protocol.json) |
| 기록 지문·입력 출처 | `/home/rokey/SO101-Robot-Learning/results/phase09-active-v1/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-active-v1/run.json) |
| 재촬영과 가림 픽셀 | `/home/rokey/SO101-Robot-Learning/results/phase09-active-v1/summary.json` | [summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-active-v1/summary.json) |
| 125mm 규칙과 신뢰구간 | `/home/rokey/SO101-Robot-Learning/results/phase09-active-v1/threshold.csv` | [threshold.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-active-v1/threshold.csv) |
| 관측 개별 기록 | `/home/rokey/SO101-Robot-Learning/results/phase09-active-v1/views.csv` | [views.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-active-v1/views.csv) |
| 시연별 오차 제곱합·원소 수 | `/home/rokey/SO101-Robot-Learning/results/phase09-source-audit-v1/episode_errors.csv` | [episode_errors.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-source-audit-v1/episode_errors.csv) |
| 여섯 체크포인트 지문 | `/home/rokey/SO101-Robot-Learning/results/phase09-source-audit-v1/lineage.csv` | [lineage.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-source-audit-v1/lineage.csv) |
| 기록 지문·입력 출처 | `/home/rokey/SO101-Robot-Learning/results/phase09-source-audit-v1/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-source-audit-v1/run.json) |
| 7개 방식 합산 RMSE | `/home/rokey/SO101-Robot-Learning/results/phase09-source-audit-v1/scores.csv` | [scores.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-source-audit-v1/scores.csv) |
| 보정·시연·모델 지문 | `/home/rokey/SO101-Robot-Learning/results/phase09-source-audit-v1/source_audit.json` | [source_audit.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-source-audit-v1/source_audit.json) |
| 후퇴 시드별 기록 | `/home/rokey/SO101-Robot-Learning/results/phase09-source-audit-v1/withdrawal.csv` | [withdrawal.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-source-audit-v1/withdrawal.csv) |
| 후퇴 구간 합산 RMSE | `/home/rokey/SO101-Robot-Learning/results/phase09-source-audit-v1/withdrawal_summary.csv` | [withdrawal_summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-source-audit-v1/withdrawal_summary.csv) |
| 자동 회귀 테스트 | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_active.py` | [test_phase09_active.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_active.py) |
