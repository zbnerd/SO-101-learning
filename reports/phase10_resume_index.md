# Phase 10.2 · 실물 학습 복구 산출물

[실측과 한계](phase10_resume.md) · [기존 입력과 파일럿](phase10_full_index.md)

## 비공개 Kaggle

|용도|버전|위치 및 내용|
|---|---|---|
|중단 저장|[Full-Real v2](https://www.kaggle.com/code/geekdele/so101-rpl-full-real/versions/2)|/kaggle/working/rpl_full_real/ 아래 labels, history.jsonl, inventory.json, progress.json, resume-0.pt, resume-1.pt, label.log, train.log|
|검사|[Resume-Audit v1](https://www.kaggle.com/code/geekdele/so101-rpl-resume-audit/versions/1)|/kaggle/working/audit.json|
|재개|[Full-Continue v1](https://www.kaggle.com/code/geekdele/so101-rpl-full-continue/versions/1)|/kaggle/working/rpl_full_real/ 아래 기존 자료와 recovery.json, 재시도 시 precision.jsonl, 완료 시 best.pt, final.pt 예정|
|검수 표본|[Review-Parent v1](https://www.kaggle.com/code/geekdele/so101-rpl-review-parent/versions/1)|/kaggle/working/review/ 아래 blind.csv, key.csv, counts.json, sample-0000.png~sample-0335.png|
|합성 자료|[Mix-Bank v1](https://www.kaggle.com/code/geekdele/so101-rpl-mix-bank/versions/1)|/kaggle/working/ 아래 bank.csv, bank_info.json, mix_bank/ 아래 sensor·teacher NPZ 72쌍|

## 로컬 및 GitHub

실물 영상·마스크·검수 키·가중치는 Kaggle에서만 보관한다.

|용도|GitHub|로컬 절대 경로|
|---|---|---|
|연구 기록|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|
|연구 기록|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|
|연구 기록|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|
|연구 기록|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|
|연구 기록|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|
|연구 기록|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|
|연구 기록|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|
|저장 손실과 사용량|[full_partial.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase10/rpl/full_partial.png)|`/home/rokey/SO101-Robot-Learning/figures/phase10/rpl/full_partial.png`|
|연구 기록|[phase10_full.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_full.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_full.md`|
|연구 기록|[phase10_resume.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_resume.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_resume.md`|
|연구 기록|[phase10_resume_index.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase10_resume_index.md)|`/home/rokey/SO101-Robot-Learning/reports/phase10_resume_index.md`|
|등록본 재현|[phase10_full_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_book.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_book.py`|
|저장본 무결성|[phase10_full_receipt.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_receipt.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_receipt.py`|
|검수 후보 추출|[phase10_full_review.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_review.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_review.py`|
|진행률과 서명 확인|[phase10_full_saved.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_saved.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_saved.py`|
|분산 학습|[phase10_full_train.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_full_train.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_full_train.py`|
|양쪽 GPU 재시도|[phase10_resume_amp.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_resume_amp.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_resume_amp.py`|
|CPU 원격 검사|[phase10_resume_audit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_resume_audit.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_resume_audit.py`|
|노트북 생성|[phase10_resume_book.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_resume_book.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_resume_book.py`|
|곡선과 자료 집계|[phase10_resume_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_resume_report.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_resume_report.py`|
|부모 저장본 확인|[phase10_resume_stage.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_resume_stage.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_resume_stage.py`|
|원격 자료 대조|[phase10_rpl_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_collect.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_collect.py`|
|이전 코드 고정|[phase10_rpl_draft.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase10_rpl_draft.py)|`/home/rokey/SO101-Robot-Learning/research/phase10_rpl_draft.py`|
|full-continue 집계·증빙|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-continue/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-continue/run.json`|
|full-real-v2 집계·증빙|[counts.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-real-v2/counts.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-real-v2/counts.csv`|
|full-real-v2 집계·증빙|[curve.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-real-v2/curve.csv)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-real-v2/curve.csv`|
|full-real-v2 집계·증빙|[history.jsonl](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-real-v2/history.jsonl)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-real-v2/history.jsonl`|
|full-real-v2 집계·증빙|[inventory.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-real-v2/inventory.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-real-v2/inventory.json`|
|full-real-v2 집계·증빙|[progress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-real-v2/progress.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-real-v2/progress.json`|
|full-real-v2 집계·증빙|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/full-real-v2/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/full-real-v2/run.json`|
|mix-bank 집계·증빙|[bank_info.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-bank/bank_info.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-bank/bank_info.json`|
|mix-bank 집계·증빙|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/mix-bank/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/mix-bank/run.json`|
|resume-audit 집계·증빙|[audit.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/resume-audit/audit.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/resume-audit/audit.json`|
|resume-audit 집계·증빙|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/resume-audit/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/resume-audit/run.json`|
|review-parent 집계·증빙|[counts.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/review-parent/counts.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/review-parent/counts.json`|
|review-parent 집계·증빙|[run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase10-rpl-v1/review-parent/run.json)|`/home/rokey/SO101-Robot-Learning/results/phase10-rpl-v1/review-parent/run.json`|
|수치 이상 회귀 검사|[test_phase10_resume.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase10_resume.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase10_resume.py`|
