# 9q-c~e와 9r-b · 산출물 색인

[통합 결과](phase09_sight.md) · [안전 이동](phase09_sight_active.md) · [관측](phase09_sight_multi.md) · [경로](phase09_sight_motion.md) · [동결 모델](phase09_domain_probe.md)

## 비공개 실행과 보관 위치

다음은 저장 버전별 `/kaggle/working/` 출력이다. 600 Hz 원본과 모델은 Kaggle에 보존한다. 파일 해시와 라이브러리·센서 설정은 [9q](../results/phase09-sight-v1/runs.json)와 [9r-b](../results/phase09-domain-probe-v1/run.json)에 연결했다. 모델 출처는 [기존 명세](phase09_active_files.md)와 [체크포인트 해시](../results/phase09-domain-probe-v1/domain.json)를 따른다. 모든 실행은 CPU 비공개이며 인터넷·GPU·TPU를 비활성화했다. CLI로 남은 주간 GPU 시간을 확인할 수 없어 잔여량을 추정하지 않았다.

| 버전 | 실행과 출력 경로 |
|---|---|
|[sight-dev v1](https://www.kaggle.com/code/geekdele/so101-phase09-sight-dev/versions/1)|`/kaggle/working/{matrix,trials,events,plans,looks,readings}.csv`, `runtime.json`. 개발 원본은 dev1 접두어 |
|[v2](https://www.kaggle.com/code/geekdele/so101-phase09-sight-dev/versions/2)|`/kaggle/working/{trials,events,plans,looks,readings}.csv`, `runtime.json`, `replay.zip`. dev2 |
|[v3](https://www.kaggle.com/code/geekdele/so101-phase09-sight-dev/versions/3)|`/kaggle/working/{trials,events,plans,looks,readings}.csv`, `runtime.json`, `replay.zip`. dev3 중 link 10건 재생 |
|[v4](https://www.kaggle.com/code/geekdele/so101-phase09-sight-dev/versions/4)|`/kaggle/working/{trials,events,plans,looks,readings}.csv`, `runtime.json`, `full.zip` 600 Hz 원본, `replay.zip` 30 Hz 내보내기. 독립 평가·회귀·연장 |
|[v5](https://www.kaggle.com/code/geekdele/so101-phase09-sight-dev/versions/5)|`/kaggle/working/{trials,plans}.csv`, `runtime.json`, `probe_*_E.npz`. dev5 원인 분석 |
|[domain v2](https://www.kaggle.com/code/geekdele/so101-phase09-domain/versions/2)|`/kaggle/working/{bins,distribution,lags,periods,responses}.csv`, `domain.json`. 9d 이름 재사용을 확인했다. [v1](https://www.kaggle.com/code/geekdele/so101-phase09-domain/versions/1)은 보존했다. |

## 재현 순서

1. 각 버전의 정확한 실험은 `kaggle kernels pull geekdele/so101-phase09-sight-dev/4 -m -p <폴더>`처럼 표의 버전을 지정해 확인한다. v1~3은 중간 구현을 포함한다. 원래 출력 보존을 위해 새 비공개 CPU 사본에만 실행한다. 준비 코드는 `kaggle kernels pull geekdele/so101-phase09-goal-viewer/1 -m -p <템플릿>` 후 `.venv/bin/python research/phase09_sight_notebook.py <템플릿> <출력> sight-test`로 조립한다. v4는 이 코드로 재조립해 일치 여부를 확인했다. v5는 `sight-probe`, 신규 9r-b는 `domain-probe`다. `domain-v2`는 기존 제출본 로컬 대조용이다.
2. `kaggle kernels files`에서 버전·출력을 확인한다. `kaggle kernels output geekdele/so101-phase09-sight-dev/4 -p <작업폴더>/seout --file-pattern '^(trials|events|looks|plans|readings|runtime|replay)[.](csv|json|zip)$'`처럼 선별한다. 원본을 재묶을 경우 `<키>`에 제출본, `<키>src`에 내려받은 노트북과 메타데이터, `<키>out`에 결과와 `files.txt` 목록을 둔다. `phase09_sight_archive.py <작업폴더> <명세.json>`은 아래 대응표로 검증한다. v1과 v5는 ZIP 없이 처리한다.

```json
{"dev1":["sd1",1],"dev2":["sd2v",2],"dev3":["sd3",3],"test":["se",4],"dev5":["sd5",5]}
```

3. 저장소의 결과만으로 아래 분석과 검증을 다시 실행할 수 있다. MuJoCo 3.3.7과 SO-101 자산은 기존 [Viewer](phase09_range.md)와 공유한다. Ubuntu ROS 2 Jazzy를 로드하고 프로젝트 의존성과 rosbags, OpenCV, pandas를 경로에 둔다. 이 작업에서는 기존 로컬 시험용 패키지 경로 `/tmp/phase9m/bag`와 `/tmp/phase9m/pkgs`를 추가했다.

```bash
cd /home/rokey/SO101-Robot-Learning
.venv/bin/python research/phase09_sight_report.py
.venv/bin/python research/phase09_domain_report.py
source /opt/ros/jazzy/setup.bash
PYTHONPATH="scripts:$PYTHONPATH" .venv/bin/python -m unittest discover -s tests
.venv/bin/python research/phase09_sight_viewer.py --check
.venv/bin/python research/phase09_sight_viewer.py --seed 3144026 --policy E
```

실제 자동 테스트 247개와 635개 종료 자세를 확인했다. 신규 600, 과거 회귀 25, 별도 개발 10건이다. 연장 5개는 공식 시점까지 배열을 대조하고 별도 집계했다. 재생에는 30 Hz 기록을 쓰고 움직임을 재생성하지 않는다. `Space` 재생·일시정지, `1~5` A~E 전환, `O` 대표 사례, `R` 재시작, `X` 종료 시점, `B` 배치군, `A/S` 시드, `Y/N` 성공·실패, `G/L/V/P/J/H` 구간 이동, `T/-/=/I/W/F` 상단·양옆·정면·손목·자유 카메라, `[ ]` 속도다. `C`는 마지막 상단 관측의 팔·테두리 요약, `M`은 전달한 명령과 실제 관절 기록에서 구한 패드 중심 FK다. 이는 승인된 구간의 기록이며 거부된 후보 계획이나 실시간 정책 추론을 표시하지 않는다.

## 로컬 파일과 GitHub main

| 용도 | 로컬 절대 경로 | GitHub |
|---|---|---|
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/.gitignore` | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) |
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/AGENTS.md` | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md` | [CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) |
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/DESIGN.md` | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) |
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/README.md` | [README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md) |
| 연구 지침·기록 | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |
| 실물 검증 혼동행렬 | `/home/rokey/SO101-Robot-Learning/figures/phase09/domain_probe/confusion_real_val.png` | [confusion_real_val.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/domain_probe/confusion_real_val.png) |
| 합성 검증 혼동행렬 | `/home/rokey/SO101-Robot-Learning/figures/phase09/domain_probe/confusion_sim.png` | [confusion_sim.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/domain_probe/confusion_sim.png) |
| 실물·합성 분포 | `/home/rokey/SO101-Robot-Learning/figures/phase09/domain_probe/distributions.png` | [distributions.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/domain_probe/distributions.png) |
| 입력 기여도 | `/home/rokey/SO101-Robot-Learning/figures/phase09/domain_probe/sensitivity.png` | [sensitivity.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/domain_probe/sensitivity.png) |
| 물리 재생 기록 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/link.zip` | [link.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/link.zip) |
| 장애물 입력 비교 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/obstacles.png` | [obstacles.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/obstacles.png) |
| 3144026 가림 해소 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/occlusion.png` | [occlusion.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/occlusion.png) |
| 운반 후보 비교 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/planning.png` | [planning.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/planning.png) |
| 배치 성공률 지도 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/space.png` | [space.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/space.png) |
| 단계별 통과율 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/stages.png` | [stages.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/stages.png) |
| 물리 재생 기록 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/test1.zip` | [test1.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/test1.zip) |
| 물리 재생 기록 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/test2.zip` | [test2.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/test2.zip) |
| 물리 재생 기록 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/test3.zip` | [test3.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/test3.zip) |
| 카메라·회전 비교 | `/home/rokey/SO101-Robot-Learning/figures/phase09/sight/views.png` | [views.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/sight/views.png) |
| 6개 정책 진단 | `/home/rokey/SO101-Robot-Learning/reports/phase09_domain_probe.md` | [phase09_domain_probe.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_domain_probe.md) |
| 통합 평가·다중 관측 | `/home/rokey/SO101-Robot-Learning/reports/phase09_sight.md` | [phase09_sight.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_sight.md) |
| 능동 관측 | `/home/rokey/SO101-Robot-Learning/reports/phase09_sight_active.md` | [phase09_sight_active.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_sight_active.md) |
| 산출물 색인 | `/home/rokey/SO101-Robot-Learning/reports/phase09_sight_files.md` | [phase09_sight_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_sight_files.md) |
| 경로·간섭 | `/home/rokey/SO101-Robot-Learning/reports/phase09_sight_motion.md` | [phase09_sight_motion.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_sight_motion.md) |
| 카메라 융합 | `/home/rokey/SO101-Robot-Learning/reports/phase09_sight_multi.md` | [phase09_sight_multi.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_sight_multi.md) |
| 6개 정책 진단 | `/home/rokey/SO101-Robot-Learning/research/phase09_domain_probe.py` | [phase09_domain_probe.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_domain_probe.py) |
| 정렬 지표와 분포 | `/home/rokey/SO101-Robot-Learning/research/phase09_domain_report.py` | [phase09_domain_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_domain_report.py) |
| 하강 간섭 검사 | `/home/rokey/SO101-Robot-Learning/research/phase09_place_motion.py` | [phase09_place_motion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_place_motion.py) |
| 공통 재생 화면 | `/home/rokey/SO101-Robot-Learning/research/phase09_range_viewer.py` | [phase09_range_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_range_viewer.py) |
| 통합 평가·다중 관측 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight.py` | [phase09_sight.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight.py) |
| 원본 대조 및 재생 저장 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight_archive.py` | [phase09_sight_archive.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight_archive.py) |
| 실험과 저장 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight_eval.py` | [phase09_sight_eval.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight_eval.py) |
| 경로·간섭 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight_motion.py` | [phase09_sight_motion.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight_motion.py) |
| 비공개 CPU 구성 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight_notebook.py` | [phase09_sight_notebook.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight_notebook.py) |
| 시점별 장애물 대조 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight_probe.py` | [phase09_sight_probe.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight_probe.py) |
| 배치·분할 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight_protocol.py` | [phase09_sight_protocol.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight_protocol.py) |
| 대응 집계와 그래프 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight_report.py` | [phase09_sight_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight_report.py) |
| FSM 연결 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight_task.py` | [phase09_sight_task.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight_task.py) |
| MuJoCo 재생 | `/home/rokey/SO101-Robot-Learning/research/phase09_sight_viewer.py` | [phase09_sight_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_sight_viewer.py) |
| 정책별 집계 | `/home/rokey/SO101-Robot-Learning/results/phase09-domain-probe-v1/aggregate.csv` | [aggregate.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-domain-probe-v1/aggregate.csv) |
| 분포 구간 | `/home/rokey/SO101-Robot-Learning/results/phase09-domain-probe-v1/bins.csv` | [bins.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-domain-probe-v1/bins.csv) |
| 분포 거리 | `/home/rokey/SO101-Robot-Learning/results/phase09-domain-probe-v1/distribution.csv` | [distribution.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-domain-probe-v1/distribution.csv) |
| 모델 해시·입력 설정 | `/home/rokey/SO101-Robot-Learning/results/phase09-domain-probe-v1/domain.json` | [domain.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-domain-probe-v1/domain.json) |
| 축별 최적 시차 | `/home/rokey/SO101-Robot-Learning/results/phase09-domain-probe-v1/lag_minima.csv` | [lag_minima.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-domain-probe-v1/lag_minima.csv) |
| 시차 곡선 | `/home/rokey/SO101-Robot-Learning/results/phase09-domain-probe-v1/lags.csv` | [lags.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-domain-probe-v1/lags.csv) |
| 시기별 집게 출력 | `/home/rokey/SO101-Robot-Learning/results/phase09-domain-probe-v1/periods.csv` | [periods.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-domain-probe-v1/periods.csv) |
| 입력별 예측 대조 | `/home/rokey/SO101-Robot-Learning/results/phase09-domain-probe-v1/responses.csv` | [responses.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-domain-probe-v1/responses.csv) |
| 제출본과 출력 검증 | `/home/rokey/SO101-Robot-Learning/results/phase09-domain-probe-v1/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-domain-probe-v1/run.json) |
| 시간·오차 분포 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/costs.csv` | [costs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/costs.csv) |
| v1 상태 전이 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev1_events.csv` | [dev1_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev1_events.csv) |
| v1 관측 자세 승인 및 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev1_looks.csv` | [dev1_looks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev1_looks.csv) |
| v1 카메라 조건·음성 대조 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev1_matrix.csv` | [dev1_matrix.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev1_matrix.csv) |
| v1 후보별 경로 검사 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev1_plans.csv` | [dev1_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev1_plans.csv) |
| v1 카메라 판정 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev1_readings.csv` | [dev1_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev1_readings.csv) |
| v1 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev1_trials.csv` | [dev1_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev1_trials.csv) |
| v2 상태 전이 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev2_events.csv` | [dev2_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev2_events.csv) |
| v2 관측 자세 승인 및 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev2_looks.csv` | [dev2_looks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev2_looks.csv) |
| v2 후보별 경로 검사 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev2_plans.csv` | [dev2_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev2_plans.csv) |
| v2 카메라 판정 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev2_readings.csv` | [dev2_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev2_readings.csv) |
| v2 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev2_trials.csv` | [dev2_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev2_trials.csv) |
| v3 상태 전이 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev3_events.csv` | [dev3_events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev3_events.csv) |
| v3 관측 자세 승인 및 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev3_looks.csv` | [dev3_looks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev3_looks.csv) |
| v3 후보별 경로 검사 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev3_plans.csv` | [dev3_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev3_plans.csv) |
| v3 카메라 판정 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev3_readings.csv` | [dev3_readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev3_readings.csv) |
| v3 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev3_trials.csv` | [dev3_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev3_trials.csv) |
| v5 후보별 경로 검사 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev5_plans.csv` | [dev5_plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev5_plans.csv) |
| v5 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/dev5_trials.csv` | [dev5_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/dev5_trials.csv) |
| 개발 사례 재생 목록 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/development.csv` | [development.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/development.csv) |
| 시도별 판정·오차 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/diagnostics.csv` | [diagnostics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/diagnostics.csv) |
| 상태 전이 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/events.csv` | [events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/events.csv) |
| 실패 원인·시드 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/failures.csv` | [failures.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/failures.csv) |
| 관측 자세 승인 및 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/looks.csv` | [looks.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/looks.csv) |
| 동일 배치 양방향 전환 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/pairs.csv` | [pairs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/pairs.csv) |
| 후보별 경로 검사 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/plans.csv` | [plans.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/plans.csv) |
| 조건별 분모·신뢰구간 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/rates.csv` | [rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/rates.csv) |
| 카메라 판정 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/readings.csv` | [readings.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/readings.csv) |
| 버전·입력·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/runs.json` | [runs.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/runs.json) |
| 통합 요약 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/summary.json` | [summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/summary.json) |
| 단계별 비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/timing.csv` | [timing.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/timing.csv) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-sight-v1/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-sight-v1/trials.csv) |
| 입력·지표 검사 | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_domain_probe.py` | [test_phase09_domain_probe.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_domain_probe.py) |
| 물리 결과·재생 회귀 검사 | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_sight.py` | [test_phase09_sight.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_sight.py) |
