# Phase 9j · 실행 버전과 파일 색인

[상세 결과](phase09_lift.md) · [결정](../DECISIONS.md) · [물체별 진입 판단](../CAPABILITY_MATRIX.md)

## 비공개 Kaggle CPU

[9i v6 원본](https://www.kaggle.com/code/geekdele/so101-phase09-cube-contact/versions/6)을 보존한 채 새 노트북을 만들었다. 입력은 geekdele 계정의 so101-phase09-scene-check, so101-phase09-region-test, so101-phase09-stable-reach 출력이다. 모델, 물리 자산과 원본 시계열은 원격에 둔다. [versions.json](../results/phase09-lift-v1/versions.json)에 제출본과 회수본의 셀 수, 셀별 양끝 공백을 제거한 source를 LF로 이은 UTF-8 SHA-256, 입력·컨테이너와 출력 해시를 기록했다. 실행 시 작성된 Python 파일 해시는 각 분할 JSON에 있다.

- [v1 검증](https://www.kaggle.com/code/geekdele/so101-phase09-cube-lift/versions/1)에서 /kaggle/working/validation.json, validation_trials.csv, validation_negatives.csv, validation_trace.csv를 생성했다. 로컬에는 앞 3개에 v1_ 접두사를 붙였다. 최초 drop 집계의 한계도 보존했다.
- [v2 회귀·강건성·독립 시험](https://www.kaggle.com/code/geekdele/so101-phase09-cube-lift/versions/2)은 검증을 다시 채점한 뒤 9i 회귀, 독립 물성 진단, 신규 시험 순으로 실행한다. 각 분할의 /kaggle/working/ 아래에 분할명.json, 분할명_trials.csv, 분할명_negatives.csv, 분할명_trace.csv가 있다. 분할명은 validation, regression, stress, test다. 전체 30Hz 시계열은 각각 /kaggle/working/validation_trace.csv, /kaggle/working/regression_trace.csv, /kaggle/working/stress_trace.csv, /kaggle/working/test_trace.csv다. 저장소의 sequence.csv는 영상 대조에 필요한 파생 지표만 포함한다.
- [동일 배치 두 방식 영상](https://www.kaggle.com/code/geekdele/so101-phase09-cube-lift/versions/2) 경로는 /kaggle/working/test_comparison.mp4다. [마찰 변화 영상](https://www.kaggle.com/code/geekdele/so101-phase09-cube-lift/versions/2)은 /kaggle/working/stress_comparison.mp4다. 같은 경로의 비교 JSON에서 프레임 수·재생 오차·해시를 확인한다. 먼저 끝난 쪽은 마지막 화면을 고정하고 최종 결과를 읽을 수 있도록 30프레임을 추가한다. 추가 화면은 물리 시험 시간에서 제외한다.

## 재현

1. Kaggle의 v2에서 저장된 실행 코드와 입력 노트북을 확인한다. 기존 버전을 덮어쓰지 않고 같은 입력을 연결한 비공개 CPU 복사본을 사용한다. 인터넷과 가속기는 꺼 둔다. 저장된 소스는 다음 명령으로 확인할 수 있다.

```sh
kaggle kernels pull geekdele/so101-phase09-cube-lift/2 -m -p /tmp/so101-lift-source
```

2. 노트북에서 기존 의존 모듈과 9j 실행·제어·채점·영상 파일을 /kaggle/temp/so101_full/에 쓴다. 이 디렉터리에서 다음 순서로 실행한다. 평가는 첫 명령에서 끝나며 두 번째는 이미 기록한 명령을 독립 재생한다.

```sh
python phase09_lift.py validation regression stress test
python phase09_lift_view.py validation regression stress test
```

3. 로컬 분석은 저장된 CSV·JSON만 읽는다. 전체 출력에서 재생 표본을 다시 추출하는 경우만 --output을 준다. 이미 저장소에 있는 표본으로 다시 집계할 때는 인자를 생략한다. Python, pandas, NumPy, Matplotlib 버전은 versions.json을 참조한다. 한글 그림에는 Noto Sans CJK가 필요하다.

```sh
kaggle kernels output geekdele/so101-phase09-cube-lift/2 --file-pattern '.*[.](csv|json)$' -p /tmp/so101-lift-metrics
python research/phase09_lift_report.py --output /tmp/so101-lift-metrics
python -m unittest discover -s tests -p 'test_phase09_lift.py'
```

## 지표 읽기

- *_trials.csv는 한 행이 한 배치·방식·조건이다. status, peak_n, push_mm, turn_deg, qualified는 9i 시점이다. decision, permit, lift, hold, pipeline은 순서대로 센서 분류, 경로 승인, 상승, 유지, 이전 품질까지 포함한 전 단계 합격이다. result는 9j 종료 사유다. held여도 qualified가 0이면 전 단계 통과에서 빠진다. 공란은 미진입 또는 미관측이다.
- slip_max와 turn_max는 폐쇄 직후 고정 턱 기준 mm와 °다. max_n, min_n은 상승·유지 중 두 패드 각각의 적분 단위 법선력에서 뽑은 극값이다. mean_*는 유지 구간 시간 평균이다. max_az는 큐브의 양의 최대 가속도 m/s², max_v·max_a는 팔 축별 절댓값의 최대 rad/s·rad/s², cmd_*는 목표값 차분이다. sim_end_s는 시뮬레이션 시각, wall_s는 별도 빈 집게 재생 시간을 제외한 실제 계산 시간이다.
- *_negatives.csv의 빈 모형, 채널 차단과 실제 일측 관측 프레임은 서로 다른 단위다. 이들을 합쳐 독립 배치 수로 사용하지 않는다. rates.csv의 95% 구간은 방법별 Wilson 구간이고 statistics.csv의 표준편차는 표본 표준편차다. paired.csv의 변화량은 B에서 A를 뺀 값이다.

## 파일별 경로

GitHub 링크는 main의 해당 파일을 가리킨다. 재현 시 커밋을 고정하려면 이 보고서의 9j 도입 커밋을 사용한다.

|용도|로컬 절대 경로|GitHub|
|---|---|---|
|9j 허용 범위와 중단선|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|
|연구 진입점|`/home/rokey/SO101-Robot-Learning/README.md`|[README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md)|
|단계 전이|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|
|미해결 기능|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|
|물체별 능력|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|
|실험 설계|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|
|채택·기각 근거|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|
|실행 이력|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|
|핵심 결과|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|
|상세 보고서|`/home/rokey/SO101-Robot-Learning/reports/phase09_lift.md`|[phase09_lift.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_lift.md)|
|전체 색인|`/home/rokey/SO101-Robot-Learning/reports/phase09_lift_files.md`|[phase09_lift_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_lift_files.md)|
|연속 시뮬레이션과 분할|`/home/rokey/SO101-Robot-Learning/research/phase09_lift.py`|[phase09_lift.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_lift.py)|
|물리량과 정답 채점|`/home/rokey/SO101-Robot-Learning/research/phase09_lift_audit.py`|[phase09_lift_audit.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_lift_audit.py)|
|허가·경보·상승 IK|`/home/rokey/SO101-Robot-Learning/research/phase09_lift_control.py`|[phase09_lift_control.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_lift_control.py)|
|결과 집계와 시각화|`/home/rokey/SO101-Robot-Learning/research/phase09_lift_report.py`|[phase09_lift_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_lift_report.py)|
|렌더링·디코딩 검증|`/home/rokey/SO101-Robot-Learning/research/phase09_lift_view.py`|[phase09_lift_view.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_lift_view.py)|
|회귀·판정·보존 검사|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_lift.py`|[test_phase09_lift.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_lift.py)|
|두 패드 힘과 개구|`/home/rokey/SO101-Robot-Learning/figures/phase09/lift/forces.png`|[forces.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/lift/forces.png)|
|저마찰 미끄러짐과 경보 시점|`/home/rokey/SO101-Robot-Learning/figures/phase09/lift/friction.png`|[friction.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/lift/friction.png)|
|TCP·물체 높이와 하중|`/home/rokey/SO101-Robot-Learning/figures/phase09/lift/height.png`|[height.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/lift/height.png)|
|슬립·회전·속도·가속도|`/home/rokey/SO101-Robot-Learning/figures/phase09/lift/motion.png`|[motion.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/lift/motion.png)|
|성공률과 실패 원인|`/home/rokey/SO101-Robot-Learning/figures/phase09/lift/outcomes.png`|[outcomes.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/lift/outcomes.png)|
|질량·마찰·속도·오차|`/home/rokey/SO101-Robot-Learning/figures/phase09/lift/stress.png`|[stress.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/lift/stress.png)|
|동일 시드 B−A|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/paired.csv`|[paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/paired.csv)|
|성공률과 신뢰구간|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/rates.csv`|[rates.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/rates.csv)|
|9i 회귀 · 설정과 해시|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/regression.json`|[regression.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/regression.json)|
|9i 회귀 · 음성 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/regression_negatives.csv`|[regression_negatives.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/regression_negatives.csv)|
|9i 회귀 · 개별 결과|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/regression_trials.csv`|[regression_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/regression_trials.csv)|
|영상 비교 시계열|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/sequence.csv`|[sequence.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/sequence.csv)|
|연속 지표 요약|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/statistics.csv`|[statistics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/statistics.csv)|
|단일 변수 진단 · 설정과 해시|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/stress.json`|[stress.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/stress.json)|
|단일 변수 진단 · 영상 검산|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/stress_comparison.json`|[stress_comparison.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/stress_comparison.json)|
|단일 변수 진단 · 음성 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/stress_negatives.csv`|[stress_negatives.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/stress_negatives.csv)|
|단일 변수 진단 · 개별 결과|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/stress_trials.csv`|[stress_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/stress_trials.csv)|
|단계별 건수와 오허가|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/summary.csv`|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/summary.csv)|
|신규 시험 · 설정과 해시|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/test.json`|[test.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/test.json)|
|신규 시험 · 영상 검산|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/test_comparison.json`|[test_comparison.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/test_comparison.json)|
|신규 시험 · 음성 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/test_negatives.csv`|[test_negatives.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/test_negatives.csv)|
|신규 시험 · 개별 결과|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/test_trials.csv`|[test_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/test_trials.csv)|
|최초 검증 · 설정과 해시|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/v1_validation.json`|[v1_validation.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/v1_validation.json)|
|최초 검증 · 음성 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/v1_validation_negatives.csv`|[v1_validation_negatives.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/v1_validation_negatives.csv)|
|최초 검증 · 개별 결과|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/v1_validation_trials.csv`|[v1_validation_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/v1_validation_trials.csv)|
|확인 검증 · 설정과 해시|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/validation.json`|[validation.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/validation.json)|
|확인 검증 · 음성 대조|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/validation_negatives.csv`|[validation_negatives.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/validation_negatives.csv)|
|확인 검증 · 개별 결과|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/validation_trials.csv`|[validation_trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/validation_trials.csv)|
|버전·입력·해시|`/home/rokey/SO101-Robot-Learning/results/phase09-lift-v1/versions.json`|[versions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-lift-v1/versions.json)|
