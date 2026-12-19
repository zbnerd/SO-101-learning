# 9o·9r·10 · 실행 근거와 재현

[배치와 판정 기준](phase10_protocol.md) · [Kaggle 버전별 주소와 프로젝트 파일](phase10_files.md) · [Ubuntu 재생](phase10_viewer.md)

## 저장된 결과 검증

루트는 `/home/rokey/SO101-Robot-Learning/`이다. 원본 Kaggle 환경이 없어도 저장소에 있는 축약 물리 기록, CSV, JSON과 테스트로 배치·등록 시드·점수를 확인할 수 있다. 재집계 명령은 현재 결과 경로를 사용하므로 다른 버전과 비교할 때는 작업 복제본을 분리한다. 실험 재학습이나 새 평가 시드 발급과는 별개다.

```bash
cd /home/rokey/SO101-Robot-Learning
.venv/bin/python research/phase10_report.py
.venv/bin/python research/phase10_sequence_score.py
.venv/bin/python research/phase10_comparison.py
.venv/bin/python -m unittest discover -s tests -p 'test_phase10*.py'
.venv/bin/python research/phase10_viewer.py --check
.venv/bin/python research/phase09_fleet_viewer.py --check
```

기존 ROS 2 및 데이터 변환 회귀까지 포함한 이번 Ubuntu 환경의 명령이다. `/tmp/so9qg/pkgs`와 `/tmp/so9qg/bag`은 이 컴퓨터에서 기존 테스트 종속성을 추가한 경로다. 다른 시스템에서는 해당 패키지 설치 경로를 사용한다. ROS 2는 오프라인 테스트에서 메시지 형식과 기록을 다룰 때 사용했다.

```bash
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="/tmp/so9qg/pkgs:scripts:$PYTHONPATH"
.venv/bin/python - <<'PY'
import sys, unittest
sys.path.append('/tmp/so9qg/bag')
suite = unittest.defaultTestLoader.discover("tests")
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
PY
```

## 기존 Kaggle 출력 대조

원래 프로젝트 소유자의 비공개 접근 권한이 필요하다. [9o](phase09_fleet_files.md), [9r v1](phase09_adapt.md), [9r v2](phase09_adapt_efficiency.md), [9r v3 이후](phase09_adapt_matched.md), [10d v1](phase10_residual.md), [10f v2](phase10_residual_verify.md)에 각 단계별 입력·실행·검증 명령이 있다. 저장본의 코드와 입력 버전, 실행 당시의 노트북을 먼저 확인한다. 과거 실행 이후 생성기에 다른 실험이 추가되었으므로 전체 셀을 그대로 재현하려면 해당 버전에서 내려받은 소스를 사용한다.

```bash
work=$(mktemp -d)
for run in reference:10-reference:1 attribution:10-reference:2 \
           imitation:09-adapt-pilot:2 decisions:10-observation:3 hybrid:10-observation:4
do
    job=$(echo "$run" | cut -d: -f1)
    kernel=$(echo "$run" | cut -d: -f2)
    version=$(echo "$run" | cut -d: -f3)
    ref="geekdele/so101-phase$kernel/$version"
    out="$work/${job}out"
    mkdir -p "$out"
    kaggle kernels pull "$ref" -m -p "$work/${job}src"
    kaggle kernels files "$ref" --page-size 200 > "$out/files.txt"
    kaggle kernels output "$ref" --page-size 200 -p "$out" \
      --file-pattern '^(routing_.*csv|dev_.*csv|midpoint_.*csv|freeze.json|trials.csv|events.csv|plans.csv|readings.csv|replay.zip)$'
done
```

검증기 `.venv/bin/python research/phase10_archive.py "$work" "$job" "$version"`은 각 제출 당시의 원본 폴더 `$work/$job`가 있는 경우 사용한다. 실행 시 이 폴더는 `/tmp/so10/{reference,attribution,imitation,decisions,hybrid}`였다. 내려받은 폴더와 같은 사본을 만들면 제출본과의 독립 대조가 되지 않는다. 보존된 `*_run.json`의 셀 및 출력 지문, `*_freeze.json`의 승인 정보와 소스 지문을 함께 확인한다. `trials.csv`는 공개용 분할 ZIP 경로와 각 재생 데이터 지문이 추가된 표이므로 원본과 파일 바이트가 다르다. 600 Hz 원본 및 모델은 Kaggle에 남긴다.

```bash
kaggle kernels pull geekdele/so101-phase09-goal-viewer/1 -m -p "$work/base"
python3 research/phase10_notebook.py "$work/base" "$work/generated" hybrid
```

위 생성기의 작업 선택지는 환경 `bench`, 관측 훈련 `train`, 고전 제어 `reference`, 모방학습 `imitation`, 첫 관측과 경로 `decisions`, 관측·모방 결합과 잔차 `hybrid`, 이전 실패 분해 `attribution`이다. 저장본의 연결 자료만 읽고 인터넷과 GPU를 끈 CPU 노트북으로 진행했다. `decisions`는 당시 연결했던 9r v1의 `diffusion_mix.pt`와 `pilot.json`, `hybrid`는 10d v2의 `residual.pt`와 `residual_gate.json`을 요구한다. 연결한 노트북의 최신 버전이 바뀌면 해당 과거 버전의 출력을 지정해야 한다. 파일이 없거나 SHA-256이 다르면 중단한다. 훈련 장면을 다른 값으로 대체해 통과시키지 않는다.

## 시간·장애·보존

- [CPU 시간표](../results/phase10-control-v1/kaggle_costs.csv)는 각 비공개 실행 로그의 마지막 `time`을 초로 기록한다. 작업자 초기화, 실제 계산과 출력 변환을 포함하는 로그 기준 경과 시간이다. 대기열 시간, 실제 GPU 사용 시간, 30초 시뮬레이션 시간과 구분한다. 서로 다른 실행의 병행 구간이 있으므로 이 값을 더해 사용자가 기다린 시간으로 해석할 수 없다.
- Kaggle CLI의 버전별 결과에서 `so101-phase<name>.log`만 `<dir>/<name>/<version>/`에 모아 `.venv/bin/python research/phase10_costs.py <dir>`로 계산한다. 9r CPU v2 안에 포함된 10h 모방학습 대조는 중복 합산하지 않는다.
- 새 노트북 생성의 HTTP 429 응답에는 실행 및 중복 여부를 확인하고 대기했다. 이번 연구에서 새로 만든 노트북 안에서만 목적이 같은 후속 버전을 추가했다. 10-observation v3 준비 중 HTTP 400을 받았을 때 기록 표 전체를 넣은 초안을 보존한 뒤 Train의 432개 선택지 표만 압축해 포함했다. 거부된 제출을 물리 실패나 실행 완료로 세지 않았다.
- 별도 [T4 두 장용 코드](https://www.kaggle.com/code/geekdele/so101-phase09-adapt-gpu/edit)는 `--no-run`으로 저장했다. 사용자 실행과 출력 저장 전까지 GPU 성적, 시간, 시연 절감은 미측정이다. [GPU 실험 계획과 저장법](phase09_adapt_efficiency.md)을 따른다.
