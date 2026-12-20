# 9r-i~m 연구 자료와 재현 방법

[동결 제어기 비교](phase09_reflex.md) · [실물과 모의 접촉](phase09_reflex_physics.md) · [선행 9r-g 산출물](phase09_pair_eval.md)

## 실행과 검증

새 CPU 노트북은 모두 비공개, 인터넷·GPU·TPU 비활성이다. 평가 작업이 끝나는 순서로 v1을 지정해 원격 소스와 입력, 저장된 파일 목록, 회수한 CSV와 축소 궤적을 대조했다. 각 run.json에 도커 이미지와 입력 경로, 원격 파일 목록, 회수한 파일의 SHA-256을 기록했다. 모델은 기존 9r-g의 비공개 저장본을 읽었다. 전체 가중치와 원본 영상·카메라 관측 배열은 GitHub에 저장하지 않는다.

- [BC와 ACT v2](https://www.kaggle.com/code/geekdele/so101-bc-act-4367-offline/versions/2) 및 [Diffusion v2](https://www.kaggle.com/code/geekdele/so101-diffusion-4367-offline/versions/2)의 모델별 파일과 해시는 [입력 명세](../results/phase09-pair-v1/weights.json)에 있다. 34개 실물 모델은 9r-g의 같은 하위 노트북과 경로를 사용한다.
- contact의 `observations/fixed_*.npz`는 고정 관찰 진단용이며 비공개 원격에만 있다. 실제 600 Hz 명령의 전체 이력은 각 물리 작업의 `full.zip`, 집게 구간의 600 Hz 센서 표본은 `sensors.csv`에 있다. 두 파일 모두 GitHub에서 제외했다. 대표 장면 3700003의 해당 센서 수치만 example.csv에 옮겼다. 압축 재생본은 카메라 원본과 가중치를 포함하지 않는다.
- 분석 전 기록을 구분한다. 최초 [sense v1](https://www.kaggle.com/code/geekdele/so101-reflex-sense/versions/1)은 관측 배열을 궤적과 같은 폴더에 써서 포장 단계에서 commands 키가 없었다. 선행 출력이 없던 [noise v1](https://www.kaggle.com/code/geekdele/so101-reflex-noise/versions/1)도 중단됐다. 관측을 분리한 contact와 seeds에서 다시 측정했다. [real v1](https://www.kaggle.com/code/geekdele/so101-reflex-real/versions/1)은 짧은 시연에서 음수 슬라이스로 두 길이가 달라졌다. 시차별로 유효한 시점 쌍만 사용하는 joints로 교체했다. 실패한 버전의 숫자는 합산하지 않았다.
- 선행 9r-g의 독립 평가를 우선 실행했고 종료·중복 제출 없이 결과를 유지했다. 신규 작업은 고유한 이름을 사용했다. repeat 제출 때 HTTP 429가 발생해 상태를 확인하고 제출 간격을 늘렸다. 거절된 요청은 실험 횟수에 세지 않았다.

## 재현 순서

저장된 결과만 읽어 표와 그림을 다시 만드는 명령이다. 아래 명령은 프로젝트 최상단에서 사용한다.

```bash
.venv/bin/python research/phase09_reflex_report.py final
.venv/bin/python research/phase09_reflex_viewer.py --check
.venv/bin/python research/phase09_reflex_viewer.py --seed 3802007 --policy bc_A3_D4
```

Viewer의 자산은 [9r-g와 같은 SO-101 MJCF](../research/phase09_goal_viewer.py)를 사용한다. 자산 리비전은 `4684f500b94d07194f2c860314c4e27cb9349e8c`이다. 재생 시점의 qpos와 접촉 기록을 읽고 렌더링용 순기구학만 갱신한다. 30 Hz 화면에 찍히지 않는 600 Hz 첫 접촉과 과부하는 사건의 절대 시각으로 표시한다. 첫 접촉 이동은 해당 표본을 포함하는 제어 주기의 끝으로 맞춘다. 추정치가 없는 항목은 `--`로 표시한다.

| 키 | 동작 |
|---|---|
| Q / O | 대표 사례 9개 순환 / 같은 배치와 경과 시간에서 원본과 비교. 원본을 실행하지 않은 독립군은 FSM과 비교 |
| D / Z / M | 같은 시점 다음 제어기 / 다음 제어기 처음 / 고전 FSM |
| A·S / Y·N / B | 이전·다음 배치 / 같은 제어기의 성공·실패 / 분포 순환 |
| G / C / L / V / P / H | 파지 / 최초 패드 접촉 / 인양 / 운반 / 안착 / HOME |
| Space / R / X / ,·. / [·] | 재생·정지 / 초기화 / 마지막 / 한 프레임 / 배속 |
| F·T·I·W / K / Esc | 자유·상단·정면·손목 / TCP 표시 / 종료 |

Q의 순서는 BC A3, ACT A3, Diffusion C7, B4, C1, BC D4, 3802007의 BC A3 → D4와 ACT A3, 3802002의 BC A3 → D4이다. 처음 6개는 개발군의 동일 모델 원본과 비교한다. 초기 작업은 시간 결합 후의 값만 남았으므로 해당 시점의 결합 전 출력은 공란이다. 보정 전후 값이 모두 있는 기록은 별도 표시한다.

### 비공개 Kaggle에서 원본 코드 확인

```bash
work="$HOME/.local/state/so101/av1-4367"
job=contact
kaggle kernels pull geekdele/so101-reflex-$job/1 -m -p "$work/reflex/${job}src"
kaggle kernels files geekdele/so101-reflex-$job/1
kaggle kernels output geekdele/so101-reflex-$job/1 -p "$work/reflex/${job}out" --file-pattern '^(decisions[.]csv|trials[.]csv|sensors[.]csv|replay[.]zip|events[.]csv|runtime[.]json)$'
```

동일한 버전의 소스가 필요한 경우에는 위 v1 셀을 사용한다. 단계별로 계측이 추가됐다. 초기 단일 실험에 비해 후반부는 시간 결합 직전 목표와 변경 여부도 저장한다. 수집기는 제출 폴더, 원격 소스 폴더, 출력 폴더와 그 안의 파일명 목록 files.txt를 사용한다. 각 폴더는 각각 job, job에 src를 붙인 이름, job에 out을 붙인 이름이다. files.txt에는 모든 페이지의 원격 출력 경로를 한 줄에 하나씩 저장한다. 물리 시험 외에 seeds는 noise.csv·variation.csv, plant는 physics.csv, joints는 joint.csv·runs.csv·params.json을 회수한다. 가중치와 고정 영상은 회수 대상에서 제외한다.

```bash
.venv/bin/python research/phase09_reflex_collect.py "$work/reflex" "$job"
```

### 새로 실행할 때만 적용할 순서

원본 버전은 그대로 둔다. [기존 비공개 자산 노트북](https://www.kaggle.com/code/geekdele/so101-phase09-goal-viewer)을 메타데이터와 함께 읽어 기반으로 사용한다. 아래 코드는 로컬에서 노트북만 만든다. 재실행 시에는 기존 슬러그를 재사용하지 않고 새 비공개 이름을 붙이고, 후속 작업의 입력 및 수집기 식별자도 해당 경로에 맞춘다.

```bash
kaggle kernels pull geekdele/so101-phase09-goal-viewer -m -p "$work/pair/base"
.venv/bin/python research/phase09_reflex_cpu.py "$work/pair/base" "$work/rebuild/$job" "$job"
```

1. protocol.json은 사전에 작성한 시드와 장면 지문을 그대로 사용한다. joints는 독립 실행한다. contact → seeds와 plant 순으로 연결한다.
2. slow, random, chunk, drive의 실측과 수집 뒤 `phase09_reflex_protocol.py slow random chunk drive`로 신규 개발 대상을 결정한다. repeat는 선정과 독립적인 추가 난수 진단이다.
3. check-* 수집 뒤 `phase09_reflex_protocol.py combine`으로 joint를 구성한다. joint 수집 뒤 `phase09_reflex_protocol.py freeze`로 독립 평가 목록과 소스 해시를 고정한다. 기존 동결 파일과 다른 결과는 덮어쓸 수 없다.
4. final-a, final-b, final-c의 120개 배치를 합산한다. 시드별 초기 물리 상태, 하강 및 폐쇄 인계 이전의 명령열과 상태 해시, 600 Hz 센서와 30 Hz 재생 기록이 맞아야 집계한다.

## 비공개 Kaggle 실행별 출력

모든 출력의 절대 경로는 각 작업의 `/kaggle/working/` 아래에 표시한 파일명을 붙인 값이다. 작업명은 해당 저장 버전에 연결된다. progress 파일은 작업 도중 기록한 누적 결과다.

| 저장 버전 | 내용 | 출력 |
|---|---|---|
| [contact v1](https://www.kaggle.com/code/geekdele/so101-reflex-contact/versions/1) | 기준선 600 Hz 계측과 입력 동결 | `decisions.csv` `full.zip` `observations/fixed_3700000.npz` `observations/fixed_3700001.npz` `observations/fixed_3700002.npz` `observations/fixed_3700003.npz` `observations/fixed_3700004.npz` `observations/fixed_3700005.npz` `replay.zip` `sensors.csv` `trials.csv` |
| [seeds v1](https://www.kaggle.com/code/geekdele/so101-reflex-seeds/versions/1) | 고정 입력의 난수·영상·스텝 비교 | `noise.csv` `variation.csv` |
| [joints v1](https://www.kaggle.com/code/geekdele/so101-reflex-joints/versions/1) | 실물 테이블과 집게 모델 조사 | `joint.csv` `params.json` `runs.csv` |
| [plant v1](https://www.kaggle.com/code/geekdele/so101-reflex-plant/versions/1) | 별도 물리 민감도 | `physics.csv` |
| [slow v1](https://www.kaggle.com/code/geekdele/so101-reflex-slow/versions/1) | A 접촉 감속 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [random v1](https://www.kaggle.com/code/geekdele/so101-reflex-random/versions/1) | B 추론 잡음 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [chunk v1](https://www.kaggle.com/code/geekdele/so101-reflex-chunk/versions/1) | C 시간 결합 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [drive v1](https://www.kaggle.com/code/geekdele/so101-reflex-drive/versions/1) | D 집게 운동 제한 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [check-slow v1](https://www.kaggle.com/code/geekdele/so101-reflex-check-slow/versions/1) | A 새 개발군 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [check-random v1](https://www.kaggle.com/code/geekdele/so101-reflex-check-random/versions/1) | B 새 개발군 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [check-chunk v1](https://www.kaggle.com/code/geekdele/so101-reflex-check-chunk/versions/1) | C 새 개발군 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [check-drive v1](https://www.kaggle.com/code/geekdele/so101-reflex-check-drive/versions/1) | D 새 개발군 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [joint v1](https://www.kaggle.com/code/geekdele/so101-reflex-joint/versions/1) | 조합과 FSM 개발 대조 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [repeat v1](https://www.kaggle.com/code/geekdele/so101-reflex-repeat/versions/1) | 추가 난수 대조와 C7 재현 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [final-a v1](https://www.kaggle.com/code/geekdele/so101-reflex-final-a/versions/1) | 독립 평가 1 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [final-b v1](https://www.kaggle.com/code/geekdele/so101-reflex-final-b/versions/1) | 독립 평가 2 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |
| [final-c v1](https://www.kaggle.com/code/geekdele/so101-reflex-final-c/versions/1) | 독립 평가 3 | `decisions.csv` `events.csv` `full.zip` `progress0.csv` `progress1.csv` `progress2.csv` `replay.zip` `runtime.json` `sensors.csv` `trials.csv` |

## 로컬 경로와 GitHub 원본

프로젝트 문서와 측정 자료는 아래 파일명으로 찾을 수 있다. 제어 가중치는 저장소 밖에 보존했다.

### 연구 기록

| 내용 | 절대 경로 | GitHub |
|---|---|---|
| 데이터 제외 규칙 | `/home/rokey/SO101-Robot-Learning/.gitignore` | [.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore) |
| 연구 범위 | `/home/rokey/SO101-Robot-Learning/AGENTS.md` | [AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md) |
| 실험 설계 | `/home/rokey/SO101-Robot-Learning/DESIGN.md` | [DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md) |
| 채택 판단 | `/home/rokey/SO101-Robot-Learning/DECISIONS.md` | [DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md) |
| 실행 기록 | `/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md` | [EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md) |
| 한계 | `/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md` | [GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md) |
| 능력 범위 | `/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md` | [CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md) |
| 단계 요약 | `/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md` | [RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md) |
| 센서와 명령 인계 | `/home/rokey/SO101-Robot-Learning/PIPELINE.md` | [PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md) |
| 본 보고서 | `/home/rokey/SO101-Robot-Learning/reports/phase09_reflex.md` | [phase09_reflex.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_reflex.md) |
| 산출물 색인 | `/home/rokey/SO101-Robot-Learning/reports/phase09_reflex_files.md` | [phase09_reflex_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_reflex_files.md) |
| 물리 진단 | `/home/rokey/SO101-Robot-Learning/reports/phase09_reflex_physics.md` | [phase09_reflex_physics.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_reflex_physics.md) |

### 코드와 테스트

| 내용 | 절대 경로 | GitHub |
|---|---|---|
| 회수검증 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_collect.py` | [phase09_reflex_collect.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_collect.py) |
| 집게필터 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_control.py` | [phase09_reflex_control.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_control.py) |
| CPU노트북 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_cpu.py` | [phase09_reflex_cpu.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_cpu.py) |
| 고정입력 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_noise.py` | [phase09_reflex_noise.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_noise.py) |
| 물리대조 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_physics.py` | [phase09_reflex_physics.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_physics.py) |
| 분리·선정 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_protocol.py` | [phase09_reflex_protocol.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_protocol.py) |
| 실물분석 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_real.py` | [phase09_reflex_real.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_real.py) |
| 집계·시각화 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_report.py` | [phase09_reflex_report.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_report.py) |
| 물리실행 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_roll.py` | [phase09_reflex_roll.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_roll.py) |
| 센서계측 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_sense.py` | [phase09_reflex_sense.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_sense.py) |
| 재생 | `/home/rokey/SO101-Robot-Learning/research/phase09_reflex_viewer.py` | [phase09_reflex_viewer.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_reflex_viewer.py) |
| 자동 검증 | `/home/rokey/SO101-Robot-Learning/tests/test_phase09_reflex.py` | [test_phase09_reflex.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_reflex.py) |

### 그림과 기록 재생

| 내용 | 절대 경로 | GitHub |
|---|---|---|
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/check-chunk/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/check-chunk/replay.zip) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/check-drive/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/check-drive/replay.zip) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/check-random/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/check-random/replay.zip) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/check-slow/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/check-slow/replay.zip) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/chunk/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/chunk/replay.zip) |
| 집게 목표와 힘 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/commands.png` | [commands.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/commands.png) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/contact/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/contact/replay.zip) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/drive/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/drive/replay.zip) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/final-a/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/final-a/replay.zip) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/final-b/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/final-b/replay.zip) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/final-c/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/final-c/replay.zip) |
| 독립군 성적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/independent.png` | [independent.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/independent.png) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/joint/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/joint/replay.zip) |
| 잡음 민감도 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/noise.png` | [noise.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/noise.png) |
| 물리 계수 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/plant.png` | [plant.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/plant.png) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/random/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/random/replay.zip) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/repeat/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/repeat/replay.zip) |
| 단독 후보 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/screen.png` | [screen.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/screen.png) |
| 검증된 축소 궤적 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/slow/replay.zip` | [replay.zip](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/slow/replay.zip) |
| 안착부터 종료까지 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/timeline.png` | [timeline.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/timeline.png) |
| 첫 접촉 | `/home/rokey/SO101-Robot-Learning/figures/phase09/reflex/touch.png` | [touch.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/reflex/touch.png) |

### 실험별 CSV 및 JSON

| 내용 | 절대 경로 | GitHub |
|---|---|---|
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-chunk/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-chunk/decisions.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-chunk/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-chunk/run.json) |
| 진입 심사 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-chunk/screen.json` | [screen.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-chunk/screen.json) |
| 후보와 배치 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-chunk/study.json` | [study.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-chunk/study.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-chunk/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-chunk/trials.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-drive/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-drive/decisions.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-drive/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-drive/run.json) |
| 진입 심사 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-drive/screen.json` | [screen.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-drive/screen.json) |
| 후보와 배치 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-drive/study.json` | [study.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-drive/study.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-drive/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-drive/trials.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-random/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-random/decisions.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-random/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-random/run.json) |
| 진입 심사 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-random/screen.json` | [screen.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-random/screen.json) |
| 후보와 배치 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-random/study.json` | [study.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-random/study.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-random/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-random/trials.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-slow/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-slow/decisions.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-slow/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-slow/run.json) |
| 진입 심사 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-slow/screen.json` | [screen.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-slow/screen.json) |
| 후보와 배치 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-slow/study.json` | [study.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-slow/study.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/check-slow/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/check-slow/trials.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/chunk/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/chunk/decisions.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/chunk/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/chunk/run.json) |
| 진입 심사 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/chunk/screen.json` | [screen.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/chunk/screen.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/chunk/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/chunk/trials.csv) |
| 보정·비용 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/commands.csv` | [commands.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/commands.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/contact/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/contact/decisions.csv) |
| 대표 600 Hz 센서 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/contact/example.csv` | [example.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/contact/example.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/contact/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/contact/run.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/contact/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/contact/trials.csv) |
| 개발군 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/development.csv` | [development.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/development.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/drive/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/drive/decisions.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/drive/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/drive/run.json) |
| 진입 심사 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/drive/screen.json` | [screen.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/drive/screen.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/drive/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/drive/trials.csv) |
| 개발 실패 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/failures.csv` | [failures.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/failures.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-a/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-a/decisions.csv) |
| 상태 전이 시각 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-a/events.csv` | [events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-a/events.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-a/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-a/run.json) |
| 후보와 배치 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-a/study.json` | [study.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-a/study.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-a/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-a/trials.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-b/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-b/decisions.csv) |
| 상태 전이 시각 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-b/events.csv` | [events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-b/events.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-b/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-b/run.json) |
| 후보와 배치 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-b/study.json` | [study.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-b/study.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-b/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-b/trials.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-c/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-c/decisions.csv) |
| 상태 전이 시각 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-c/events.csv` | [events.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-c/events.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-c/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-c/run.json) |
| 후보와 배치 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-c/study.json` | [study.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-c/study.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/final-c/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/final-c/trials.csv) |
| 최종 동결 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/freeze.json` | [freeze.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/freeze.json) |
| 폐쇄와 품질 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/grasp.csv` | [grasp.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/grasp.csv) |
| 독립군 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/independent.csv` | [independent.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/independent.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/joint/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/joint/decisions.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/joint/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/joint/run.json) |
| 후보와 배치 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/joint/study.json` | [study.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/joint/study.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/joint/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/joint/trials.csv) |
| 실물 물체 후보 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/joints/cooccurrence.csv` | [cooccurrence.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/joints/cooccurrence.csv) |
| 시차·분포 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/joints/joint.csv` | [joint.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/joints/joint.csv) |
| 모델 계수 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/joints/params.json` | [params.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/joints/params.json) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/joints/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/joints/run.json) |
| 실물 시연별 집게 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/joints/runs.csv` | [runs.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/joints/runs.csv) |
| 대응 검정 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/paired.csv` | [paired.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/paired.csv) |
| 복제 환경 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/plant/physics.csv` | [physics.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/plant/physics.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/plant/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/plant/run.json) |
| 복제 집계 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/plant/summary.csv` | [summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/plant/summary.csv) |
| 시드 분리와 선정 규칙 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/protocol.json` | [protocol.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/protocol.json) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/random/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/random/decisions.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/random/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/random/run.json) |
| 진입 심사 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/random/screen.json` | [screen.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/random/screen.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/random/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/random/trials.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/repeat/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/repeat/decisions.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/repeat/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/repeat/run.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/repeat/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/repeat/trials.csv) |
| 폐루프 난수 대조 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/rng_control.csv` | [rng_control.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/rng_control.csv) |
| 난수 분석 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/seeds/analysis.json` | [analysis.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/seeds/analysis.json) |
| 시간 정렬과 상관 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/seeds/correlations.csv` | [correlations.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/seeds/correlations.csv) |
| 시점별 예측 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/seeds/noise.csv` | [noise.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/seeds/noise.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/seeds/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/seeds/run.json) |
| 관절별 분산 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/seeds/variation.csv` | [variation.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/seeds/variation.csv) |
| 명령 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/slow/decisions.csv` | [decisions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/slow/decisions.csv) |
| 대표 600 Hz 센서 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/slow/example.csv` | [example.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/slow/example.csv) |
| 실행 환경·해시 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/slow/run.json` | [run.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/slow/run.json) |
| 진입 심사 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/slow/screen.json` | [screen.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/slow/screen.json) |
| 개별 시도 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/slow/trials.csv` | [trials.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/slow/trials.csv) |
| 단계별 성공률 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/stages.csv` | [stages.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/stages.csv) |
| 최종 집계 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/summary.json` | [summary.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/summary.json) |
| 독립 실패 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/test_failures.csv` | [test_failures.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/test_failures.csv) |
| 배치별 전환 | `/home/rokey/SO101-Robot-Learning/results/phase09-reflex-v1/transitions.csv` | [transitions.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-reflex-v1/transitions.csv) |
