# Phase 9i · 파일과 실행 버전

[상세 분석](phase09_contact.md) · [현재 단계별 판정](../CAPABILITY_MATRIX.md) · [의사결정](../DECISIONS.md)

## Kaggle CPU

비공개 저장 버전이며 원본 데이터와 가중치는 공개하지 않는다. [명세](../results/phase09-contact-v1/versions.json)에 컨테이너, 연결한 입력, CPU 사용 여부, 회수한 지표의 SHA-256을 기록했다. 소스 해시는 코드 셀별 source를 결합해 셀 앞뒤 공백을 제거한 후 LF로 잇고 UTF-8로 계산했다. 버전별 소스가 제출본과 같은지 확인했다.

Kaggle 산출물의 절대 경로는 아래 파일명에 `/kaggle/working/`을 붙인다. v1의 CSV에는 저장소에서 rejected_v1_, v3~5의 지표에는 v3_~v5_ 접두사를 붙였다. v1 jaw.json은 v2와 동일한 설정으로 v2를 참조한다. 원시 모의 시계열은 저장소에 전부 복제하지 않고 v6의 영상 배치에서 도표에 필요한 지표를 sequence.csv에 추렸다.

|버전|실행과 입력|출력|
|---|---|---|
|[v1](https://www.kaggle.com/code/geekdele/so101-phase09-cube-contact/versions/1)|초기 진단 오류 보존|aperture.csv, ik_levels.csv, jaw.json|
|[v2](https://www.kaggle.com/code/geekdele/so101-phase09-cube-contact/versions/2)|빈 집게와 높이별 IK|aperture.csv, ik_levels.csv, jaw.json, pads.csv|
|[v3](https://www.kaggle.com/code/geekdele/so101-phase09-cube-contact/versions/3)|52mm 정면 확인·정적 대리 상자|contact.csv, contact.json, pinch_trace.csv|
|[v4](https://www.kaggle.com/code/geekdele/so101-phase09-cube-contact/versions/4)|68mm와 접촉 반응 도입|contact.csv, contact.json, pinch_trace.csv|
|[v5](https://www.kaggle.com/code/geekdele/so101-phase09-cube-contact/versions/5)|7조건 고정 및 빈 집게 검증|contact.csv, contact.json, empty.csv, pinch_trace.csv|
|[v6](https://www.kaggle.com/code/geekdele/so101-phase09-cube-contact/versions/6)|새로운 16배치와 사후 영상 재생|contact.csv, contact.json, empty.csv, pinch_trace.csv, replay.json, contact_comparison.mp4|

영상은 [v6 Output](https://www.kaggle.com/code/geekdele/so101-phase09-cube-contact/versions/6)에서 `/kaggle/working/contact_comparison.mp4`로 보관한다. 영상의 두 동작은 30Hz 시뮬레이션이다. 짧은 쪽이 끝나면 마지막 이미지를 유지한다. 추가 제어를 실행하지 않는다. [재생 검증](../results/phase09-contact-v1/replay.json)에 길이와 좌표 재현 오차를 기록했다.

## 재현 방법

v2, v5, v6 저장본의 입력을 그대로 사용한다. 9h에서 검증한 scene-check 자산, region-test 깊이 분류기, stable-reach 출력을 읽기 전용으로 연결한다. 구체적인 식별자는 버전 명세에 있다. 버전별 Notebook이 소스 모듈을 `/kaggle/temp/so101_full/`에 작성한다. v1·3·4의 이전 로직은 해당 저장본을 사용한다. v5·6의 phase09_pinch.py 셀은 저장소 파일 끝에 LF가 하나 더 있다. 해시는 저장 당시 값을 보존한다.

Kaggle에서 해당 저장본의 마지막 셀이 실행한 명령은 다음과 같다. v6의 마지막 명령은 바로 전의 시험 출력이 필요하다.

```bash
python phase09_jaw.py
python phase09_contact.py validation 6
python phase09_contact.py test 16
python phase09_contact_view.py
```

로컬에서 이미 저장된 결과를 검산한다. 표와 그래프의 재생성에는 저장소의 CSV·JSON만 필요하다. v6 원본 pinch_trace.csv 전체를 검산하고 sequence.csv와 summary.csv를 다시 만들려면 분석 스크립트 끝에 회수한 해당 CSV 경로를 추가한다. 테스트에는 NumPy, SciPy, OpenCV, scikit-learn, Matplotlib, rosbags 등 기존 프로젝트 의존성이 필요하다.

```bash
MPLBACKEND=Agg .venv/bin/python research/phase09_contact_plots.py
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests -v
```

## 파일별 경로

|용도|GitHub 파일|로컬 절대 경로|
|---|---|---|
|지표 공개 범위|[.gitignore](https://github.com/zbnerd/SO-101-learning/blob/main/.gitignore)|`/home/rokey/SO101-Robot-Learning/.gitignore`|
|9i 연구 규칙|[AGENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/AGENTS.md)|`/home/rokey/SO101-Robot-Learning/AGENTS.md`|
|단계별 검증|[CAPABILITY_MATRIX.md](https://github.com/zbnerd/SO-101-learning/blob/main/CAPABILITY_MATRIX.md)|`/home/rokey/SO101-Robot-Learning/CAPABILITY_MATRIX.md`|
|채택 판단|[DECISIONS.md](https://github.com/zbnerd/SO-101-learning/blob/main/DECISIONS.md)|`/home/rokey/SO101-Robot-Learning/DECISIONS.md`|
|실험 설계|[DESIGN.md](https://github.com/zbnerd/SO-101-learning/blob/main/DESIGN.md)|`/home/rokey/SO101-Robot-Learning/DESIGN.md`|
|실행 기록|[EXPERIMENTS.md](https://github.com/zbnerd/SO-101-learning/blob/main/EXPERIMENTS.md)|`/home/rokey/SO101-Robot-Learning/EXPERIMENTS.md`|
|남은 과제|[GAP_ANALYSIS.md](https://github.com/zbnerd/SO-101-learning/blob/main/GAP_ANALYSIS.md)|`/home/rokey/SO101-Robot-Learning/GAP_ANALYSIS.md`|
|상태와 중단 조건|[PIPELINE.md](https://github.com/zbnerd/SO-101-learning/blob/main/PIPELINE.md)|`/home/rokey/SO101-Robot-Learning/PIPELINE.md`|
|연구 진입점|[README.md](https://github.com/zbnerd/SO-101-learning/blob/main/README.md)|`/home/rokey/SO101-Robot-Learning/README.md`|
|연구 요약|[RESEARCH_SUMMARY.md](https://github.com/zbnerd/SO-101-learning/blob/main/RESEARCH_SUMMARY.md)|`/home/rokey/SO101-Robot-Learning/RESEARCH_SUMMARY.md`|
|모델 설정과 개구|[jaw.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/contact/jaw.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/contact/jaw.png`|
|동일 배치별 비교|[paired.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/contact/paired.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/contact/paired.png`|
|영상 배치의 간격·힘·물체 이동|[sequence.png](https://github.com/zbnerd/SO-101-learning/blob/main/figures/phase09/contact/sequence.png)|`/home/rokey/SO101-Robot-Learning/figures/phase09/contact/sequence.png`|
|하강과 양쪽 접촉|[phase09_contact.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_contact.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_contact.md`|
|전체 경로|[phase09_contact_files.md](https://github.com/zbnerd/SO-101-learning/blob/main/reports/phase09_contact_files.md)|`/home/rokey/SO101-Robot-Learning/reports/phase09_contact_files.md`|
|하강과 양쪽 접촉|[phase09_contact.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_contact.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_contact.py`|
|지표 재집계와 그림|[phase09_contact_plots.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_contact_plots.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_contact_plots.py`|
|영상 재생·오차 검증|[phase09_contact_view.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_contact_view.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_contact_view.py`|
|IK·간격 보정|[phase09_jaw.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_jaw.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_jaw.py`|
|경로 안전 검사·폐쇄와 접촉 분류|[phase09_pinch.py](https://github.com/zbnerd/SO-101-learning/blob/main/research/phase09_pinch.py)|`/home/rokey/SO101-Robot-Learning/research/phase09_pinch.py`|
|빈 집게 49개 명령|[aperture.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/aperture.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/aperture.csv`|
|독립 Test|[contact.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/contact.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/contact.csv`|
|독립 Test 설정|[contact.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/contact.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/contact.json`|
|독립 빈 집게 대조|[empty.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/empty.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/empty.csv`|
|54개 자세 및 간섭|[ik_levels.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/ik_levels.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/ik_levels.csv`|
|모델 설정과 개구|[jaw.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/jaw.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/jaw.json`|
|패드 위치와 모서리|[pads.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/pads.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/pads.csv`|
|초기 접촉 집계 실패|[rejected_v1_aperture.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/rejected_v1_aperture.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/rejected_v1_aperture.csv`|
|초기 축 합산 실패|[rejected_v1_ik_levels.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/rejected_v1_ik_levels.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/rejected_v1_ik_levels.csv`|
|영상 프레임·오차·해시|[replay.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/replay.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/replay.json`|
|영상 배치의 간격·힘·물체 이동|[sequence.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/sequence.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/sequence.csv`|
|방법별 성공 수·분위수|[summary.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/summary.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/summary.csv`|
|v3 검증|[v3_contact.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/v3_contact.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/v3_contact.csv`|
|v3 검증 설정|[v3_contact.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/v3_contact.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/v3_contact.json`|
|v4 검증|[v4_contact.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/v4_contact.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/v4_contact.csv`|
|v4 검증 설정|[v4_contact.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/v4_contact.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/v4_contact.json`|
|v5 검증|[v5_contact.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/v5_contact.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/v5_contact.csv`|
|v5 검증 설정|[v5_contact.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/v5_contact.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/v5_contact.json`|
|검증 빈 집게 대조|[v5_empty.csv](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/v5_empty.csv)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/v5_empty.csv`|
|입력·소스·출력 해시|[versions.json](https://github.com/zbnerd/SO-101-learning/blob/main/results/phase09-contact-v1/versions.json)|`/home/rokey/SO101-Robot-Learning/results/phase09-contact-v1/versions.json`|
|회귀 및 판정 검사|[test_phase09_contact.py](https://github.com/zbnerd/SO-101-learning/blob/main/tests/test_phase09_contact.py)|`/home/rokey/SO101-Robot-Learning/tests/test_phase09_contact.py`|
