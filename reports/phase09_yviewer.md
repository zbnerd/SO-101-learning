# Phase 9y · Ubuntu 관측 및 제어기 비교 Viewer

[9y Viewer](../research/phase09_pitch_yviewer.py)는 [기존 9x Viewer](../research/phase09_pitch_viewer.py)의 MuJoCo 화면과 키보드 조작을 재사용한다. 비공개 Kaggle에서 저장한 관절·물체·명령·센서 기록을 읽어 자세를 표시한다. 새 명령 전송, 물리 적분, 모델 추론, 원격 다운로드는 없다. [9y 통합 보고서](phase09_pitch_redesign.md), [관측 안전 분석](phase09_yblind.md), [결정 기록](../DECISIONS.md)에서 판단 근거를 찾을 수 있다.

## 실행

프로젝트 루트에서 실행한다. 그래픽 화면은 GLFW와 데스크톱 OpenGL, MuJoCo, 기존 [에셋 경로](../research/phase09_goal_viewer.py)의 모델 파일이 필요하다. 에셋이 다른 위치에 있으면 `--assets 경로`를 지정한다. 이미 보관한 비공개 9u 원본을 마운트한 경우에만 `--blocks 경로`로 해당 `blocks` 디렉터리를 지정한다. 이때 Zstandard 압축 해제에 PyArrow가 필요하다.

```bash
.venv/bin/python research/phase09_pitch_yviewer.py --inspect 3803004
.venv/bin/python research/phase09_pitch_yviewer.py --development --check
.venv/bin/python research/phase09_pitch_yviewer.py --development --seed 4054000 --policy B
.venv/bin/python research/phase09_pitch_yviewer.py --check
.venv/bin/python research/phase09_pitch_yviewer.py
```

- `--inspect`는 `results/phase09-redesign-v1/y-probe/{blind,detect}.csv`에서 해당 HOME 진단 기록을 JSON으로 표시한다. 사후 정답 열도 포함한다. 궤적이 없는 진단 배치를 물리 시연으로 만들지 않는다.
- `--development`는 `y-dev`만 연다. 동일 그룹·시드·장면 지문이 모두 일치할 때만 별도 HOME 진단을 연결한다. `--teacher 경로`로 마운트한 `yblind_teacher` 디렉터리의 압축 마스크는 SHA-256 확인 뒤 D 모드에서만 보인다.
- 기본값은 `results/phase09-redesign-v1/y-final-{a,b,c}/`의 수집된 시행표와 `figures/phase09/redesign/y-final-{a,b,c}/replay.zip`을 연다. `y-audit`이 있으면 완료 후 채점한 거리와 검출 결과를 연결한다. 개발용 HOME 기록을 독립군에 연결하지 않는다. 특정 배치만 보고 싶으면 `--seed`와 `--policy`를 사용한다.
- `--check`는 실제 그래픽 창에서 키 입력을 순회하고 불러온 궤적의 마지막 자세와 물체 위치를 검사한다. 저장된 일부 배치만 있다면 해당 범위만 확인한 것이다. 독립군 전체의 수량·분할·비교 가능성은 별도 집계에서 검증한다.

## 비교 및 해석

|키|기능|
|---|---|
|1~7|A 고전 FSM, B 9x J, C 객체별 확인, D 시간 누적, E 관측 위치, F 재계획, G 통합|
|M, O, Z|A 기준선, B와 G 비교, 다른 제어기로 이동|
|A/S, B, Y/N|이전·다음 시드, 배치군 전환, 완료·실패 사례|
|E/G/L/V/P/H|접근·파지·인양·운반·안착·HOME 구간|
|8, 9, 0|기록한 재관측 요청, HOME 관측 위치 후보, 검출기 변경|
|Q, K|T5 후보 궤적 선택, 관절 명령으로 계산한 TCP와 실제 TCP 표시|
|C, J, /, U|영상 패널, 다음 원본 패킷, 마스크 색 표시, 점군|
|D, 세미콜론|사후 정답 표시, 채점된 30 Hz 최소 간격 시점으로 이동|
|F/T/I/W, -, =|자유·상단·정면·손목 카메라, 좌우 보조 상단 카메라|
|Space, 대괄호, R, X, Esc|일시정지, 배속 변경, 처음부터, 마지막 프레임, 종료|

화면은 일시정지로 시작한다. 기존 A 또는 B가 인식·관측 안전 문제로 중단됐고 새 후보가 인양 및 물리 안착과 HOME 복귀를 완료한 동일 배치를 우선 선택한다. 없으면 관측 경로 검사 기록이 있는 거부 사례를 우선한다. 숫자키 전환은 같은 물리 시각 또는 짧은 실행의 종료 시각으로 맞춘다. 왼쪽의 실행 요약·계획 후보·관측 요청은 전체 기록이며 현재 프레임에서 알 수 있었던 정보로 간주하지 않는다.

원본이 있으면 센서 패킷 시각을 표시한다. J로 고른 패킷과 재생 시각은 별개다. RGB가 없으면 깊이만 보인다. 깊이 마스크의 빨강은 깊이 차이가 2 mm를 초과했지만 분류된 마스크에 속하지 않는 픽셀, 파랑은 빈 기준 영상에서 높이 60 mm를 넘는 영역의 추정치다. 마스크가 계산되지 않은 패킷은 `Masks unavailable`로 표시한다. 실제 외부 장애물 여부를 미분류 픽셀만으로 판정할 수 없다. 객체별 ID·신뢰도·위치 불확실성은 해당 패킷의 기록을 사용한다.

D 모드의 보라색은 사후 큐브 정답이다. 별도 HOME 마스크를 연결하면 아래 진단 영상에서 보라색은 큐브, 청록색은 통, 주황색은 팔을 숨겼을 때 새로 드러난 영역이다. 해당 마스크는 별도로 취득한 진단용 상단 영상과 대응한다. 마운트한 9u 원본이 없으면 `Re-rendered initial pose`로 표시되며 최초 자세 렌더링의 픽셀을 센서 원본과 동일하다고 가정하지 않는다. 9u의 색인·페이로드·매니페스트 및 묶음 내부 자료는 체크섬으로 확인한다. 손상 검출 시 표시를 중단한다.

## 확인 범위

[순수 단위 검사](../tests/test_phase09_yviewer.py)는 임시 합성 배열로 분할 격리, 초기 상태 일치, 단축키, 사례 선택, 교사용 마스크 해시, 미분류 픽셀 및 정답 출력 경계 등 6건을 검증한다. 명령은 `python -m unittest discover -s tests -p 'test_phase09_yviewer.py'`다. 실제 녹화본의 물리 상태와 Ubuntu 그래픽 창은 해당 Kaggle 출력 수집 후 `--check`로 따로 확인한다.

개발 v2의 종료 자세 91개를 MuJoCo 3.3.7에서 확인했다. `--development --seed 4133001 --policy G`로 어깨의 회전 전 거부 사례를 불러온다. D로 사후 확인을 켤 때 9번으로 선택한 자세의 장면 지문·시드·후보·거부 코드·관절각이 별도 거리 대조와 모두 일치하면 거리 하한과 상한, 접촉 간격을 표시한다. 원시 0과 실제 접촉을 분리한다. 독립 평가에서는 개발용 자세 진단을 불러오지 않는다.

### 독립 840회 재생 검사

비공개 [y-audit v1](https://www.kaggle.com/code/geekdele/so101-pitch-y-audit/versions/1)의 [원장 검증](../results/phase09-redesign-v1/verification.json) 뒤 Ubuntu MuJoCo 3.3.7 그래픽 창에서 독립군 종료 자세 840개를 확인했다. 전체 제어기와 배치의 30 Hz 축약본을 사용했다. 로컬 점검에서는 원본 카메라 패킷·정답 마스크를 마운트하지 않았다.

```bash
.venv/bin/python research/phase09_pitch_yviewer.py --seed 4142017 --policy G --check
.venv/bin/python research/phase09_pitch_yviewer.py --seed 4142017 --policy G
.venv/bin/python research/phase09_pitch_viewer.py --fusion --seed 4062028 --policy J
```

4142017은 정사각 통과 위치를 바꾼 큐브를 쓰는 장면이다. 1에서 A의 장면 거부를 확인한 다음 2와 7에서 각각 B와 G의 성공 기록을 재생한다. 9x 통합안 B에서도 성공했으므로 9y만의 개선 사례로 해석하지 않는다. 4144027은 두 방향의 점수가 같은 상황에서 선택한 각도에 따라 확인 단계가 달라진 사례다. [정량 분석](phase09_pitch_redesign.md)과 [관측별 판정](../results/phase09-redesign-v1/y-audit/detections.csv)을 함께 확인한다.
