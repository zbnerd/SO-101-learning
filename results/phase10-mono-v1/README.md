# Phase 10.9 · 270° 한 대와 두 측면 비교

[통합 보고서](../../reports/phase10_route.md) · [직전 원장](../phase10-cross-v1/README.md) · [판정](../../DECISIONS.md)

## 비교 범위

- [신규 시드](fixtures.json)는 6181000부터 짝수 12건, 6183000부터 같은 간격의 [선별 33건](screen.csv) 중 관측과 어깨 여유 및 통 y ≥ 150 mm 조건을 만족한 첫 12건이다. 미선정 21건은 관측만 했다. [두 블록 후보](grid.csv)는 세 위치를 각각 대입한 72조건이다. 제외 사유가 있는 20건은 미실행이다.
- [단일 블록 작업](paired.csv)은 가림판 30 mm가 있는 152쌍이다. prior_는 270°에서 미확인일 때 90°까지 읽는 Cross다. 기존 128건은 직전 실행, 신규 24건은 이번 실행을 썼다. 접두어가 없으면 270°만 읽는 Mono다. same은 물리·제어 궤적 해시가 같은 경우다. views는 읽은 추가 깊이 수이며 common은 양쪽에서 첫 영상 해시가 일치한 수다. arrival_home은 인양 유지, 마지막 60프레임 안착, HOME 15프레임과 복귀다. recovered는 엄격한 성공이다.
- [두 블록 대조](controls.csv)는 명령을 관측 회전으로 제한하고 파지 계획 직전에 중단했다. Span은 기존 검사, Mono와 Cross는 각각 한 대와 두 대의 추가 측면 검사다. 값이 1이면 오승인이다. _ms는 관측 준비 전체, mono_ms와 cross_ms는 측면 검사 시간이다. steps는 600 Hz 적분 수다. 미측정값은 빈칸이다.
- [통 가림 진단](bin.csv)은 네 장면의 100개 추가 카메라 위치씩이다. height_mm는 높이, tilt는 수직선과의 각도, bearing은 방위각이다. bin은 단독 통 관측, fusion은 기존 상단 3개와 결합한 결과다. 팔은 움직이지 않았고 실제 작업 성공과 구분한다.
- [집계](totals.csv) · [실행 및 안전 내역](summary.json) · [그림](camera.png)

## 비공개 CPU 실행

| 실행과 배정 | 작업 결과 | 두 블록 |
|---|---|---|
| [monoone](monoone/run.json) · [배정](monoone.json) | [한 대 38](monoone/trials.csv) | [기존 29조건 × 3](monoone/boundary.csv) |
| [monotwo](monotwo/run.json) · [배정](monotwo.json) | [한 대 38](monotwo/trials.csv) | [기존 29조건 × 3](monotwo/boundary.csv) |
| [monothree](monothree/run.json) · [배정](monothree.json) | [한 대 38](monothree/trials.csv) | [기존 29조건 × 3](monothree/boundary.csv) |
| [monofour](monofour/run.json) · [배정](monofour.json) | [한 대 38](monofour/trials.csv) | [기존 29조건 × 3](monofour/boundary.csv) |
| [monopair](monopair/run.json) · [배정](monopair.json) | [두 대 24](monopair/trials.csv) | [신규 52조건 × 3](monopair/boundary.csv) |

실행별 setup.json과 mounts.json에 소스, 원본 버전과 SHA-256을 보존했다. proof.json과 offsets.csv는 기존 블록 확인, sensing.csv는 관측, stages.csv는 상태 전이, options.csv는 계획 후보, returns.csv는 복귀, receipts.csv는 센서 재현 검산이다. 비공개 원본 블록은 각 작업의 `/kaggle/working/all-stock-normal/blocks/`에 있다.

## 재현

저장소 루트의 가상 환경에서 `PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"`를 내보내고 `python research/phase109_monoscore.py`로 수치를 재검산한다. `python -m unittest discover -s tests -p 'test_phase109_mono.py'`로 비교를 확인한다.

[배정](../../research/phase109_monoalloc.py)과 [통 진단](../../research/phase109_monobin.py)은 각 스크립트에 로컬 작업 디렉터리를 첫 인수로 전달한다. [기존 자산](../phase09-scene-check-v1/scene_check.json)이 필요하다. [비공개 코드 생성기](../../research/phase109_book.py)에 작업 폴더와 위 표의 실행 이름을 전달한다. 사용자가 승인한 원래 모델 실행에 한해 기존 읽기 전용 입력을 연결한 비공개 CPU v1을 사용했다. 전송본과 회수본을 각각 실행이름, pull-실행이름에, 상태 및 수치 원장을 실행이름-v1에 두면 `python research/phase109_monoscore.py ../scratch`가 수집과 검증을 다시 한다.
