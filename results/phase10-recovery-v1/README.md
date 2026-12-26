# Phase 10.9 후속 원장 · 운반 거부 7건

[한국어 보고서](../../reports/phase10_recovery.md) · [조건별 집계](summary.csv) · [장면별 결과](paired.csv) · [복귀 소요 프레임](timing.csv) · [안전 여유 부족 확인](witness.csv) · [실행 및 SHA-256](runs.json)

이전에 거부된 장면만 정한 회귀 실험이다. 기존 Validation 2건과 진단 5건의 소속을 유지했다. 표본 단위는 하나의 장면이며 후보, 오프셋, 반복 실행은 추가 표본이 아니다. 이 원장과 파생 기록은 학습과 모델 선정에서 제외한다.

| 디렉터리 | 원장 조건 | 바뀌는 부분 |
|---|---|---|
| [recovery](recovery/trials.csv) | base, home, carry, both | 원래 C, 복귀 검사·직행만, 운반·배치 외곽만, 두 변경 결합 |
| [via](via/trials.csv) | via | both에서 접근 외곽과 관측 중심 깊이 검사를 연결하고 기존 HOME 경유점 우선 순서 사용 |
| [focus](focus/trials.csv) | focus | via에서 검증된 직행을 우선 |
| [settle](settle/trials.csv) | settle | focus에서 정지 중복 9프레임만 제외하고 다시 검사 |

후속 세 노트북의 내부 arm은 모두 both다. 조건 구별은 노트북과 원본 트랙을 함께 사용한다. 마지막 장면 성공을 합집합으로 계산하지 않는다. 각 조건을 별도로 보고한다.

- 각 디렉터리의 `trials.csv`는 원래 FSM 종료 사유와 독립 채점 결과다. `stages.csv`에 순서와 시계를 기록한다. `options.csv`는 한 후보에서 실제로 검사한 배치 오프셋별 행이다. 선택은 후보 단위이고 실행 여부는 실측 단계로 확인한다. 조기 통과로 뒤 오프셋을 검사하지 않은 경우 성공·실패를 부여하지 않는다.
- `returns.csv`에는 실제 복귀 계획을 평가한 경우만 나온다. recovery에서는 이 단계에 진입하지 않아 빈 파일이다. `home15`는 관측값이고 `home`은 FSM의 복귀 완료다. `seated60`과 `seated_before_home`은 각각 종료 직전 및 복귀 직전 60프레임 안정 관측이다. 공식 `placed`에는 작업 정상 종료도 필요하다. `recovered`는 안착, 복귀와 Strict를 모두 요구한다.
- `sensing.csv`는 후속 세 조건의 접근 검사와 같은 자세에서 얻은 두 바닥 관측 결과다. settle에는 명령 승인과 분리한 어깨 검사도 들어 있다. `upper_mm`은 실제 물체와의 거리가 아니라 여유를 포함한 관측 외곽까지의 잔여 거리 상한이다.
- `proof.json`, `offsets.csv`는 원본 블록 7개와 기존 234개 거부의 대조본이다. `mounts.json`은 입력 해시, `setup.json`은 환경과 소스, `receipts.csv`는 각 새 비공개 블록의 인덱스·페이로드·매니페스트 해시다. 다운로드한 CSV 원본은 바이트 그대로 보존한다.
- [고정 작업대 폐루프](controls.csv), [HOME 자세 표본](endpoints.csv), [접근 검사](entry_controls.csv), [빈 통 검사](crop_controls.csv)는 별도 대조군이다. 센서 원본, 가중치와 중간 명령은 저장소에 포함하지 않는다.

## 재현

저장소 루트에서 기존 연구 환경을 사용한다. 저장된 지표를 다시 검산할 때는 네트워크와 학습 가중치가 필요 없다. 그림에는 Noto Sans CJK가 필요하다.

```bash
export PYTHONPATH="$PWD/research:$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python research/phase109_recovery_score.py
python research/phase109_recovery_plot.py
python -m unittest discover -s tests -p 'test_phase109*.py'
```

별도 대조군 재실행은 원래 SHA 검증을 통과하는 MuJoCo 3.3.7과 `.venv/so101-assets/robotstudio_so101`을 사용한다. 고정 작업대의 등록 소켓과 깊이 카메라만 쓰며 7건의 동결 검출기를 대신하지 않는다.

```bash
python research/phase109_home_controls.py
python research/phase109_endpoint_check.py
python research/phase109_sensor_controls.py
```

7건 전체 실행에는 지정된 비공개 Notebook Output 권한이 필요하다. [빌더](../../research/phase109_book.py)에 작업 디렉터리와 recovery, focus, via, settle 중 하나를 인수로 주면 버전 고정 입력의 오프라인 CPU 노트북을 만든다. 재실행 시 별도 비공개 출력에 보존한다. 각 실행의 /kaggle/working/blocks/ 아래에 원본 센서, 제어와 채점을 채널별로 보존한다. 상태와 버전별 파일 목록을 확인하고 이 디렉터리와 같은 이름의 CSV·JSON만 회수한다.

[검산기](../../research/phase109_recovery_score.py)에 별도 작업 루트를 넘기면 각 JOB의 제출본 JOB/, 저장본 pull-JOB/, 상태·목록(status, files)과 내려받은 지표가 있는 JOB-v1/을 대조한다. 검산기는 저장된 코드 셀과 재생성한 소스 묶음, 비공개·CPU·인터넷 차단, 원본 해시, 새 장면 지문 및 첫 940개 명령의 일치 여부를 확인한다. 중단된 동작의 물리 성공 여부는 추정하지 않는다.
