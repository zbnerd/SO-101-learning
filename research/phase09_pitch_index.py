"""Index the staged and published 9v/9w/9x/9y delta only. Exclude personal and private files."""
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/phase09-pitch-v1"
INDEX="reports/phase09_pitch_index.md"
REPO="https://github.com/zbnerd/SO-101-learning/blob/main/"
ROLES=dict(run="원격 목록 및 해시",replay="30 Hz 수치 재생",freeze="배치와 제어기 동결",runtime="실행 환경",
    trials="폐루프 실행 결과",events="상태 전이",views="목적지 재관측",looks="베이스 회전",angles="후보 피치",
    solver="각도 제안별 IK",choices="T5 후보",poses="예측 경로",receipts="원장 영수증",matrix="동일 배치의 완료와 실패",
    summary="단계별 통과",statistics="전체 분모와 통계",pairs="대응 전환과 검정",interaction="인식 및 피치 교호작용",
    failures="실패 단계",veto="출발 대조군",negative="모듈 대조군",regression="과거 회귀",overlap="거부 조건 중복",
    audit="물리 저장본 검사",plans="센서와 정답 계획",errors="추정 차이",tracks="단기 연관",variants="인식 처리 방식",
    contrasts="계획 전환",detection="검출 지표",gaps="후보 간섭",integrity="저장본 SHA-256",detections="물체 관측",
    endpoints="정답 IK",reroute="우회 경로",extended="시간 진단",trajectory="동일 배치 관절 시계열",
    completion="완료율과 조건부 결과",workspace="작업공간",tradeoffs="소요 시간과 전환",development="개발 사전 등록")
ROLES.update(geometry="형상 오차",planning="다중 물체 탐색",clearance="방향별 간격",timing="계획 시간 및 확인 단계",
             stages="형상과 정밀 검사",shadow="계획 전용 대조",witness="탐색 결과",boundary="형상 포함과 오판",
             associations="관측 조건별 집계",geometry_summary="형상 비교 요약",comparison="제어기 쌍별 비교")
TITLES={"research":"연구 코드","tests":"자동 검사","reports":"보고서","figures":"그래프와 재생 기록","results":"지표"}
JOBS=dict(development="개발 및 회귀",review="동결 결과 사후 점검",sensing="저장 관측 진단")


JOBS.update({"x-shapes":"실행 없는 형상·출발 진단","x-dev":"9x 개발 및 회귀","x-multi":"다중 물체 계획 비교"})


JOBS.update({"y-check":"9y 센서 복원·추적 대조","x-audit":"9x 센서·물리 원장 대조","y-probe":"9y 정지 진단·안전 대조",
             "y-dev":"9y 개발·회귀","y-audit":"9y 센서·물리 원장 대조"})
ROLES.update(probe="9y 진단 배치와 안전 조건",requests="추가 관측 요청",first="첫 회전 판정",safety="안전 음성 대조",
             witness="계획 발견",blind="관측 자세와 간격",detect="센서 검출",oracle="정답 개입 비교",
             perception="출발과 작업 지표",effects="대응 비교",teacher="사후 평가",sources="원자료 목록")


ROLES.update(challenge="객체 단위 대조 사전 명세", challenges="객체 단위 교란 반응", restored="원본 대조",
             clearance_cases="거부 자세 고정 목록", clearance_posthoc="접촉과 간격 구간 대조",
             clearance_summary="재관측 거부 검증 요약", initial_margin="회전 전 여유",
             paired_effects="동일 배치 변화와 신뢰구간", support_check="보정 외곽 여유",precheck="후보 선택 대조",
             verification="원장 대조 집계", detector_summary="물체 검출과 추적 지표", review="재관측과 계획 회복")
ROLES.update(route_response="경로 재확인과 재계획 결과", route_candidates="재계획 전후 후보별 결과",
             changes="동일 시드의 확인 및 완료 변화", replanning="경로 재관측의 효과",
             scene_evidence="장면 거부 시행별 가림과 미분류 픽셀 관측 수",
             phase09_pitch_ytrace="탐색 재시도와 장면 거부 분석", test_phase09_ytrace="기록 귀속 및 동점 대조",
             phase09_yviewer="인식 및 재관측 뷰어 조작법", phase09_pitch_redesign="9y 독립 결과 및 진단")


def main():
    delta=subprocess.check_output(["git","diff","--cached","--name-only","8c50707"],cwd=ROOT,text=True)
    files={p for p in delta.splitlines() if "/" not in p or p.startswith(("research/phase09_pitch",
        "reports/phase09_pitch","reports/phase09_y","tests/test_phase09_y",
        "figures/phase09/redesign/","results/phase09-redesign-v1/","figures/phase09/pitch/","results/phase09-pitch-v1/","tests/test_phase09_pitch",
        "research/phase09_gates_ledger.py","results/phase09-fusion-v1/","figures/phase09/fusion/"))}
    lines=["# 9v·9w·9x·9y 산출물과 재현","",
           "[실행 및 평가](phase09_pitch.md) · [인식과 공간 진단](phase09_pitch_perception.md) · [9x 통합](phase09_pitch_fusion.md) · [9y 인식](phase09_pitch_redesign.md) · [결정](../DECISIONS.md)","",
           "## 비공개 Kaggle CPU 저장본","",
           "버전별 루트는 `/kaggle/working/`이다. 파일명은 각 run.json의 remote에 있다. 원본은 Kaggle에서만 열고 독립 평가 자료를 학습에 쓰지 않는다.","",
           "|버전|용도|원격 파일 수|목록|","|---|---|---:|---|"]
    lines.append("|[y-dev v1](https://www.kaggle.com/code/geekdele/so101-pitch-y-dev/versions/1)|메서드 이름 충돌로 실행 오류, 평가 제외|미집계|[보존 명세](../results/phase09-redesign-v1/development.json)|")
    for path in sorted([*OUT.glob("*/run.json"),*(ROOT/"results/phase09-fusion-v1").glob("*/run.json"),*(ROOT/"results/phase09-redesign-v1").glob("*/run.json")]):
        info=json.loads(path.read_text())
        assert info["private"] and not info["gpu"]
        job=path.parent.name
        if job.startswith("x-final-"):
            JOBS[job]="9x 독립 40개 × 동결 후보"
        if job.startswith("y-final-"):
            JOBS[job]="9y 독립 40개 × 동결 후보"
        link=f"https://www.kaggle.com/code/{info['id']}/versions/{info['version']}"
        lines.append(f"|[{job} v{info['version']}]({link})|{JOBS.get(job,'독립 40개 × 8조건')}|{len(info['remote'])}|[목록](../{path.relative_to(ROOT)})|")
    lines.extend(["","## 재현 방법","",
          "저장 버전의 코드와 입력 목록을 우선한다. 같은 실험을 다시 제출하지 않는다. 아래 명령은 시뮬레이션을 수행하지 않는다. `$BASE`는 기존 비공개 goal-viewer 노트북 템플릿, `$TMP`는 별도 작업 폴더다. 동결 원본과 가중치는 덮어쓰지 않는다.","",
          "```bash","cd "+str(ROOT),
          "kaggle kernels pull geekdele/so101-phase09-goal-viewer -m -p \"$BASE\"",
          ".venv/bin/python research/phase09_pitch_cpu.py \"$BASE\" \"$TMP/test-a\" test-a",
          ".venv/bin/python research/phase09_pitch_aux.py \"$BASE\" \"$TMP/sensing\" sensing",
          ".venv/bin/python research/phase09_pitch_stats.py",
          ".venv/bin/python research/phase09_pitch_plots.py",
          ".venv/bin/python research/phase09_pitch_viewer.py --check",
          ".venv/bin/python research/phase09_pitch_xcpu.py \"$BASE\" \"$TMP/x-shapes\" x-shapes",
          ".venv/bin/python research/phase09_pitch_xstats.py",
          ".venv/bin/python research/phase09_pitch_viewer.py --fusion --check",
          ".venv/bin/python research/phase09_pitch_evidence.py",
          ".venv/bin/python research/phase09_pitch_ycpu.py \"$BASE\" \"$TMP/y-probe\" y-probe",
          '.venv/bin/python research/phase09_pitch_ycpu.py "$BASE" "$TMP/y-check" y-check',
          ".venv/bin/python research/phase09_pitch_yplots.py",
          '.venv/bin/python research/phase09_pitch_ycpu.py "$BASE" "$TMP/y-dev" y-dev',
          '.venv/bin/python research/phase09_pitch_yclearcpu.py "$TMP/y-dev"',
          ".venv/bin/python research/phase09_pitch_ybounds.py",
          'for job in y-final-a y-final-b y-final-c y-audit; do',
          '    .venv/bin/python research/phase09_pitch_ycpu.py "$BASE" "$TMP/$job" "$job"',
          'done',
          ".venv/bin/python research/phase09_pitch_ystats.py",
          ".venv/bin/python research/phase09_pitch_ytrace.py",
          ".venv/bin/python research/phase09_pitch_yviewer.py --check","```","",
          "원격 검증에는 [회수 코드](../research/phase09_pitch_collect.py)가 원본 생성 폴더, 저장 버전에서 회수한 같은 이름+src 폴더, 파일 목록 files.txt와 지표를 넣은 같은 이름+out 폴더를 요구한다. zip은 30 Hz 궤적과 상태만 담는다. 비공개 원장의 센서와 마스크는 별도로 마운트한 `--blocks` 아래에서만 읽는다."])
    group=None
    for name in sorted(files|{INDEX},key=lambda p:(p.split("/")[0] if "/" in p else "",p)):
        p=Path(name)
        chapter=TITLES.get(p.parts[0],"연구 관리")
        if chapter!=group:
            group=chapter
            lines.extend(["","## "+chapter,"","|용도|파일 경로 및 GitHub 링크|","|---|---|"])
        role=ROLES.get(p.stem,chapter)
        if p.name=="interaction.csv" and "phase09-redesign-v1" in p.parts:
            role="비적용 · 9y에는 기존 2×2 조합이 없어 빈 표"
        lines.append(f"|{role}|[`{ROOT/name}`]({REPO+name})|")
    (ROOT/INDEX).write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
