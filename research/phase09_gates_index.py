"""Index this study's tracked sources, versioned CPU outputs and public summaries."""
from pathlib import Path
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/phase09-gates-v1"
INDEX="reports/phase09_gates_index.md"
REPO="https://github.com/zbnerd/SO-101-learning/blob/main/"
JOBS=dict(pixels="HOME 세 프레임과 재심사",vision="동결 인식기와 상자·마스크",shadow="승인 단일 조건 반사실",
          oracle="출발 관문 분리",entry="초기 거부 경로",paths="경로와 형상",sweep="경로 대안",controls="위험 대조",
          reference="교정 검사 대조",development="제어기 개발",axes="IK 잔차·독립 축",chain="T5 단일 큐브",
          tilts="피치 조정 단독",ledger="기록기 무영향",compress="압축 및 학습용 참조",graph="다중 물체 최초 계획",
          branch="복수 해 초기화",calibrated="분리 IK와 압축 재검사",holdout="동결 계획 검증")
ROLES={"run":"원격 파일 목록과 버전","inventory":"완료 원장과 파일 검증","runtime":"환경·설정",
       "replay":"축약 수치 재생","queries":"계획 질의","edges":"후보와 기각 사유","sizes":"에피소드 용량",
       "summary":"계획 수와 비용","checksums":"마운트 재확인","trials":"물리 결과","events":"상태 전이",
       "commands":"제어 기록","freeze":"동결 제어기","planning":"동결 계획 규약","dataset_manifest":"저장본 출처",
       "storage_scale":"규모별 외삽","storage_totals":"형식별 실측","paired":"대응 비교","changes":"성공 전환",
       "attribution":"거부 요인","chain_summary":"피치와 사전 계획 비교","candidates":"후보 탐색과 접촉",
       "storage_verified":"저장 실측","phase09_expert_schema":"원장 스키마","masks":"검출 마스크"}
SECTIONS={"research":"구현과 분석","tests":"자동 검사","reports":"상세 보고서","figures":"그림과 재생 자료",
          "results":"실험 지표","docs":"데이터 사전"}


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).splitlines()


def main():
    # Only include files from this series, including staged additions.
    paths=set(git("diff","--name-only","942daa6","--cached"))|{INDEX}
    paths={p for p in paths if "/" not in p or p.startswith(("research/phase09_gates","research/phase09_expert",
           "research/phase09_tamp","docs/phase09_expert","tests/test_phase09_gates","tests/test_phase09_tamp",
           "tests/test_phase09_expert","tests/test_phase09_pack","results/phase09-gates-v1/","figures/phase09/gates/","reports/phase09_"))}
    paths=sorted(paths,key=lambda p:(p.split("/")[0] if "/" in p else "",p))
    lines=["# Phase 9s·9t·9u 결과 찾기","",
           "[독립 물리 비교](phase09_gates.md) · [작업 계획](phase09_tamp.md) · [저장 비교](phase09_expert.md) · [스키마와 품질](phase09_expert_spec.md) · [참고 문헌](phase09_expert_literature.md)","",
           "## 비공개 Kaggle CPU 버전","",
           "실행 당시 코드와 버전은 각 링크에 있다. 출력 기준 경로는 `/kaggle/working/`이다. 파일 목록 열의 run.json에서 remote는 상대 경로, source는 노트북 셀 해시다. 원본·학습용 블록은 해당 비공개 버전에서만 읽는다.","",
           "|실험|용도|출력 파일 수|목록|","|---|---|---:|---|"]
    for p in sorted(OUT.glob("*/run.json")):
        r=json.loads(p.read_bytes())
        assert r["private"] and not r["gpu"]
        job=p.parent.name
        link=f"https://www.kaggle.com/code/{r['id']}/versions/{r['version']}"
        lines.append(f"|[{job} v{r['version']}]({link})|{JOBS.get(job,'동결 물리 비교')}|{len(r['remote'])}|[run.json](../{p.relative_to(ROOT)})|")
    lines.extend(["","[chain v1](https://www.kaggle.com/code/geekdele/so101-gates-chain/versions/1)은 Path 참조 오류로 중단했다. 물리 결과는 v2만 사용했다.",
                  "","## 재현 순서","",
                  "저장된 버전의 코드와 연결 입력을 먼저 확인한다. 일괄 재제출하지 않는다. 다음은 압축 검증 버전의 소스와 지표만 확인하는 예다. 재구성 시 [생성기](../research/phase09_gates_cpu.py)에 기존 비공개 goal-viewer 템플릿 폴더, 비어 있는 출력 폴더, 실험명을 전달한다. 초기 탐색 구현은 해당 저장 버전의 셀을 기준으로 한다.","",
                  "```bash",f"cd {ROOT}",'tmp=$(mktemp -d)',
                  'kaggle kernels pull geekdele/so101-gates-compress/1 -m -p "$tmp"',
                  'kaggle kernels files geekdele/so101-gates-compress/1',
                  'kaggle kernels output geekdele/so101-gates-compress/1 --file-pattern "^compression[.]csv$" -p "$tmp"',
                  'cmp "$tmp/compression.csv" results/phase09-gates-v1/compress/compression.csv',
                  ".venv/bin/python research/phase09_gates_results.py",
                  ".venv/bin/python research/phase09_tamp_results.py graph branch calibrated"+(" holdout" if (OUT/"holdout/summary.csv").is_file() else ""),
                  ".venv/bin/python research/phase09_expert_results.py",
                  ".venv/bin/python research/phase09_expert_quality.py",
                  ".venv/bin/python research/phase09_expert_budget.py",
                  ".venv/bin/python research/phase09_expert_viewer.py --save",
                  ".venv/bin/python research/phase09_gates_viewer.py --check",
                  ".venv/bin/python research/phase09_gates_viewer.py --seed 3802005 --policy T5",
                  "```","",f"## 파일별 경로와 GitHub 링크 {len(paths)}개"])
    section=None
    for name in paths:
        path=Path(name)
        key=path.parts[0] if "/" in name else ""
        title=SECTIONS.get(key,"운영·설계·결정")
        if section!=title:
            section=title
            lines.extend(["","### "+title,"","|용도|절대 경로|","|---|---|"])
        purpose=ROLES.get(path.stem,JOBS.get(path.parent.name,title))
        lines.append(f"|{purpose}|[`{ROOT/name}`]({REPO+name})|")
    (ROOT/INDEX).write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
