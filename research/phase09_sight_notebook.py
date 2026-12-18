"""Build new private CPU versions from goal-viewer v1. No job submission."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from phase09_active_notebook import make, ROOT


def build(base, out, job):
    domain = job in ("domain-probe","domain-v2")
    legacy = job=="domain-v2"
    make(base,out,"source-audit" if domain else "active-view")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    old = out/meta["code_file"]
    nb = json.loads(old.read_text())
    job = "domain" if legacy else job
    notebook = "sight-dev" if job in ("sight-pilot","sight-test","sight-link","sight-probe") else job
    stem = "so101-phase09-"+notebook
    meta.update(id="geekdele/"+stem, title="SO101 Phase09 "+notebook.title(),code_file=stem+".ipynb")
    cells = nb["cells"]
    if legacy:
        from subprocess import check_output
        for c in cells[2:-1]:
            head = c["source"].split("\n",1)[0]
            if head.endswith("/phase09_place_motion.py"):
                c["source"] = head+"\n"+check_output(
                    ["git","show","65c189b:research/phase09_place_motion.py"],cwd=ROOT,text=True)
    if domain:
        meta["kernel_sources"].append("geekdele/so101-phase09-full-video")
        extra = ["phase09_domain_probe.py"]
        args = ["phase09_domain.py" if legacy else extra[0]]
        cells[0]["source"] = "# 9r-b · 동결 모델 6개의 행동과 입력 의존도\n실제 명령 전송 및 학습 없음."
    else:
        extra = ["phase09_range.py","pick.json","phase09_sight.py","phase09_sight_motion.py",
                 "phase09_sight_task.py","phase09_sight_eval.py"]
        if job.startswith("sight-test"):
            extra.append("phase09_sight_protocol.py")
        args = ["phase09_sight_eval.py",job]
        if job=="sight-probe":
            extra.append("phase09_sight_probe.py")
            args = [extra[-1]]
        cells[0]["source"] = "# 9q · 단일 큐브 능동 관측 및 경로 검증\n비공개 CPU / "+job
    for name in extra:
        f = ROOT/("results/phase09-pick-v3" if name=="pick.json" else "research")/name
        if legacy:
            name = args[0]
        cell = deepcopy(cells[-2])
        cell["source"] = "%%writefile /kaggle/temp/so101_full/"+name+"\n"+f.read_text()
        cells.insert(-1,cell)
    cells[-1]["source"] = f"subprocess.run([sys.executable,'-u',*{args!r}],cwd=work,check=True)"
    old.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("job")
    args = parser.parse_args()
    build(args.base,args.out,args.job)
