"""Build only. Each submission uses a fresh private CPU slug."""
import json
from copy import deepcopy
from pathlib import Path
import sys
from phase09_sight_notebook import build, ROOT


def create(base, out, job, entry, *args):
    build(base,out,"sight-test")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    old = out/meta["code_file"]
    nb = json.loads(old.read_text())
    stem = "so101-phase09-"+job
    meta.update(id="geekdele/"+stem,title="SO101 Phase09 "+job.title(),code_file=stem+".ipynb")
    assert meta["is_private"] and not (meta["enable_gpu"] or meta["enable_internet"])
    cells = nb["cells"]
    cells[0]["source"] = "# 9q-e~g 단일 큐브 · "+job+"\nCPU 전용. 채점 정보와 관측을 분리한다."
    for f in sorted((ROOT/"research").glob("phase09_payload_*.py")):
        if f.stem.endswith(("_viewer","_report","_notebook","_archive")):
            continue
        cell = deepcopy(cells[-2])
        cell["source"] = "%%writefile /kaggle/temp/so101_full/"+f.name+"\n"+f.read_text()
        cells.insert(-1,cell)
    if entry in ("fit","eval","data","validation"):
        meta["kernel_sources"] += ["geekdele/so101-phase09-"+v for v in ("scale-gpu","goal-bc")]
    if entry=="fit":
        meta["kernel_sources"].append("geekdele/so101-phase09-"+args[0])
    if entry in ("eval","validation") and args[0]!="-":
        meta["kernel_sources"].append("geekdele/so101-phase09-"+args[0])
    cmd = ["phase09_payload_"+entry+".py",*args]
    cells[-1]["source"] = f"subprocess.run([sys.executable,'-u',*{cmd!r}],cwd=work,check=True)"
    old.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    create(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
