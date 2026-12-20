"""Private CPU-only evaluation. Mount user-saved read-only v2s without training data."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from phase09_adapt_notebook import prepare, ROOT


def build(base, out, job):
    prepare(base, out, "dose")
    path = out/"kernel-metadata.json"
    meta = json.loads(path.read_text())
    original = out/meta["code_file"]
    book = json.loads(original.read_text())
    cells = book["cells"]
    slug = "so101-real4367-"+job
    meta.update(id="geekdele/"+slug, title="SO101 Real4367 "+job.title(), code_file=slug+".ipynb")
    meta["kernel_sources"] = [s for s in meta["kernel_sources"]
                              if "expert-train" not in s and "full-video" not in s]
    meta["kernel_sources"] += ["geekdele/so101-"+s+"-4367-offline/2" for s in ("bc-act","diffusion")]
    assert meta["is_private"] and not meta["enable_gpu"] and not meta["enable_internet"]
    data = ROOT/"results/phase09-pair-v1"
    files = [data/"training.json",ROOT/"research/phase09_pair_probe.py"]
    if job!="probe":
        files += [ROOT/"research/phase09_pair_roll.py", data/"protocol.json"]
        if job!="dev":
            files.extend([data/"freeze.json",data/"weights.json"])
    for f in files:
        cell = deepcopy(cells[-3])
        cell["source"] = "%%writefile /kaggle/temp/so101_full/"+f.name+"\n"+f.read_text()
        cells.insert(-2,cell)
    command = ["phase09_pair_probe.py"] if job=="probe" else ["phase09_pair_roll.py",job]
    cells[0]["source"] = "# 9r-g 실물 사전학습 1에폭 · "+job+"\n고정된 정책의 CPU 추론만 수행한다."
    cells[-2]["source"] = "## 진행률\n평가 기록을 저장한다. 학습과 가중치 변경은 없다."
    cells[-1]["source"] = f"subprocess.run([sys.executable,'-u',*{command!r}],cwd=work,check=True)"
    (out/meta["code_file"]).write_text(json.dumps(book,ensure_ascii=False))
    path.write_text(json.dumps(meta,indent=2))
    original.unlink()


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
