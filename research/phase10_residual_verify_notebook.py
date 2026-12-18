"""Build a separate v2 using only the already archived v1 hashes as references."""
from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from phase10_residual_notebook import build, ROOT


def prepare(base,out,archive):
    build(base,out)
    decision = json.loads((archive/"freeze.json").read_text())
    metadata = json.loads((out/"kernel-metadata.json").read_text())
    notebook = out/metadata["code_file"]
    nb = json.loads(notebook.read_text())
    with (archive/"train.csv").open() as f:
        tracks = {r["track"]:r["sha256"] for r in csv.DictReader(f)}
    assert len(tracks)==144 and decision["winner"]=="R" and decision["eligible"]=="EG"
    source = {k:v for k,v in decision["sha256"].items() if k.endswith(".py")}
    for name,wanted in source.items():
        assert sha256((ROOT/"research"/name).read_bytes()).hexdigest()==wanted
    references = dict(eligible="EG",winner="R",tracks=tracks,code=source,
                      weights_sha256=decision["sha256"]["residual.pt"])
    cells = nb["cells"]
    cells[0]["source"] = "# Phase 10d·f · 기존 v1 보류 유지 · 훈련과 가중치 일치 후 새로운 외란 검증"
    for name in ("phase10_residual_exposure.py","phase10_residual_recheck.py","residual_v1.json"):
        text = json.dumps(references,indent=2) if name.endswith(".json") else (ROOT/"research"/name).read_text()
        c = deepcopy(cells[-2])
        c["source"] = "%%writefile /kaggle/temp/so101_full/"+name+"\n"+text
        cells.insert(-1,c)
    cells[-1]["source"] = cells[-1]["source"].replace("'phase10_residual_run.py'",
                                                    "'phase10_residual_recheck.py'")
    notebook.write_text(json.dumps(nb,ensure_ascii=False))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
