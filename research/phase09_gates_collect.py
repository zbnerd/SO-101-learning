"""Check Kaggle version receipts and export reduced records. Never run the simulator here."""
import json
import sys
from io import BytesIO
from pathlib import Path
from hashlib import sha256
from shutil import copyfile
from zipfile import ZipFile

import numpy as np
from phase09_adapt_archive import source
from phase09_gates_cpu import ROOT, OUT, read, save
from phase09_range_archive import verify

FIG=ROOT/"figures/phase09/gates"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def collect(root,job,version=1):
    folder=root/(job+"out")
    target=OUT/job
    meta,cells=source(root/job)
    live,text=source(root/(job+"src"))
    assert text==cells and live["id"]==meta["id"]=="geekdele/so101-gates-"+job
    assert all(x["is_private"] and not x["enable_gpu"] and not x["enable_internet"] for x in (meta,live))
    assert sorted(x.split("/")[1] for x in meta["kernel_sources"])==sorted(x.split("/")[1] for x in live["kernel_sources"])
    outputs=(folder/"files.txt").read_text().splitlines()
    assert "runtime.json" in outputs
    if (folder/"trials.csv").exists():
        rows=read(folder/"trials.csv")
        assert len({r["track"] for r in rows})==len(rows)
        with ZipFile(folder/"replay.zip") as z:
            for row in rows:
                with np.load(BytesIO(z.read(row["track"]+".npz"))) as data:
                    if int(row.get("horizon",30))==30:
                        verify(row,data)
                    else:
                        assert data["time"][-1]<=int(row["horizon"]) and row["policy"].startswith("path")
        (FIG/job).mkdir(exist_ok=True,parents=True)
        copyfile(folder/"replay.zip",FIG/job/"replay.zip")
    target.mkdir(parents=True,exist_ok=True)
    for p in folder.iterdir():
        if p.suffix in (".csv",".json") and not p.name.startswith("progress"):
            copyfile(p,target/p.name)
    save(target/"run.json",dict(id=meta["id"],version=version,inputs=meta["kernel_sources"],models=meta["model_sources"],
        private=True,gpu=False,source=sha256(json.dumps(cells).encode()).hexdigest(),
        image=live.get("docker_image"),remote=outputs,
        sha256={p.name:digest(p) for p in sorted(folder.iterdir()) if p.suffix in (".csv",".json",".zip")}))
    print(job,"files",len(outputs))


if __name__=="__main__":
    for job in sys.argv[2:]:
        collect(Path(sys.argv[1]),job,int(__import__("os").environ.get("KERNEL_VERSION",2 if job=="chain" else 1)))
