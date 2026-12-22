"""Match Kaggle versions against prepared sources and audit every reduced playback."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch
from zipfile import ZipFile
import json
import sys
import numpy as np
import phase09_pitch_collect as old
from phase10_rpl_notebook import FIG, OUT, digest, save, load

JOBS={"fusion":1,"depth":1,"episodes":1,"masks":3,"check":3,"reuse":2,"seg":1,"bridge":1,"paths":2,"routes":1,"real-views":3,"real-labels":1,"transfer-check":2,"sim2real":1,"cross":2,"domain":2,"field-check":1,"coverage":1,"field-v2":1,"receipt-v2":1,"consensus":1,"census":1,"full-real":1,"command-bank":1,"full-check":1,"action-check":1,"actions-real":1,"mix-bank":1,"resume-audit":1,"full-continue":1,"review-parent":1,
      "actions-guard":1,"full-continue-receipt-v2":1,"full-shift":1,"mix-select":1,"mix-inputs":1,"mix-screen":1,"full-twins":2,
      "actions-guard-receipt-v2":1,"mix-screen-audit":1,"actions-horizon":1,"mix-repeat":1,
      "repeat-804":1,"repeat-805":1,"mix-absent":1,"mix-mine":1,"mix-negative":1,"mix-panel":1,"mix-vote":1,"mix-neg-check":1,"negative-random":1,"negative-hard":1,"negative-buffers":1,"whole-check":1,"whole-mix":1,"whole-verify":1,"whole-errors":1}


def collect(folder,job):
    v=JOBS[job]
    ref=job+str(v)
    meta,cells=old.source(folder/(job if v==1 else f"{job}-v{v}"))
    live,saved=old.source(folder/(ref+"src"))
    assert cells==saved and meta["id"]==live["id"]=="geekdele/so101-rpl-"+job
    gpu=job in ("routes","seg","sim2real","full-real","actions-real","full-continue","actions-guard","mix-screen","mix-repeat","mix-negative","whole-mix")
    for x in (meta,live):
        assert x["is_private"] and x["enable_gpu"]==gpu and not x["enable_internet"] and not x["enable_tpu"]
        if gpu:
            assert x["machine_shape"]=="NvidiaTeslaT4"
    assert sorted(i.split("/")[1] for i in meta["kernel_sources"])==sorted(i.split("/")[1] for i in live["kernel_sources"])
    assert sorted(meta.get("model_sources",[]))==sorted(live.get("model_sources",[]))
    path=OUT/job
    path.mkdir(exist_ok=True)
    info=dict(id=meta["id"],version=v,private=True,gpu=gpu,inputs=meta["kernel_sources"],
              models=meta.get("model_sources",[]),source=sha256(json.dumps(cells).encode()).hexdigest())
    if not gpu:
        raw=folder/(ref+"out")
        listing=(raw/"files.txt").read_text().splitlines()
        files=set(listing)
        info.update(count=len(listing),inventory=digest(raw/"files.txt"),collected={})
        if job in ("episodes","bridge"):
            rows=old.read(raw/"trials.csv")
            with patch.object(old,"allocation",lambda job:OUT/(job+".json")):
                old.check(rows,old.read(raw/"receipts.csv"),files,job)
            assert load(raw/"runtime.json")["allocation"]==digest(OUT/(job+".json"))
            with ZipFile(raw/"replay.zip") as z:
                assert z.testzip() is None and len(z.namelist())==len(rows)
                for r in rows:
                    with np.load(BytesIO(z.read(r["track"]+".npz"))) as d:
                        old.verify(r,d)
            (FIG/job).mkdir(parents=True,exist_ok=True)
            copyfile(raw/"replay.zip",FIG/job/"replay.zip")
            info["collected"]["replay.zip"]=digest(raw/"replay.zip")
        for p in [*raw.iterdir(),raw/"rpl_masks/masks_info.json",raw/"review/counts.json"]:
            if job=="review-parent" and p!=raw/"review/counts.json":
                continue
            if (job.startswith("real-") or job in ("transfer-check","cross")) and p.name not in {"sample.json","quality.json","counts.csv","cross.csv","transfer.json"}:
                continue
            if p.relative_to(raw).as_posix() not in files or p.name.startswith("progress") or p.suffix not in (".csv",".json"):
                continue
            info["collected"][p.name]=digest(p)
            copyfile(p,path/p.name)
        assert info["collected"]
    save(path/"run.json",info)
    print(job,v,info.get("count","manual GPU"))


if __name__=="__main__":
    for name in sys.argv[2:] or JOBS:
        collect(Path(sys.argv[1]),name)
