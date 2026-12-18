"""Check saved versions, per-frame audit, hashes and matched handoff states. No local trials."""
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from phase09_range_archive import ROOT, read, key, digest, verify
from phase09_adapt_design import screen, SIZES, SEEDS
from phase09_adapt_selection import WINNER, TRANSFER


OUT = ROOT/"results/phase09-adapt-v1"
FIG = ROOT/"figures/phase09/adapt"


def source(path):
    meta = json.loads((path/"kernel-metadata.json").read_text())
    book = json.loads((path/meta["code_file"]).read_text())
    return meta,["".join(c["source"]).strip() for c in book["cells"]]


def notebook(base,version,names,manifest=None):
    saved,copy = source(base.with_name(base.name+"src"))
    if base.exists():
        m,cells = source(base)
        assert cells==copy
    else:
        # A source tree may have changed since submission, notably shared 10h.
        # Require the committed receipt when checking an archive-only retrieval.
        prior = json.loads((OUT/"runs.json").read_text())[base.name]
        m,cells = saved,copy
        assert prior["id"]==m["id"] and prior["version"]==version
        assert digest(json.dumps(copy).encode())==prior["source"]
    for k in ("id","enable_gpu","enable_tpu","enable_internet","is_private"):
        assert m[k]==saved[k]
    assert sorted(m["kernel_sources"])==sorted(saved["kernel_sources"])
    assert m["is_private"] and not any(m[k] for k in ("enable_tpu","enable_internet"))
    if m["enable_gpu"]:
        assert saved["machine_shape"]=="NvidiaTeslaT4"
    info = dict(id=m["id"],private=True,version=version,inputs=m["kernel_sources"],
                image=saved.get("docker_image"),gpu=m["enable_gpu"],
                source=digest(json.dumps(cells).encode()),outputs={})
    if m["enable_gpu"]:
        info.update(machine=saved["machine_shape"],no_run=True)
    if names:
        folder = base.with_name(base.name+"out")
        listed = (folder/"files.txt").read_text()
        for name in names:
            assert name in listed
            data = (folder/name).read_bytes()
            info["outputs"][name] = digest(data)
            if not base.exists():
                assert prior["outputs"][name]==info["outputs"][name]
            path = (FIG if name.endswith(".zip") else OUT)/name
            if name==manifest:
                doc = json.loads(data)
                if "sim" in doc:
                    doc["sim"].pop("files")
                data = (json.dumps(doc,indent=2)+"\n").encode()
            path.write_bytes(data)
    return info


def validate(rows,scores):
    assert len(scores)==24 and (WINNER,TRANSFER)==screen(scores)
    assert {r["mode"] for r in scores}=={"scratch","full","head","vision","mix","state","zero","sim100"}
    assert {int(r["points"]) for r in scores}=={691}
    selected = json.loads((OUT/"pilot.json").read_text())["selected"]
    methods = {"classical"}|{k+"_scratch" for k in TRANSFER}|{k+"_"+r["mode"] for k,r in selected.items()}
    seeds = set(range(3301000,3301006))
    assert len(rows)==len(seeds)*len(methods)
    assert {key(r) for r in rows}=={("narrow",s,k) for k in methods for s in seeds}
    for s in seeds:
        sub = [r for r in rows if int(r["seed"])==s]
        for f in ("initial","scene","lower_state","lower_prefix","close_state","close_prefix"):
            assert len({r[f] for r in sub})==1,(f,s)
    previous = read(OUT.parent/"phase09-payload-v1"/"trials.csv")
    assert {r["scene"] for r in rows}.isdisjoint(r["scene"] for r in previous)


def validate_factor(rows):
    methods = {"classical","diffusion_full","diffusion_random_mix"}
    keys = {("narrow",s,k) for k in methods for s in range(3301000,3301006)}
    assert len(rows)==len(keys) and {key(r) for r in rows}==keys
    refs = {r["seed"]:r for r in read(OUT/"trials.csv") if r["policy"]=="classical"}
    for r in rows:
        ref = refs[r["seed"]]
        for f in ("initial","scene","lower_state","lower_prefix","close_state","close_prefix"):
            assert r[f] and r[f]==ref[f], (r["track"],f)
    fit = json.loads((OUT/"factor.json").read_text())
    pilot = json.loads((OUT/"pilot.json").read_text())
    assert len(fit)==2
    assert {r["mode"] for r in fit}=={"full","random_mix"}
    assert {r["split"] for r in fit}=={pilot["sim"]["split_sha256"]}


def load(section="pilot"):
    rows = read(OUT/"trials.csv")
    validate(rows,read(OUT/"pilot.csv"))
    manifest = json.loads((OUT/"runs.json").read_text())
    assert section in ("pilot","factor")
    if section=="factor":
        rows = read(OUT/"factor_trials.csv")
        validate_factor(rows)
    job,file = ("pilot","replay.zip") if section=="pilot" else ("efficiency","factor_replay.zip")
    path = FIG/file
    assert digest(path.read_bytes())==manifest[job]["outputs"][file]
    tracks = {}
    with ZipFile(path) as z:
        assert z.testzip() is None
        for r in rows:
            with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as f:
                d = dict(f)
            verify(r,d)
            tracks[key(r)] = dict(**d,meta=r,readings=[])
    return tracks


def pack(root,jobs):
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    path = OUT/"runs.json"
    runs = json.loads(path.read_text()) if path.exists() else {}
    if "pilot" in jobs:
        runs["pilot"] = notebook(root/"pilot",1,("pilot.csv","curve.csv","pilot.json","trials.csv",
                                                 "events.csv","steps.csv","replay.zip"),"pilot.json")
        assert "full.zip" in (root/"pilotout"/"files.txt").read_text()
    if "efficiency" in jobs:
        runs["efficiency"] = notebook(root/"efficiency",2,("prefix.csv","loss.csv","prefix.json",
                                                "factor_trials.csv","factor_steps.csv","factor_events.csv",
                                                "factor.json","factor_curve.csv","factor_probe.csv","prefix_probe.csv",
                                                "factor_replay.zip"))
        assert "factor_full.zip" in (root/"efficiencyout"/"files.txt").read_text()
        rows = read(OUT/"prefix.csv")
        assert len(rows)==36
        for n in SIZES:
            for s in SEEDS:
                pair = [r for r in rows if int(r["size"])==n and int(r["seed"])==s]
                assert {r["mode"] for r in pair}=={"scratch",TRANSFER[WINNER]}
                assert len({r["stream"] for r in pair})==1
    if "gpu" in jobs:
        runs["gpu"] = notebook(root/"gpu",1,())
    path.write_text(json.dumps(runs,indent=2)+"\n")
    if "pilot" in jobs:
        assert len(load())==42
    if "efficiency" in jobs:
        assert len(load("factor"))==18


if __name__=="__main__":
    pack(Path(sys.argv[1]),sys.argv[2:])
