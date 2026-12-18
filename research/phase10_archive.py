"""Audit downloaded versioned metrics and compact replay. Runs no environment or model."""
from collections import Counter, defaultdict
import csv
from io import BytesIO
from pathlib import Path
import json
from zipfile import ZipFile,ZipInfo

import numpy as np
from phase09_range_archive import ROOT, read, digest, verify, key
from phase10_baseline import read_audit
from phase10_reward import trace, score

OBS = ROOT/"results/phase10-observation-v1"
OUT = ROOT/"results/phase10-control-v1"
FIG = ROOT/"figures/phase10/control"


def save(path, rows):
    with path.open("w",newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f,fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def notebook(root,name,version,files):
    def contents(folder):
        meta = json.loads((folder/"kernel-metadata.json").read_text())
        nb = json.loads((folder/meta["code_file"]).read_text())
        return meta,["".join(c["source"]).strip() for c in nb["cells"]]
    m,source = contents(root/name)
    saved,back = contents(root/(name+"src"))
    assert source==back
    assert m["id"]==saved["id"] and sorted(m["kernel_sources"])==sorted(saved["kernel_sources"])
    for info in (m,saved):
        assert info["is_private"] and not any(info[k] for k in ("enable_gpu","enable_tpu","enable_internet"))
    path = root/(name+"out")
    listing = (path/"files.txt").read_text()
    assert all(f in listing for f in files)
    return dict(id=m["id"],version=version,inputs=m["kernel_sources"],private=True,
                docker=saved.get("docker_image"),cells=len(source),device="CPU",
                source=digest(json.dumps(source).encode()),
                outputs={f:digest((path/f).read_bytes()) for f in files})


def observation(root):
    stages = [("bench",1,"api.json benchmarks.csv timings.csv"),
              ("train",2,"options.csv learning.csv decisions.csv selection.json")]
    info = {}
    for name,version,files in stages:
        info[name] = notebook(root,name,version,files.split())
        for f in files.split():
            p = OBS/f
            data = (root/(name+"out")/f).read_bytes()
            assert not p.exists() or p.read_bytes()==data
            p.write_bytes(data)
    (OBS/"runs.json").write_text(json.dumps(info,indent=2)+"\n")
    check_observation()


def check_observation():
    opt = read(OBS/"options.csv")
    lookup = {(r["seed"],r["action"]):r for r in opt}
    assert len(opt)==len(lookup)
    population = defaultdict(set)
    for r in opt:
        population[r["split"]].add(r["seed"])
        assert len(json.loads(r["features"]))==30
    assert {k:len(v) for k,v in population.items()}==dict(train=80,valid=24,test=40)
    assert all(len({r[k] for r in opt})==144 for k in ("initial","scene","seed"))
    assert not {r["scene"] for r in opt}&{v["scene"] for v in read_audit()["pairs"].values()}
    decisions = read(OBS/"decisions.csv")
    assert len(decisions)==7*3*24+6*40
    for row in decisions:
        r = lookup[row["seed"],row["action"]]
        assert row["reason"]==r["reason"] and r["split"]==row["split"]
        assert int(row["success"])==(r["success"]=="True") and row["reward"]==r["reward"]
    assert len(read(OBS/"learning.csv"))==7*3*36
    for job in json.loads((OBS/"runs.json").read_text()).values():
        for f,sha in job["outputs"].items():
            assert digest((OBS/f).read_bytes())==sha


def incidents(rows):
    return sum(score(r)=="hazard" or int(r["off_target"]) for r in rows)


def validate(rows,freeze):
    expected = {(g,int(s),k) for g,s in freeze["assignments"] for k in freeze["eligible"] if k not in "TJLR" or int(s)>=3411000}
    assert {key(r) for r in rows}==expected and len(rows)==len(expected)
    assert freeze["seconds"]==30
    for r in rows:
        assert r["outcome"]==score(r)
        assert abs(float(r["reward"])-trace(r)[-1]["total"])<1e-6
        assert 0<=int(r["steps"])<=18000 and not 3101000<=int(r["seed"])<=3101099
    for k in freeze["eligible"]:
        if freeze["job"]=="attribution":
            assert {int(r["seed"]) for r in rows if r["policy"]==k}==set(read_audit()["failed"])
            continue
        sample = [r for r in rows if r["policy"]==k and int(r["seed"])>=3411000]
        assert Counter((r["group"],r["shape"]) for r in sample)=={
            (g,h):15 for g in ("narrow","cube","bin","both") for h in ("round_bin","square_bin")}


def integrate(root,name,version=1):
    path = root/(name+"out")
    OUT.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    freeze = json.loads((path/"freeze.json").read_text())
    assert freeze["job"]==name
    dev = read(path/"dev_trials.csv")
    for k,check in freeze["checks"].items():
        sample = [r for r in dev if r["policy"]==k]
        assert len(sample)==8 and incidents(sample)==check["risks"]
        assert sum(int(r["complete"]) for r in sample)==check["success"]
        assert (k in freeze["eligible"])==bool(check["success"] and not check["risks"])
    rows = read(path/"trials.csv") if freeze["eligible"] else []
    validate(rows,freeze)
    files = sorted([p.name for p in path.glob("*.csv") if "progress" not in p.name])
    meta = notebook(root,name,version,files+["freeze.json","replay.zip"])
    for f in files+["freeze.json"]:
        if f!="trials.csv":
            (OUT/(name+"_"+f)).write_bytes((path/f).read_bytes())
    meta["archives"] = {}
    with ZipFile(path/"replay.zip") as src:
        assert src.testzip() is None
        blocks = [[]]
        size = 0
        for r in rows+dev:
            entry = r["track"]+".npz"
            data = src.read(entry)
            with np.load(BytesIO(data),allow_pickle=False) as z:
                verify(r,dict(z))
            if size+len(data)>3400000:
                blocks.append([])
                size = 0
            size += len(data)
            blocks[-1].append((r,entry,data))
        for i,block in enumerate(blocks):
            if not block:
                continue
            archive = FIG/(name+str(i)+".zip")
            with ZipFile(archive,"w") as out:
                for r,entry,data in block:
                    out.writestr(ZipInfo(entry),data)
                    r.update(archive=archive.name,replay_sha=digest(data))
            meta["archives"][archive.name] = digest(archive.read_bytes())
    if rows:
        save(OUT/(name+"_trials.csv"),rows)
    save(OUT/(name+"_development.csv"),dev)
    (OUT/(name+"_run.json")).write_text(json.dumps(meta,indent=2)+"\n")


def load(include_development=False):
    tracks = {}
    for path in sorted(OUT.glob("*_run.json")):
        meta = json.loads(path.read_text())
        job = path.name.split("_")[0]
        freeze = json.loads((OUT/(job+"_freeze.json")).read_text())
        rows = read(OUT/(job+"_trials.csv")) if freeze["eligible"] else []
        validate(rows,freeze)
        obs = defaultdict(list)
        sources = ["readings"] if rows else []
        if include_development:
            dev = read(OUT/(job+"_development.csv"))
            assert len(dev)==len(freeze["checks"])*8
            for r in dev:
                r["withheld"] = int(r["policy"] not in freeze["eligible"])
            rows.extend(dev)
            sources.append("dev_readings")
        for source in sources:
            for r in read(OUT/(job+"_"+source+".csv")):
                obs[r["track"]].append(r)
        count = len(tracks)
        for f,sha in meta["archives"].items():
            assert digest((FIG/f).read_bytes())==sha
            with ZipFile(FIG/f) as archive:
                for r in rows:
                    if r["archive"]!=f:
                        continue
                    data = archive.read(r["track"]+".npz")
                    assert digest(data)==r["replay_sha"]
                    with np.load(BytesIO(data),allow_pickle=False) as z:
                        d = dict(z)
                    verify(r,d)
                    assert key(r) not in tracks
                    tracks[key(r)] = dict(**d,meta=r,readings=obs[r["track"]])
        assert len(tracks)-count==len(rows)
    return tracks


if __name__=="__main__":
    import sys
    root = Path(sys.argv[1])
    if len(sys.argv)==2:
        observation(root)
    else:
        integrate(root,sys.argv[2],int(sys.argv[3]))
