"""Validate saved Kaggle CPU records, then freeze the admitted policies."""
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
import sys
from zipfile import ZipFile

import numpy as np

from phase09_adapt_archive import source
from phase09_pair_protocol import OUT, ROOT, RISK, JOBS
from phase09_range_archive import read, verify

FIG = ROOT/"figures/phase09/pair"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def write(path, rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def receipt(base,job,version):
    cfg,cells=source(base/job)
    saved,remote=source(base/(job+"src"))
    assert cfg["id"]==saved["id"]=="geekdele/so101-real4367-"+job and remote==cells
    assert all(m["is_private"] and not (m["enable_gpu"] or m["enable_internet"]) for m in (saved,cfg))
    assert sorted(s.removesuffix("/2") for s in cfg["kernel_sources"])==sorted(
        s.removesuffix("/2") for s in saved["kernel_sources"])
    folder=base/(job+"out")
    names=set((folder/"files.txt").read_text().splitlines())
    required={"weights.json","probe.csv"} if job=="probe" else {
        "trials.csv","events.csv","decisions.csv","runtime.json","replay.zip","full.zip"}
    if job=="dev":
        required.update(f"loaded{r}.json" for r in range(3))
    assert required<=names
    assert all((folder/k).is_file() for k in required-{"full.zip"})
    return dict(kernel=cfg["id"],version=version,inputs=cfg["kernel_sources"],
                cells=sha256(json.dumps(cells).encode()).hexdigest(),image=saved.get("docker_image"),
                gpu=False,private=True,outputs={p.name:digest(p) for p in sorted(folder.iterdir())
                if p.suffix in (".csv",".zip",".json")})


def risk(row):
    return any(int(row.get(k) or 0) for k in RISK) or row["reason"] in (
        "overload","sensor_invalid","collision_alarm","joint_limit","motion_limit")


def screen(rows,protocol):
    dev=set(tuple(item) for item in protocol["dev"])
    assert len(dev)==6 and len(rows)==len(dev)*len(protocol["controllers"])
    assert {(r["group"],int(r["seed"]),r["policy"]) for r in rows}=={
        (g,s,k) for g,s in dev for k in protocol["controllers"]}
    decisions={}
    for name in protocol["controllers"]:
        sample=[r for r in rows if r["policy"]==name]
        complete=sum(int(r["complete"]) for r in sample)
        incidents=sum(risk(r) for r in sample)
        assert all(not int(r["complete"]) or name=="fsm" or int(r["learned"]) for r in sample)
        decisions[name]=dict(complete=complete,risk=incidents,
            accepted=(complete>=protocol["min_complete"] and incidents<=protocol["max_incidents"]
                      and not name.endswith("_direct")))
    return decisions


def freeze(rows):
    protocol=load(OUT/"protocol.json")
    decisions=screen(rows,protocol)
    eligible=[k for k,v in decisions.items() if v["accepted"]]
    assert "fsm" in eligible
    cases=protocol["test"]
    assert [r[0] for r in cases]==[g for g in JOBS for _ in range(30)]
    # Three disjoint partitions, balanced within each distribution. All variants run together.
    jobs={f"test-{key}":cases[i::3]+protocol["regression"][i::3] for i,key in enumerate("abc")}
    doc=dict(protocol=digest(OUT/"protocol.json"),dev=digest(OUT/"dev/trials.csv"),
             weights=digest(OUT/"weights.json"),eligible=eligible,results=decisions,jobs=jobs)
    path=OUT/"freeze.json"
    assert not path.exists() or load(path)==doc
    dump(path,doc)
    print("Frozen",eligible)


def paired(rows,jobs,labels):
    assert len(rows)==len(jobs)*len(labels)
    for group,s in jobs:
        sample=[r for r in rows if (r["group"],int(r["seed"]))==(group,s)]
        assert len(sample)==len(labels) and {r["policy"] for r in sample}==set(labels)
        for field in ("scene","initial"):
            assert sample[0][field] and len({r[field] for r in sample})==1,(s,field)
        for stage,include in (("lower",("fsm","jaw","lower")),("close",("fsm","jaw"))):
            for field in ("state","prefix"):
                assert len({r.get(stage+"_"+field) for r in sample if r["scope"] in include})==1,(s,stage,field)


def collect(base,job,version):
    info=receipt(base,job,version)
    folder=base/(job+"out")
    if job=="probe":
        assert load(folder/"weights.json")==load(OUT/"weights.json")
        copyfile(folder/"probe.csv",OUT/"probe.csv")
        dump(OUT/"probe.json",info)
        return
    protocol=load(OUT/"protocol.json")
    assert protocol["sources"]==digest(OUT/"training.json")
    if job=="dev":
        weights=load(folder/"loaded0.json")
        assert all(load(folder/f"loaded{i}.json")==weights for i in (1,2))
        assert not (OUT/"weights.json").exists() or load(OUT/"weights.json")==weights
        dump(OUT/"weights.json",weights)
        jobs,labels=protocol["dev"],protocol["controllers"]
    else:
        plan=load(OUT/"freeze.json")
        jobs,labels=plan["jobs"][job],plan["eligible"]
        assert plan["weights"]==digest(OUT/"weights.json")
        assert plan["protocol"]==digest(OUT/"protocol.json")
        assert plan["dev"]==digest(OUT/"dev/trials.csv")
    rows=read(folder/"trials.csv")
    paired(rows,jobs,labels)
    for row in rows:
        if row["group"]!="old":
            assert row["scene"]==protocol["scenes"][row["seed"]]
        if row["scope"]!="direct":
            assert not int(row["fallback"])
            assert not int(row["complete"]) or row["policy"]=="fsm" or int(row["learned"])
    runtime=load(folder/"runtime.json")
    assert runtime["controllers"]==labels and abs(runtime["dt"]-1/600)<1e-8
    assert runtime["job"]==job and runtime["weights"]==protocol["sources"]
    forces=[]
    with ZipFile(folder/"replay.zip") as z:
        assert set(z.namelist())=={r["track"]+".npz" for r in rows}
        for r in rows:
            with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as f:
                d=dict(f)
            verify(r,d)
            sensor=d["sensor"]
            if len(sensor):
                forces.append(dict(track=r["track"],reason=r["reason"],
                    peak_left_n=float(sensor[:,0].max()),peak_right_n=float(sensor[:,1].max()),
                    peak_load_n=float(sensor[:,2].max()),end_jaw_rad=float(d["q"][-1,5]),
                    terminal_left_n=float(sensor[-1,0]),terminal_right_n=float(sensor[-1,1]),
                    terminal_load_n=float(sensor[-1,2]),end_target_rad=float(d["command"][-1,5])))
    dst=OUT/job
    dst.mkdir(exist_ok=True)
    for name in ("trials.csv","events.csv","decisions.csv"):
        if (folder/name).exists():
            copyfile(folder/name,dst/name)
    write(dst/"sensors.csv",forces)
    dump(dst/"run.json",dict(info,runtime=runtime))
    (FIG/job).mkdir(exist_ok=True,parents=True)
    copyfile(folder/"replay.zip",FIG/job/"replay.zip")
    if job=="dev":
        freeze(rows)
    print(job,len(rows),"verified")


if __name__=="__main__":
    collect(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
