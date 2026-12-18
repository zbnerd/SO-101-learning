"""Verify the three private CPU outputs and build compact 30 Hz pose archives."""
import argparse
import csv
import hashlib
from io import BytesIO
from itertools import takewhile
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np

from phase09_range_layout import LEGACY, POLICIES, jobs, scene

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/phase09-range-v1"
FIG = ROOT/"figures/phase09/range"
BATCHES = ("positions","paired1","paired2")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(row):
    return row["group"], int(row["seed"]), row["policy"]


def verify(row,d):
    steps = int(row["steps"])
    n = (steps+19)//20
    if not (0<=steps<=18000 and int(row["frames"])==steps//20):
        raise ValueError("Invalid physics duration")
    shapes = dict(q=(n+1,6),velocity=(n+1,6),cube=(n+1,7),bin=(7,),others=(3,7),
                  time=(n+1,),state=(n+1,),sensor=(n,3),audit=(n,4),command=(n,6))
    for name,shape in shapes.items():
        if d[name].shape!=shape or (name!="state" and not np.isfinite(d[name]).all()):
            raise ValueError((name,shape))
    if d["state"][-1]!=row["stop"] or row["group"]=="3b" and steps:
        raise ValueError("Invalid terminal status")
    np.testing.assert_allclose(d["time"],np.r_[np.arange(0,steps,20),steps]/600,rtol=5e-6)
    np.testing.assert_allclose(d["time"][-1],float(row["duration"]),atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(d["cube"][:,3:],axis=1),1,atol=1e-6)
    np.testing.assert_allclose(d["cube"][0,:2],[float(row[k]) for k in ("cube_x","cube_y")],atol=1e-7)
    np.testing.assert_allclose(d["bin"][:2],[float(row[k]) for k in ("dest_x","dest_y")],atol=1e-7)
    if int(row["complete"]):
        if not (row["stop"]=="COMPLETE" and n>=60 and d["audit"][-60:,2].all()
                and d["audit"][-15:,3].all() and "RETURN_HOME" in d["state"]
                and d["audit"][:,1].sum()>=60):
            raise ValueError("Missing lift, stable placement or HOME")
    if int(row["strict_complete"])!=int(row["complete"])*int(row["strict"]):
        raise ValueError("Changed strict score")


def compact(row,raw,dt):
    if digest(raw)!=row["sha256"]:
        raise ValueError(row["track"])
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        d = dict(f)
    u = d.pop("commands")
    assert u.shape==(int(row["steps"]),6) and np.isfinite(u).all()
    np.testing.assert_allclose(d["time"],np.r_[np.arange(0,len(u),20),len(u)]*dt)
    if row["preclose"]:
        assert digest(u[:int(row["close_step"])].tobytes())==row["preclose"]
    row["action_sha"] = digest(u.tobytes())
    # Descriptive only. Do not turn a watchdog exit into a completed FSM job.
    for i,name in ((2,"tail_seated"),(3,"tail_home")):
        row[name] = len(list(takewhile(bool,d["audit"][:int(row["frames"]),i][::-1])))
    row["home_pose"] = int(row["tail_home"]>=15 and "RETURN_HOME" in row["states"])
    group,seed,_ = key(row)
    layout = scene(group,seed)
    assert layout.shape==row["shape"] and int(row["draws"])==layout.attempts
    def pose(x,y,yaw,z):
        return [x,y,z,np.cos(yaw/2),0,0,np.sin(yaw/2)]
    np.testing.assert_allclose(d["bin"],pose(*layout.dest,0),atol=1e-7)
    np.testing.assert_allclose(d["cube"][0],pose(*layout.cube,.0145),atol=1e-7)
    if group=="3b":
        for q,(_,x,y,a),z in zip(d["others"],layout.others,(.0125,.0195,.0165),strict=True):
            np.testing.assert_allclose(q,pose(x,y,a,z),atol=1e-7)
    # A mid-interval veto leaves a short final interval. No padding or synthetic motion.
    ends = np.minimum(np.arange(0,len(u),20)+20,len(u))
    d["command"] = u[ends-1]
    for field in ("q","velocity","command","cube","sensor","others"):
        d[field] = d[field].astype(np.float32)
    verify(row,d)
    output = BytesIO()
    np.savez_compressed(output,**d)
    return output.getvalue()


def validate_pairs(rows):
    lookup = {key(r):r for r in rows}
    expected = {(g,s,p) for batch in BATCHES for g,s in jobs(batch)
                for p in (POLICIES if g.startswith("p") else ("fsm",))}
    assert len(rows)==len(lookup)==370 and set(lookup)==expected
    initial = set()
    pairs = []
    for (group,seed,k),base in sorted(lookup.items()):
        if k!="fsm":
            continue
        assert base["initial"] not in initial
        initial.add(base["initial"])
        if not group.startswith("p"):
            continue
        a,b,c,d = [lookup[group,seed,p] for p in POLICIES]
        assert len({r["initial"] for r in (a,b,c,d)})==1
        assert c["preclose"]==d["preclose"] and c["close_step"]==d["close_step"]
        assert a["preclose"]==b["preclose"]
        if not c["preclose"]:
            assert c["action_sha"]==d["action_sha"]
        if not a["preclose"]:
            assert a["action_sha"]==b["action_sha"]
        pairs.append(dict(group=group,seed=seed,initial=a["initial"],shape=a["shape"],
                          act_prefix=a["preclose"],goal_prefix=c["preclose"],
                          goal_close_step=c["close_step"],**{r["policy"]:r["complete"] for r in (a,b,c,d)},
                          **{r["policy"]+"_strict":r["strict_complete"] for r in (a,b,c,d)}))
    return pairs


def pack(source):
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    records,events,runs,merged = [],[],{},{}
    for batch in BATCHES:
        folder = source/batch
        meta = json.loads((folder/"runtime.json").read_text())
        assert meta["batch"]==batch and meta["horizon"]==900
        rows = read(folder/"trials.csv")
        seen = set(jobs(batch))
        ev = read(folder/"events.csv")
        tracks = {r["track"] for r in rows}
        assert tracks=={r["track"] for r in ev}
        runs[batch] = dict(meta,version=1,
            files={n:digest((folder/n).read_bytes()) for n in ("trials.csv","events.csv","traces.zip")})
        events.extend(ev)
        files = {}
        with ZipFile(folder/"traces.zip") as z:
            for row in sorted(rows,key=key):
                group,seed,k = key(row)
                assert (group,seed) in seen
                row["batch"] = batch
                name = row["track"]+".npz"
                data = compact(row,z.read(name),meta["timestep"])
                part = seed%1000//6 if group not in LEGACY else 0
                row["archive"] = f"{group}_{k}_{part}.zip"
                files.setdefault(row["archive"],{})[name] = data
                records.append(row)
        # pA / pB overlap between shards. Collect by reading only the current run's bytes.
        for path,items in files.items():
            merged.setdefault(path,{}).update(items)
    assert runs["paired1"]["models"]==runs["paired2"]["models"]
    records.sort(key=key)
    pairs = validate_pairs(records)
    archives = {}
    for name,items in sorted(merged.items()):
        with ZipFile(FIG/name,"w") as z:
            for entry,data in sorted(items.items()):
                z.writestr(ZipInfo(entry),data)
        archives[name] = digest((FIG/name).read_bytes())
    write("trials.csv",records)
    write("pairs.csv",pairs)
    write("events.csv",sorted(events,key=lambda e:(e["track"],int(e["index"]))))
    (OUT/"runs.json").write_text(json.dumps(dict(base="b39f21b",runs=runs,archives=archives),indent=2)+"\n")


def load():
    archives = json.loads((OUT/"runs.json").read_text())["archives"]
    tracks = {}
    rows = read(OUT/"trials.csv")
    validate_pairs(rows)
    for name,sha in archives.items():
        path = FIG/name
        if digest(path.read_bytes())!=sha:
            raise ValueError("Damaged archive "+name)
        with ZipFile(path) as z:
            for row in rows:
                if row["archive"]!=name:
                    continue
                with np.load(BytesIO(z.read(row["track"]+".npz")),allow_pickle=False) as data:
                    d = dict(data)
                verify(row,d)
                tracks[key(row)] = dict(**d,meta=row)
    if len(tracks)!=len(rows):
        raise ValueError("Missing recordings")
    return tracks


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    pack(cli.parse_args().source)
    print("Verified",len(load()),"tracks")
