"""Check private 9p telemetry against original results and pack small viewer tracks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/phase09-goal-viewer-v1"
PLOTS = ROOT/"figures/phase09/goal/replay"
KEYS = ("fsm","bc","act","diffusion","goal","goal_history","residual")
DEFAULTS = (2963000,2963000,2963000,2951004,2964001,2964001,2962000)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def original(row):
    """Compare the same scope. Residual has no lift or HOME outcome."""
    k,s = row["policy"],row["seed"]
    source = ROOT/"results/phase09-goal-v1"
    fields = ["collision"]
    if k in ("fsm","bc","act"):
        ref, = [r for r in rows(source/"jaw_test.csv") if (r["policy"],r["seed"])==(k,s)]
        fields.extend(("issued","strict","drop","shape","stop","reason"))
        assert ref["command_sha"]==row["prefix"]
    elif k=="diffusion":
        folder = ROOT/"results/phase09-act-probe-v1"
        ref, = [r for r in rows(folder/"jaw.csv") if (r["policy"],r["seed"])==(k,s)]
        steps = [r for r in rows(folder/"jaw_steps.csv") if (r["policy"],r["seed"])==(k,s)]
        targets = "".join(r["target"] for r in steps if int(r["applied"]))
        assert hashlib.sha256(targets.encode()).hexdigest()==row["target_sha"]
        assert ref["command_sha"]==row["prefix"]
        fields.extend(("issued","shape","steps","stop","reason"))
    elif k=="goal":
        ref, = [r for r in rows(source/"goal_test.csv") if (r["mode"],r["seed"])==(k,s)]
        fields.extend(("entry","strict","qualified","reason","stop","shape","drop"))
    elif k=="goal_history":
        ref, = [r for r in rows(ROOT/"results/phase09-goal-contact-v1/history_control.csv")
                if r["seed"]==s]
        fields.extend(("entry","prefix","strict","qualified","reason","shape","drop","complete"))
        np.testing.assert_allclose(float(ref["push_mm"]),float(row["push_mm"]),atol=1e-7)
    elif k=="residual":
        ref, = [r for r in rows(source/"residual.csv") if (r["mode"],r["seed"])==(k,s)]
        fields.extend(("prefix","qualified","reason"))
        assert row["segment"]==ref["success"] and row["complete"]=="0"
        np.testing.assert_allclose(float(ref["peak_n"]),float(row["peak_n"]),atol=1e-7)
    else:
        raise ValueError(k)
    if k not in ("goal_history","residual"):
        fields.extend(("initial","frames","bilateral","lift","hold","placed","complete"))
        for col in ("max_rise_mm","closest_mm"):
            np.testing.assert_allclose(float(ref[col]),float(row[col]),atol=1e-6,rtol=0)
    for col in fields:
        assert ref[col]==row[col],(k,s,col,ref[col],row[col])


def verify(r,d):
    n = int(r["frames"])
    shapes = dict(q=(n+1,6),velocity=(n+1,6),cube=(n+1,7),time=(n+1,),bin=(7,),
                  state=(n+1,),sensor=(n,3),audit=(n,4),command=(n,6))
    for key,shape in shapes.items():
        if d[key].shape!=shape or (key!="state" and not np.isfinite(d[key]).all()):
            raise ValueError((key,shape))
    if int(r["steps"])!=20*n or d["state"][-1]!=r["stop"] or d["time"][0]!=0:
        raise ValueError("Timeline mismatch")
    np.testing.assert_allclose(np.diff(d["time"]),1/30,rtol=5e-6)
    np.testing.assert_allclose(np.linalg.norm(d["cube"][:,3:],axis=1),1,atol=1e-6)
    if int(r["complete"]):
        if not (d["audit"][-60:,2].all() and d["audit"][-15:,3].all()
                and d["audit"][:,1].any() and "RETURN_HOME" in d["state"]):
            raise ValueError("Missing lift, stable placement or HOME")
    if r["policy"]=="residual" and "LIFT" in d["state"]:
        raise ValueError("Residual must end before lift")


def pack(source):
    records = rows(source/"view_check.csv")
    files = {}
    assert len(records)==len({(r["policy"],r["seed"]) for r in records})==14
    OUT.mkdir(exist_ok=True,parents=True)
    PLOTS.mkdir(exist_ok=True,parents=True)
    for r in records:
        original(r)
        name = r["policy"]+"_"+r["seed"]+".npz"
        path = source/name
        assert sha(path)==r["sha256"]
        with np.load(path,allow_pickle=False) as archive:
            d = dict(archive)
        assert int(d.pop("complete"))==int(r["complete"])
        u = d.pop("commands")
        assert u.shape==(int(r["frames"]),20,6) and np.isfinite(u).all()
        # Each frame retains the final applied command. Full substeps stay on Kaggle.
        d["command"] = u[:,-1]
        for key in ("q","velocity","cube","sensor","command"):
            d[key] = d[key].astype(np.float32)
        verify(r,d)
        np.savez_compressed(PLOTS/name,**d)
        files[name] = sha(PLOTS/name)
    shutil.copyfile(source/"view_check.csv",OUT/"view_check.csv")
    (OUT/"checksums.json").write_text(json.dumps(files,sort_keys=True,indent=2)+"\n")


def load():
    files = json.loads((OUT/"checksums.json").read_text())
    tracks = {}
    for r in rows(OUT/"view_check.csv"):
        key,seed = r["policy"],int(r["seed"])
        if key not in KEYS or (key,seed) in tracks:
            raise ValueError((key,seed))
        path = PLOTS/f"{key}_{seed}.npz"
        if sha(path)!=files[path.name]:
            raise ValueError(f"Damaged replay: {path}")
        with np.load(path,allow_pickle=False) as data:
            d = dict(data)
        verify(r,d)
        tracks[key,seed] = dict(**d,meta=r)
    for key,default in zip(KEYS,DEFAULTS):
        if (key,default) not in tracks:
            raise ValueError(f"Missing {key} default")
    return tracks


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    pack(parser.parse_args().source)
    print(len(load()),"verified tracks")
