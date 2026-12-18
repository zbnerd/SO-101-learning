"""Verify an already saved private release. Never rerun simulation or local fitting."""
from collections import Counter, defaultdict
import csv
import json
import sys
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZipInfo

import numpy as np
from phase09_sight_archive import notebook, ROOT, digest, read, verify
from phase09_payload_protocol import fingerprint
import phase10_residual_spec as cfg

OUT = ROOT/"results/phase10-residual-v1"
FIG = ROOT/"figures/phase10/residual"


def write(name,rows):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def validate(rows,split,modes):
    by_seed = defaultdict(list)
    expected = Counter((g,str(s),e,k) for g,s,e in cfg.cases(split) for k in modes)
    assert Counter((r["group"],r["seed"],r["fault"],r["policy"]) for r in rows)==expected
    for r in rows:
        scene = cfg.fixture(r["group"],int(r["seed"]))
        assert r["scene"]==fingerprint(scene) and int(r["steps"])<=18000
        assert r["shape"]==scene.shape
        assert int(r["strict_complete"])<=int(r["complete"])
        assert int(r["decisions"])<=2
        if r["policy"][0] in "RW":
            energy = []
            for k,bound in (("lower",cfg.BIAS),("close",cfg.JAW)):
                if r.get(k+"_delta"):
                    delta = float(r[k+"_delta"])
                    assert abs(delta)<=bound and (k!="close" or delta>=0)
                    if int(r.get(k+"_applied") or 0):
                        energy.append((delta/bound)**2)
                        maximum = np.array([float(r[k+"_"+x]) for x in ("v","a","jerk")])
                        assert (maximum <= np.array([2.01,6.1,80.])).all()
            if energy:
                np.testing.assert_allclose(float(r["residual_cost"]),np.mean(energy))
            assert bool(energy)==bool(r.get("residual_cost"))
        if split=="train":
            weight = float(r["force_weight"])
            score,time,force = cfg.partial_score({**r,"duration":float(r["duration"]),
                "peak_pad_n":float(r["peak_pad_n"])},weight)
            np.testing.assert_allclose([float(r[k]) for k in ("score","time_cost","force_cost")],
                                       [score,time,force])
        else:
            status = r["reward_label"]
            independent = {"success":100.,"strict":105.,"hazard":-100.,"correct_stop":0.,
                            "failure":-10.}[status]
            if status in ("success","strict"):
                assert int(r["complete"])==1
                independent -= 2*float(r["duration"])/cfg.LIMIT+float(r.get("residual_cost") or 0.)
            np.testing.assert_allclose(float(r["reward"]),independent,atol=1e-8)
        by_seed[r["seed"]].append(r)
    for group in by_seed.values():
        for key in ("scene","initial","lower_state","lower_prefix"):
            assert len({r.get(key,"") for r in group})==1,key
        assert group[0]["initial"]


def load():
    """Small authenticated replay subset. Never synthesize a command for the viewer."""
    if not (OUT/"replay.csv").exists():
        return {}
    hashes = {r["track"]:r for r in read(OUT/"replay.csv")}
    rows = {}
    events = defaultdict(list)
    for table,log in (("trials","events"),("fault","fault_events")):
        if (OUT/(table+".csv")).exists():
            rows.update({r["track"]:r for r in read(OUT/(table+".csv"))})
            for e in read(OUT/(log+".csv")):
                events[e["track"]].append(e)
    tracks = {}
    for name,receipt in hashes.items():
        with ZipFile(FIG/receipt["archive"]) as z:
            b = z.read(name+".npz")
        if digest(b)!=receipt["sha256"]:
            raise ValueError("replay hash")
        row = rows[name]
        with np.load(BytesIO(b),allow_pickle=False) as f:
            data = dict(f)
        verify(row,data)
        key = row["group"], int(row["seed"]), row["policy"]
        tracks[key] = dict(data,meta=row,events=events[name],readings=[])
    return tracks


def archive(raw,version):
    out = raw.with_name(raw.name+"out")
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    info = dict(notebook(raw,out),version=version)
    freeze = json.loads((out/"freeze.json").read_text())
    listing = (out/"files.txt").read_text()
    for name,sha in freeze["sha256"].items():
        if name.endswith(".py"):
            assert digest((ROOT/"research"/name).read_bytes())==sha
        else:
            assert name in listing
    assert "full.zip" in listing and "proposals.zip" in listing and "replay.zip" in listing
    methods = {"train":[k+str(i) for k in "RW" for i in range(3)],"validation":"EGRW",
               "fault":"ER" if freeze["winner"] else "E"}
    if freeze["eligible"]:
        methods["test"] = freeze["eligible"]
    data = {}
    for split,modes in methods.items():
        name = "trials" if split=="test" else split
        data[split] = read(out/(name+".csv"))
        validate(data[split],split,modes)
    all_rows = [r for rows in data.values() for r in rows]
    scenes = {r["scene"] for r in all_rows}
    assert len(scenes)==sum(len(list(cfg.cases(k))) for k in data)
    for name in ("trials","pilot_trials","expert_experts"):
        assert scenes.isdisjoint(r["scene"] for r in read(ROOT/"results/phase09-payload-v1"/(name+".csv")))
    for k in "EGRW":
        assert cfg.eligible([r for r in data["validation"] if r["policy"]==k])==(k in freeze["validation"])
    if "R" in freeze["eligible"]:
        assert freeze["winner"] in ("R","W") and not freeze["unsafe_faults"]
        assert freeze["sha256"]["residual.pt"]==freeze["sha256"][freeze["winner"]+".pt"]
    for name in ("freeze.json","runtime.json","elapsed.json","train.csv","updates.csv",
                 "validation.csv","fault.csv","trials.csv","events.csv","fault_events.csv",
                 "validation_events.csv"):
        if name in ("trials.csv","events.csv") and "test" not in data:
            continue
        assert name in listing
        content = (out/name).read_bytes()
        info["outputs"][name] = digest(content)
        (OUT/name).write_bytes(content)
    compact = []
    info["portable"] = {}
    chunk = []
    def flush():
        index = len(info["portable"])
        archive = "replay.zip" if index==0 else f"replay{index}.zip"
        with ZipFile(FIG/archive,"w") as selected:
            for name,content in chunk:
                selected.writestr(ZipInfo(name+".npz"),content)
                compact.append(dict(track=name,archive=archive,sha256=digest(content)))
        info["portable"][archive] = digest((FIG/archive).read_bytes())
        chunk.clear()
    with ZipFile(out/"replay.zip") as z:
        assert z.testzip() is None
        assert set(z.namelist())=={r["track"]+".npz" for r in all_rows}
        for r in all_rows:
            name = r["track"]+".npz"
            content = z.read(name)
            with np.load(BytesIO(content),allow_pickle=False) as f:
                verify(r,dict(f))
            if r["split"]=="test" or (r["split"]=="fault" and r["fault"] in ("plan","loss")):
                if sum(len(val) for _,val in chunk)+len(content)>3300000:
                    flush()
                chunk.append((r["track"],content))
    if chunk:
        flush()
    write("replay",compact)
    (OUT/"run.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    archive(Path(sys.argv[1]),int(sys.argv[2]))
