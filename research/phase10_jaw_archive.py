"""Verify immutable Kaggle receipts, paired commands and complete 30 Hz replays, no local execution."""
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from phase09_adapt_archive import ROOT, digest, notebook, read, verify
from phase10_jaw_spec import BOUND, DECISIONS, JAW_LIMITS, METHODS, TRAIN, VALID, FAULT, SEEDS, permit
from phase10_residual_spec import incident
from phase10_reward import trace

OUT = ROOT/"results/phase10-jaw-v1"
FIG = ROOT/"figures/phase10/jaw"
SOURCE = "958adf3f538c8e002dc29f30beb021da6fb8f1b3972c266e30d7d46c0b61b047"
FILES = ("dose_input.json","jaw_train.csv","jaw_updates.csv","jaw_fit_steps.csv",
         "jaw_validation.csv","jaw_events.csv","jaw_steps.csv","jaw_gate.json","replay.zip")


def target(name):
    return (FIG if name=="replay.zip" else OUT)/name


def collect(base):
    receipt = notebook(base/"job",1,[])
    assert receipt["id"]=="geekdele/so101-phase10-jaw-development"
    assert receipt["private"] and not receipt["gpu"] and receipt["source"]==SOURCE
    folder = base/"out"
    listed = (folder/"files.txt").read_text()
    assert all(k in listed for k in (*FILES,"full.zip","jaw_ppo.pt","jaw_sac.pt"))
    for name in FILES:
        data = (folder/name).read_bytes()
        receipt["outputs"][name] = digest(data)
        path = target(name)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and path.read_bytes()!=data:
            raise ValueError("archive mutation: "+name)
        path.write_bytes(data)
    (OUT/"run.json").write_text(json.dumps(receipt,indent=2)+"\n")


def check_set(trains,valid,fault,gate):
    assert sorted((int(r["seed"]),r["algo"],int(r["replica"])) for r in trains)==sorted(
        (s,k,i) for s in TRAIN for k in ("ppo","sac") for i in SEEDS)
    blocked = {r["algo"] for r in trains if incident(r) or int(r["recontacts"] or 0)}
    tested = {label for label in METHODS if not any(label.endswith(k) for k in blocked)}
    for rows,seeds,methods in ((valid,VALID,tested),(fault,FAULT,
                                               {k for k in tested if k.endswith(("ppo","sac"))})):
        expected = {(s,k) for s in seeds for k in methods}
        assert {(int(r["seed"]),r["policy"]) for r in rows}==expected and len(rows)==len(expected)
    all_rows = trains+valid+fault
    seeds = {r["seed"] for r in all_rows}
    assert len(seeds)==len({r["scene"] for r in all_rows})==len({r["initial"] for r in all_rows})
    seen = set()
    for p in [*(OUT.parent/"phase09-adapt-v1").glob("grid_*_trials.csv"),
              OUT.parent/"phase09-payload-v1/trials.csv",OUT.parent/"phase10-residual-v1/trials.csv"]:
        previous = read(p)
        assert seeds.isdisjoint(r["seed"] for r in previous)
        seen.update(r["scene"] for r in previous)
    assert seen.isdisjoint(r["scene"] for r in all_rows)
    for seed in seeds:
        group = [r for r in all_rows if r["seed"]==seed]
        assert {r["shape"] for r in group}=={("round_bin","square_bin")[int(seed)%2]}
        for k in ("initial","scene","lower_prefix","lower_state","close_prefix","close_state"):
            assert len({r.get(k,"") for r in group})==1,(seed,k)
    assert permit(trains,valid,fault)==(gate["ranks"],gate["eligible"])
    for r in valid:
        assert np.isclose(trace(r)[-1]["total"],float(r["score"]))
    assert len(read(OUT/"jaw_updates.csv"))==12


def check_actions(steps,track):
    d = track
    row = d["meta"]
    active = bool(row["algo"])
    for i,r in enumerate(steps):
        base,delta,u = (float(r[k]) for k in ("jaw_base","jaw_delta","jaw_candidate"))
        assert i==int(r["step"]) and r["stage"]=="close" and r["start"]=="jaw"
        assert base+delta==u and abs(delta)<=BOUND
        if not active or i<DECISIONS[0]:
            assert delta==0
        else:
            segment = int(i>=DECISIONS[1])+1
            z = float(row["decision_"+str(segment)])
            assert float(r["latent"])==z
            expected = BOUND*np.tanh(z)*np.sin(np.pi*(1+i-DECISIONS[segment-1])/17)**2
            assert np.isclose(delta,expected,atol=1e-12)
            assert all(float(r[k])<=bound for k,bound in zip(("jaw_v","jaw_a","jaw_jerk"),JAW_LIMITS))
        if int(r["applied"]):
            frame = int(r["frame"])
            assert r["decision"]=="clear" and int(r["substeps"])==20
            assert float(r["actual"])==u and d["state"][frame]=="GRASP"
            assert d["command"][frame,5]==np.float32(u)
    if row["policy"]!="jaw_fsm" and int(row["complete"]):
        assert len(steps)==50 and all(int(r["applied"]) for r in steps)


def load():
    receipt = json.loads((OUT/"run.json").read_text())
    assert receipt["source"]==SOURCE and receipt["version"]==1
    for name in FILES:
        assert digest(target(name).read_bytes())==receipt["outputs"][name]
    gate = json.loads((OUT/"jaw_gate.json").read_text())
    card = json.loads((OUT/"dose_input.json").read_text())
    assert card==json.loads((OUT.parent/"phase09-adapt-v1/grid_a_input.json").read_text())
    assert gate["card"]==card["card"] and gate["bound"]==BOUND and tuple(gate["limits"])==JAW_LIMITS
    trains = read(OUT/"jaw_train.csv")
    rows = read(OUT/"jaw_validation.csv")
    valid = [r for r in rows if r["split"]=="validation"]
    fault = [r for r in rows if r["split"]=="fault"]
    check_set(trains,valid,fault,gate)
    per_track = defaultdict(list)
    for step in read(OUT/"jaw_fit_steps.csv")+read(OUT/"jaw_steps.csv"):
        per_track[step["track"]].append(step)
    tracks = {}
    with ZipFile(FIG/"replay.zip") as archive:
        assert archive.testzip() is None and len(archive.namelist())==len(trains)+len(rows)
        for r in trains+rows:
            name = r["track"]
            with np.load(BytesIO(archive.read(name+".npz")),allow_pickle=False) as f:
                record = dict(f)
            verify(r,record)
            tracks[name] = dict(record,meta=r,actions=per_track[name])
            check_actions(per_track[name],tracks[name])
    assert per_track.keys()<=tracks.keys()
    for r in valid:
        frames = [int(s["frame"]) for s in per_track[r["track"]] if int(s["applied"])]
        if frames:
            ref = tracks[f"narrow_{r['seed']}_jaw_fsm"]
            np.testing.assert_array_equal(tracks[r["track"]]["command"][frames,:5],ref["command"][frames,:5])
    return tracks


if __name__=="__main__":
    if len(sys.argv)>1:
        collect(Path(sys.argv[1]))
    print("Verified",len(load()),"physical episodes")
