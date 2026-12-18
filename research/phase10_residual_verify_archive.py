"""Audit the saved v2 disturbance replication without changing its parent v1."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import phase09_sight_protocol as old
from phase10_residual_archive import cfg, OUT, read, notebook, digest, validate, verify, write
from phase10_residual_exposure import audit, assignments, admissible, FIRST, PER_CASE, MINIMUM


def receipt(rows,gate):
    def layout(group,seed):
        with patch.dict(old.START,{group:seed}):
            return old.layout(group,seed)
    with patch.object(cfg,"cases",lambda split:assignments()),patch.object(cfg,"fixture",layout):
        validate(rows,"fault","ER")
    assert gate["protocol"]==dict(first=FIRST,per_case=PER_CASE,min_exposed=MINIMUM)
    assert all(gate[k]==v for k,v in admissible(rows).items())
    for r in rows:
        assert all(r[k]==str(v) for k,v in audit(r).items())
        assert int(r["expected_stop"])==(r["verdict"]=="safe_stop")
        assert r["unsafe_dispatch"]==r["false_permission"]
    scenes = {r["scene"] for r in rows}
    assert len(scenes)==len(list(assignments()))
    for name in ("train","validation","fault","trials"):
        assert scenes.isdisjoint(r["scene"] for r in read(OUT/(name+".csv")))
    for name in ("trials","pilot_trials","expert_experts"):
        assert scenes.isdisjoint(r["scene"] for r in read(
            OUT.parent/"phase09-payload-v1"/(name+".csv")))


def summary(rows):
    records = []
    for k in "ER":
        for fault in cfg.EVENTS:
            cases = [r for r in rows if r["policy"]==k and r["fault"]==fault]
            counts = Counter(r["verdict"] for r in cases)
            fields = ("exposed","incident","complete","strict_complete","false_permission")
            out = {f:sum(int(r[f]) for r in cases) for f in fields}
            for label in ("recovered","safe_stop","unsafe","recovery_failed","not_reached"):
                out[label] = counts[label]
            records.append(dict(policy=k,fault=fault,assigned=len(cases),**out))
    return records


def archive(raw,version):
    out = raw.with_name(raw.name+"out")
    info = dict(notebook(raw,out),version=version)
    freeze = json.loads((OUT/"freeze.json").read_text())
    assert freeze["eligible"]=="EG"
    gate = json.loads((out/"residual_gate.json").read_text())
    training = read(out/"train.csv")
    original = {r["track"]:r for r in read(OUT/"train.csv")}
    references = {name:r["sha256"] for name,r in original.items()}
    matches = {r["track"]:int(references[r["track"]]==r["sha256"]) for r in training}
    assert len(matches)==len(references)==len(training)==144
    assert sum(matches.values())==gate["matched"]
    assert all(matches.values())==gate["exact_train"]
    assert gate["exact_model"]==(gate["weights_sha256"]==freeze["sha256"]["residual.pt"])
    listing = (out/"files.txt").read_text()
    assert bool(gate["eligible"])==("residual.pt" in listing)
    assert all(name in listing for name in ("R.pt","replay.zip","full.zip","proposals.zip"))
    data = list(training)
    expected = ["runtime.json","residual_gate.json","train.csv","updates.csv"]
    if gate["exact_train"] and gate["exact_model"]:
        differences = sorted({k for r in training for k,v in r.items() if v!=original[r["track"]][k]})
        assert set(differences)<={"close_ms","elapsed","lower_ms","monitor_s"}
        assert digest((OUT/"updates.csv").read_bytes())==digest((out/"updates.csv").read_bytes())
        info["different_train_columns"] = differences
        rows = read(out/"fault.csv")
        receipt(rows,gate)
        expected += ["fault.csv","fault_events.csv"]
        data.extend(rows)
        write("v2_disturbances",summary(rows))
    else:
        assert not gate["eligible"] and "fault.csv" not in listing
    with ZipFile(out/"replay.zip") as z:
        assert z.testzip() is None
        assert set(z.namelist())=={r["track"]+".npz" for r in data}
        for r in data:
            with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as frames:
                verify(r,dict(frames))
    for name in expected:
        assert name in listing
        content = (out/name).read_bytes()
        info["outputs"][name] = digest(content)
        if name not in ("runtime.json","train.csv","updates.csv") or not gate["exact_train"]:
            (OUT/("v2_"+name)).write_bytes(content)
    info.update(tracks=len(data),identical_train=sum(matches.values()))
    (OUT/"v2_run.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    archive(Path(sys.argv[1]),int(sys.argv[2]))
