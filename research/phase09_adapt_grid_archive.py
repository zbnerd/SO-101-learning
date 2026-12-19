"""9r. Verify paired 30 Hz recordings and freeze development eligibility before Test."""
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from phase09_adapt_archive import FIG, OUT, digest, key, notebook, read, source, verify
from phase09_adapt_grid import CARD, VERSION
from phase09_adapt_matched_gate import RISK

DEV = list(range(3302000,3302006))
BATCHES = {k:list(range(s,s+10)) for k,s in zip("abc",(3304000,3304010,3304020))}
FILES = ("dose_input.json","dose_trials.csv","dose_steps.csv","dose_events.csv","replay.zip")
FREEZE = OUT/"grid_freeze.json"


def methods():
    nominated = json.loads((OUT/"grid.json").read_text())["rollout"]
    return [r["name"]+"_"+role for r in read(OUT/"grid_scores.csv") if r["seed"]=="43"
            for role in (("jaw","close","lower_only","both") if r["name"] in nominated else ("jaw",))]


def check_pairs(rows,seeds,policies):
    required = {("narrow",s,k) for s in seeds for k in ["classical",*policies]}
    assert len(required)==len(rows) and {key(r) for r in rows}==required
    assert len({r["scene"] for r in rows})==len(seeds)
    for s in seeds:
        items = [r for r in rows if int(r["seed"])==s]
        assert {r["shape"] for r in items}=={("round_bin","square_bin")[s%2]}
        for field in ("initial","scene","lower_state","lower_prefix"):
            assert len({r.get(field) for r in items})==1,(s,field)
        assert items[0]["initial"] and items[0]["scene"]
        # Before closure, compare only policies with the same descent controller.
        groups = defaultdict(list)
        for r in items:
            k = r["policy"]
            groups[k.split("_43_")[0] if k.endswith(("_lower_only","_both")) else "fsm"].append(r)
        for group in groups.values():
            for field in ("close_state","close_prefix"):
                assert len({r.get(field) for r in group})==1,(s,field)


def screen(rows):
    policies = methods()
    check_pairs(rows, DEV, policies)
    results = {}
    for name in policies:
        sample = [r for r in rows if r["policy"]==name]
        success = sum(int(r["complete"]) for r in sample)
        risk = sum(any(int(r[k] or 0) for k in RISK) for r in sample)
        assert all(not int(r["complete"]) or int(r["learned"])>0 for r in sample)
        results[name] = dict(success=success, risk=risk, accepted=success>=1 and risk==0)
    return dict(eligible=[k for k in policies if results[k]["accepted"]],results=results,
                card=CARD,dev=DEV,batches=BATCHES,protocol="narrow",control="classical",
                horizon_s=30,criterion=24,risk_keys=list(RISK),
                dev_sha=digest((OUT/"grid_dev_trials.csv").read_bytes()))


def names(tag):
    return {n:"grid_"+tag+"_"+n.removeprefix("dose_") for n in FILES}


def collect(base,tag):
    job = "dose" if tag=="dev" else "exam"+tag
    record = OUT/f"grid_{tag}_run.json"
    if (base/job).exists():
        receipt = notebook(base/job,1,[])
    else:
        receipt = json.loads(record.read_text())
        meta,cells = source(base/(job+"src"))
        assert meta["id"]==receipt["id"] and receipt["version"]==1
        assert meta["is_private"] and not (meta["enable_gpu"] or meta["enable_internet"])
        assert sorted(meta["kernel_sources"])==sorted(receipt["inputs"])
        assert digest(json.dumps(cells).encode())==receipt["source"]
    assert not receipt["gpu"] and receipt["private"] and VERSION[:-2] in receipt["inputs"]
    assert receipt["id"]=="geekdele/so101-phase09-adapt-"+("dose" if tag=="dev" else "exam-"+tag)
    folder = base/(job+"out")
    listed = set((folder/"files.txt").read_text().split())
    assert set(FILES)|{"full.zip"} <= listed
    info = json.loads((folder/"dose_input.json").read_text())
    assert info["source"]==VERSION and info["card"]==CARD
    assert info["weights"]=={r["name"]:r["sha256"] for r in read(OUT/"grid_scores.csv")}
    for raw,name in names(tag).items():
        data = (folder/raw).read_bytes()
        receipt["outputs"][name] = digest(data)
        path = (FIG if name.endswith(".zip") else OUT)/name
        if path.exists():
            assert path.read_bytes()==data,name
        else:
            path.write_bytes(data)
    if record.exists():
        assert receipt==json.loads(record.read_text())
    else:
        record.write_text(json.dumps(receipt,indent=2)+"\n")


def verify_actions(r,d,proposed):
    actual = [v for v in proposed if int(v["applied"])]
    assert int(r["delegated"])==bool(proposed) and len(actual)==int(r["learned"])
    if not proposed:
        return
    role = r["policy"].split("_43_")[1]
    allowed = {"lower_only":["lower"],"both":["lower","close"],"jaw":["close"],"close":["close"]}
    assert all(v["stage"] in allowed[role] and v["start"]==(
        "lower" if role in ("lower_only","both") else role) for v in proposed)
    assert all(v["decision"]=="clear" for v in actual)
    for stage in allowed[role]:
        segment = [v for v in actual if v["stage"]==stage]
        if not segment:
            continue
        idx = [int(v["frame"]) for v in segment]
        assert idx==list(range(idx[0],idx[0]+len(idx)))
        np.testing.assert_allclose(d["command"][idx,5],[float(v["jaw_cmd"]) for v in segment],
                                   rtol=1e-6,atol=1e-7)
        if role!="jaw":
            # The network emits float32 targets. Dispatch casts the whole vector to float64.
            for i,step in zip(idx,segment):
                assert digest(d["command"][i].astype("<f8").tobytes())==step["target"]
    if int(r["complete"]) and role in ("jaw","both","close"):
        assert sum(v["stage"]=="close" for v in actual)==50


def load(tag):
    receipt = json.loads((OUT/f"grid_{tag}_run.json").read_text())
    assert set(receipt["outputs"])==set(names(tag).values())
    for name,sha in receipt["outputs"].items():
        path = (FIG if name.endswith(".zip") else OUT)/name
        assert digest(path.read_bytes())==sha
    rows = read(OUT/f"grid_{tag}_trials.csv")
    if tag=="dev":
        check_pairs(rows,DEV,methods())
    else:
        frozen = json.loads(FREEZE.read_text())
        assert frozen==screen(read(OUT/"grid_dev_trials.csv"))
        check_pairs(rows,BATCHES[tag],frozen["eligible"])
    prior = set()
    for f in (OUT/"trials.csv",OUT/"matched_new.csv",OUT.parent/"phase09-payload-v1"/"trials.csv",
              OUT.parent/"phase09-sight-v1"/"trials.csv"):
        prior.update(r.get("scene") for r in read(f))
    if tag!="dev":
        prior.update(r["scene"] for r in read(OUT/"grid_dev_trials.csv"))
    assert prior.isdisjoint(r["scene"] for r in rows)
    steps = defaultdict(list)
    for r in read(OUT/f"grid_{tag}_steps.csv"):
        steps[r["track"]].append(r)
    assert steps.keys() <= {r["track"] for r in rows}
    tracks = {}
    with ZipFile(FIG/f"grid_{tag}_replay.zip") as z:
        assert z.testzip() is None and len(z.namelist())==len(rows)
        for r in rows:
            with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as f:
                d = dict(f)
            verify(r,d)
            verify_actions(r,d,steps[r["track"]])
            tracks[key(r)] = dict(**d,meta=r,readings=[])
    for (group,seed,method),d in tracks.items():
        if method.endswith("_jaw"):
            frames = [int(v["frame"]) for v in steps[d["meta"]["track"]] if int(v["applied"])]
            if frames:
                classical = tracks[group,seed,"classical"]
                np.testing.assert_array_equal(d["command"][frames,:5],classical["command"][frames,:5])
    return tracks


if __name__=="__main__":
    for tag in sys.argv[2:]:
        assert tag in ("dev",*BATCHES)
        collect(Path(sys.argv[1]),tag)
        tracks = load(tag)
        print("verified",tag,len(tracks))
        if tag=="dev":
            plan = screen([d["meta"] for d in tracks.values()])
            if FREEZE.exists():
                assert plan==json.loads(FREEZE.read_text())
            FREEZE.write_text(json.dumps(plan,indent=2)+"\n")
            print("eligible",plan["eligible"])
