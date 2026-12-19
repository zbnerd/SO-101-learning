"""Match v3 model receipts, trajectory hashes and every executed jaw command."""
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from phase09_adapt_archive import FIG,OUT,digest,key,notebook,read,verify
from phase09_adapt_matched_gate import DEVELOPMENT, NEW, PAIR, freeze
from phase09_adapt_matched_notebook import reference
from phase09_adapt_matched_replica import screen


FILES = ("scores.csv","curves.csv","training.json","dev.csv","dev_steps.csv","dev_events.csv",
         "freeze.json","new.csv","new_steps.csv","new_events.csv","runtime.json","replay.zip")


V4 = "5a500d083a791284afd73a8ca9a30790ebb4cb49901be61f28982e141b3e4225"


def collect(base,repeat=False):
    job,version = ("matched_seeds",5) if repeat=="seeds" else (
        ("matched_repeat",4) if repeat else ("matched",3))
    folder = base/(job+"out")
    extras = ("new.csv","new_steps.csv","new_events.csv")
    files = [f for f in FILES if f!="freeze.json" or version!=5]
    names = [job+"_"+name for name in files if name not in extras or (folder/(job+"_"+name)).exists()]
    receipt = notebook(base/job,version,names)
    assert receipt["private"] and not receipt["gpu"]
    if version==4:
        assert receipt["source"]==V4
    entries = (folder/"files.txt").read_text().split()
    assert job+"_full.zip" in entries
    for r in read(OUT/(job+"_scores.csv")):
        assert r["label"]+".pt" in entries
    (OUT/(job+"_run.json")).write_text(json.dumps(receipt,indent=2)+"\n")


def check_data():
    train = json.loads((OUT/"matched_training.json").read_text())
    gate = json.loads((OUT/"matched_freeze.json").read_text())
    runtime = json.loads((OUT/"matched_runtime.json").read_text())
    prev = reference()
    for r in train["models"]:
        if r["size"]==5:
            assert prev["pilot"][r["mode"]]["sha256"]==r["v1_sha256"]
            assert r["same_normalized"]==(r["timing_normalized_sha256"]==r["v1_sha256"])
    splits = train["sim"]
    assert splits["5"]["train"]==splits["17"]["train"][:5]
    assert splits["5"]["validation"]==splits["17"]["validation"]
    old = json.loads((OUT/"prefix.json").read_text())["split"]
    for n in ("5","17"):
        for name in ("train","validation","train_frames"):
            assert splits[n][name]==old[n][name]
        assert len(splits[n]["sampled"])==int(n) and min(splits[n]["sampled"])>0
        assert sum(splits[n]["sampled"])==train["batch"]*train["updates"]==768
    earlier = {r["scene"] for r in read(OUT.parent/"phase09-payload-v1"/"trials.csv")}
    earlier.update(r["scene"] for r in read(OUT/"trials.csv"))
    dev,test = [read(OUT/("matched_"+p+".csv")) for p in ("dev","new")]
    assert gate==json.loads(json.dumps(freeze(dev,train["models"],prev["hashes"])))
    assert runtime["dev"]==len(dev) and runtime["new"]==len(test)
    expected = {(k,s) for k in ["classical",*gate["eligible"]] for s in NEW}
    assert len(test)==len(expected) and {(r["policy"],int(r["seed"])) for r in test}==expected
    scenes = {r["scene"] for r in test}
    assert len(scenes)==24 and scenes.isdisjoint(earlier)
    for s in NEW:
        rows = [r for r in test if int(r["seed"])==s]
        assert all(r["shape"]==("round_bin","square_bin")[s%2] for r in rows)
        for f in PAIR:
            assert len({r.get(f) for r in rows})==1, (s,f)
    return dev+test


def replica():
    train = json.loads((OUT/"matched_repeat_training.json").read_text())
    gate = json.loads((OUT/"matched_repeat_freeze.json").read_text())
    runtime = json.loads((OUT/"matched_repeat_runtime.json").read_text())
    prev = reference()
    assert train["old_split"]==prev["old_split"]
    for r in train["models"]:
        assert r["size"]==5 and prev["pilot"][r["mode"]]["sha256"]==r["v1_sha256"]
        assert r["same_normalized"]==(r["timing_normalized_sha256"]==r["v1_sha256"])
        assert r["same_payload_bytes"]==(r["all_metadata_normalized_sha256"]==r["v1_sha256"])
    dev = read(OUT/"matched_repeat_dev.csv")
    assert gate==json.loads(json.dumps(screen(dev)))
    test = read(OUT/"matched_repeat_new.csv") if gate["eligible"] else []
    expected = {(k,s) for k in gate["eligible"] for s in NEW}
    assert runtime["dev"]==len(dev) and runtime["new"]==len(test)==len(expected)
    assert {(r["policy"],int(r["seed"])) for r in test}==expected
    old = check_data()
    for r in dev+test:
        baseline = next(x for x in old if x["seed"]==r["seed"])
        for field in PAIR:
            assert (baseline.get(field) or "")==(r.get(field) or ""),(field,r["track"])
    return dev+test


def repetitions():
    train = json.loads((OUT/"matched_seeds_training.json").read_text())
    dev = read(OUT/"matched_seeds_dev.csv")
    old = {int(r["seed"]):r for r in read(OUT/"matched_dev.csv")}
    scores = {r["label"]:r for r in read(OUT/"matched_scores.csv")}
    assert len(train)==10 and len(dev)==60
    required = {f"{label}_{seed}" for label in scores for seed in (47,53)}
    assert {r["label"] for r in train}==required
    assert {(r["policy"],int(r["seed"])) for r in dev}=={
        (name,seed) for name in required for seed in DEVELOPMENT}
    for r in train:
        assert r["split"]==scores[r["label"].rsplit("_",1)[0]]["split"]
        assert r["synthetic_rows"]==768 and r["extra_real_rows"]==384*(r["mode"]=="mix")
        assert len({x["stream"] for x in train if (x["size"],x["seed"])==(r["size"],r["seed"])})==1
    for r in dev:
        ref = old[int(r["seed"])]
        for field in PAIR:
            assert r[field]==ref[field],(field,r["track"])
    return dev


def load(repeat=False):
    if repeat=="seeds":
        records,prefix = repetitions(),"matched_seeds_"
    else:
        records = replica() if repeat else check_data()
        prefix = "matched_repeat_" if repeat else "matched_"
    receipt = json.loads((OUT/(prefix+"run.json")).read_text())
    for name,sha in receipt["outputs"].items():
        path = (FIG if name.endswith(".zip") else OUT)/name
        assert digest(path.read_bytes())==sha
    steps = {}
    for group in ("dev","new"):
        path = OUT/(prefix+group+"_steps.csv")
        if path.name not in receipt["outputs"]:
            continue
        for item in read(path):
            steps.setdefault(item["track"],[]).append(item)
    tracks = {}
    with ZipFile(FIG/(prefix+"replay.zip")) as z:
        assert z.testzip() is None and len(z.namelist())==len(records)
        for r in records:
            with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as f:
                d = dict(f)
            verify(r,d)
            proposed = steps.get(r["track"],[])
            actual = [a for a in proposed if int(a["applied"])]
            assert int(r["delegated"])==bool(proposed)
            assert len(actual)==int(r["learned"])
            assert all(v["stage"]=="close" and v["start"]=="jaw" and
                       v["decision"]=="clear" for v in actual)
            if actual:
                idx = [int(v["frame"]) for v in actual]
                assert idx==list(range(idx[0],idx[0]+len(idx)))
                np.testing.assert_allclose(d["command"][idx,5],[float(v["jaw_cmd"]) for v in actual],
                                           rtol=1e-6)
            tracks[key(r)] = dict(**d,meta=r,readings=[])
    assert len(tracks)==len(records)
    return tracks


if __name__=="__main__":
    repeat = "seeds" if "--seeds" in sys.argv else "--repeat" in sys.argv
    collect(Path(sys.argv[1]),repeat)
    print("verified",len(load(repeat)))
