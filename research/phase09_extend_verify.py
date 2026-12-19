"""Read-only verification shared by the notebook receipt, development and 10l."""
from hashlib import sha256
import json
import math
from pathlib import Path

DEV = tuple(range(3601000,3601006))
CANDIDATES = tuple(f"diffusion_{m}_{n}_43" for n in (17,50,100) for m in ("scratch","full"))


def verify_gpu(doc, plan):
    """Validate split digests, paired schedules, rank coverage and checkpoint lineage."""
    assert doc["plan"] == plan and doc["updates"] == 800 and doc["batch"] == 128
    assert doc["source"]["sha256"] == plan["source"]
    assert set(doc["splits"]) == set(plan["splits"]) == {"17","50","100"}
    train, val = [], None
    for n in ("17","50","100"):
        s = doc["splits"][n]
        state = {key:s[key] for key in ("source","train","validation")}
        digest = sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()
        assert digest == s["split_sha256"] == plan["splits"][n]
        assert len(set(s["train"])) == len(s["train"]) == int(n)
        assert len(set(s["validation"])) == len(s["validation"]) == 13
        assert s["train"][:len(train)] == train and (not val or s["validation"] == val)
        train,val = s["train"],s["validation"]
        assert set(train).isdisjoint(val) and set(DEV).isdisjoint(train+val)
    rows = doc["runs"]
    lookup = {r["name"]:r for r in rows}
    reuse = {key:(filename,h) for filename,files in plan["reuse"].items() for key,h in files.items()}
    fresh = {job["name"]:job for job in plan["new"]}
    assert len(rows) == len(lookup) == len({r["sha256"] for r in rows}) == 18
    assert set(lookup) == set(reuse) | set(fresh)
    for name,r in lookup.items():
        n, m, seed = r["size"],r["mode"],r["seed"]
        assert name == f"diffusion_{m}_{n}_{seed}" and r["kind"] == "diffusion"
        assert r["order_seed"] == seed and r["origin"] == (reuse[name][0] if name in reuse else "extend")
        if name in reuse:
            assert r["sha256"] == reuse[name][1]
        else:
            assert all(r[k] == v for k,v in fresh[name].items())
        assert len(r["sha256"]) == 64 and r["split"] == plan["splits"][str(n)]
        assert r["copied"] == (0 if m == "scratch" else 73) and r["tensors"] == 73
        assert r["seen"] == doc["splits"][str(n)]["train_frames"] and r["points"] == 11053
        assert r["tp"]+r["fn"] == 572 and r["fp"]+r["tn"] == 10468
        assert math.isclose(r["false_close"],r["fp"]/10468)
        assert math.isclose(r["close_f1"],2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]))
        assert all(math.isfinite(r[k]) and r[k]>=0 for k in ("rmse_deg","jaw_deg","mae_deg","ms"))
        assert len(r["workers"]) == 2 and {w["rank"] for w in r["workers"]} == {0,1}
        assert all(w["same"] and w["rows"]==51200 and w["peak_mib"]>0 and "T4" in w["device"]
                   for w in r["workers"])
        assert [c["step"] for c in r["curve"]] == list(range(100,801,100))
        keys = ["loss","train_deg","val_deg"] + (["validation_loss"] if name in fresh else [])
        assert all(math.isfinite(c[k]) and c[k]>=0 for c in r["curve"] for k in keys)
    return lookup


def load_gpu(names, manifest_sha, plan=None):
    """The enclosing job pins the user-saved GPU manifest SHA before evaluation."""
    import phase09_adapt_roll as roll
    card, = roll.policy.INPUT.rglob("extend_gpu.json")
    assert roll.policy.digest(card) == manifest_sha
    if plan is None:
        plan = json.loads(Path(__file__).with_name("extend_plan.json").read_text())
    lookup = verify_gpu(json.loads(card.read_text()),plan)
    models = {}
    for key in names:
        row = lookup[key]
        if row["origin"] == "extend":
            path = card.with_name(key+".pt")
        else:
            source, = roll.policy.INPUT.rglob(row["origin"])
            path = source.with_name(key+".pt")
        weights = roll.restore("diffusion",path,row["sha256"],row["split"])
        _,_,trained = weights["diffusion"]
        assert trained["name"] == key and trained["mode"] == row["mode"]
        models[key] = weights
    return models


def screen(rows):
    methods = [name+"_jaw" for name in CANDIDATES]
    expected = {(seed,method) for seed in DEV for method in ["classical",*methods]}
    assert len(rows) == len(expected) and {(int(r["seed"]),r["policy"]) for r in rows} == expected
    assert len({r["scene"] for r in rows}) == len(DEV)
    for seed in DEV:
        batch = [r for r in rows if int(r["seed"])==seed]
        for key in ("scene","initial","lower_state","lower_prefix","close_state","close_prefix"):
            assert len({r.get(key) for r in batch}) == 1, (seed,key)
        assert batch[0]["initial"] and batch[0]["scene"]
        assert all(r["group"]=="narrow" and r["shape"]==("round_bin","square_bin")[seed%2] for r in batch)
    results = {}
    for method in methods:
        group = [r for r in rows if r["policy"]==method]
        assert all(not int(r["complete"]) or (int(r["learned"])==50 and int(r["gate"]) and
                                              int(r["hold"]) and int(r["verified"])) for r in group)
        n = sum(int(r["complete"]) for r in group)
        risk = sum(any(int(r[k] or 0) for k in ("collision","unexpected","wrong","drop","recontact",
                   "recontacts")) or ("APPROACH" in r["states"].split("|") and not int(r["selected"]))
                   for r in group)
        results[method] = dict(success=n,risk=risk,accepted=n>=1 and risk==0)
    return dict(dev=DEV,results=results,eligible=[k for k,v in results.items() if v["accepted"]],
                authority="jaw", horizon_s=30)
