"""Freeze sensor-only selectors after development. Refuse overwrite and reserve test blocks."""
import json
import sys

from phase10_hybrid_baseline import OUT,csv_rows
from phase10_hybrid_protocol import OLD, RESIDUAL, ADDITIONAL, frozen_gates, digest, manifest
from phase10_hybrid_gate import promotion


def gates():
    choice = OLD/"phase10-choice-v1"
    jaw = OLD/"phase10-jaw-v1"
    selected = json.loads((choice/"eligibility.json").read_text())
    assert selected["eligible"] and len(selected["scenes"])==24
    assert not any(int(r["incident"]) for r in csv_rows(choice/"trials.csv"))
    policy = json.loads((choice/"run.json").read_text())["checkpoint"]
    bundle = jaw/"jaw_gate.json"
    verified = json.loads(bundle.read_text())
    assert all(p in verified["eligible"] for p in RESIDUAL)
    return policy,digest(bundle)


def freeze(stage):
    c,j = gates()
    # D4 alternatives failed to recover either development stop. Keep the original E.
    if stage=="pilot":
        jobs = [manifest("pilot",["E","select","hybrid"],"dev",choice=c,jaw=j,correction="jaw_ppo")]
    elif stage=="residual":
        jobs = [manifest("residual",list(RESIDUAL),"test",jaw=j)]
    elif stage=="selector":
        rows = csv_rows(OUT/"pilot_trials.csv")
        eligible = promotion(freeze("pilot")["jobs"][0],rows)
        jobs = [eligible] if eligible else []
    elif stage=="scale":
        from phase09_extend_verify import screen
        source = OLD/"phase09-extend-v1"
        gpu = json.loads((source/"gpu_run.json").read_text())
        hold = json.loads((source/"extend_freeze.json").read_text())
        csv = source/"extend_trials.csv"
        assert gpu["verified"]==18 and hold["card"]==gpu["card"]
        assert digest(csv)==hold["trials"]
        check = screen(csv_rows(csv))
        assert check["results"]==hold["results"] and check["eligible"]==hold["eligible"]
        arms = [k for k in ADDITIONAL if f"diffusion_full_{k[2:]}_43_jaw" in check["eligible"]]
        jobs = [manifest("scale",arms,"test",gpu=hold["card"])] if arms else []
    else:
        raise ValueError(stage)
    return dict(prior=frozen_gates(),jobs=jobs)


if __name__=="__main__":
    tag = sys.argv[1]
    doc = freeze(tag)
    path = OUT/(tag+"_freeze.json")
    if path.exists():
        assert json.loads(path.read_text())==json.loads(json.dumps(doc))
    else:
        path.write_text(json.dumps(doc,indent=2)+"\n")
    print([job["arms"] for job in doc["jobs"]])
