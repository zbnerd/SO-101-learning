"""Re-audit the sealed 9q-g results. No old scene is used for fitting or selection."""
import csv
import hashlib
import json
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"results/phase09-payload-v1/trials.csv"


def read_audit():
    with SRC.open() as f:
        rows = [r for r in csv.DictReader(f) if 3171000 <= int(r["seed"]) <= 3174029]
    groups = defaultdict(dict)
    for r in rows:
        groups[int(r["seed"])][r["policy"]] = r
    assert len(rows)==840 and len(groups)==120
    assert all(set(g)==set("ABCDEFG") and len({(r["initial"],r["scene"]) for r in g.values()})==1
               for g in groups.values())
    done = {k:sum(int(g[k]["complete"]) for g in groups.values()) for k in "ABCDEFG"}
    failed = {s:g for s,g in groups.items() if not any(int(r["complete"]) for r in g.values())}
    before = [s for s,g in failed.items() if all("DESCEND" not in r["states"].split("|")
                                                for r in g.values())]
    no_track = [s for s,g in failed.items() if all(r["failure"] in ("OBSERVE","SELECT_TARGET")
                                                   for r in g.values())]
    held = [s for s,g in failed.items() if any(int(r["hold"]) for r in g.values())]
    assert set(before).isdisjoint(held) and set(before+held)==set(failed)
    assert set(no_track)<=set(before)
    delegated = [g["G"] for g in groups.values() if g["G"]["lower_state"]]
    assert all(int(r["bilateral"]) and int(r["hold"]) for r in delegated)
    assert (done["A"],done["D"],done["G"],len(failed),len(before),len(held),len(no_track),
            len(delegated)) == (41,40,37,73,54,19,44,59)
    return dict(sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),completed=done,
                oracle_union=len(groups)-len(failed),failed=sorted(failed),early=sorted(before),
                scene_failure=sorted(no_track),held=sorted(held),residual_delegated=len(delegated),
                failures_d=Counter(g["D"]["reason"] for g in failed.values()),
                pairs={s:dict(group=g["A"]["group"],scene=g["A"]["scene"],initial=g["A"]["initial"],
                         passed="".join(k for k in sorted(g) if int(g[k]["complete"]))) for s,g in groups.items()})


if __name__=="__main__":
    audit = read_audit()
    Path(__file__).with_name("phase10_regression.json").write_text(json.dumps(audit,indent=2)+"\n")
