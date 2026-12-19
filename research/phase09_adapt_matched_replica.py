"""5-demo independent retraining protocol frozen before observing any v3 Test results."""
from phase09_adapt_matched_gate import DEVELOPMENT, NEW, RISK, PAIR

METHODS = ("replica_full_5","replica_mix_5")


def screen(rows):
    required = {(m,s) for m in METHODS for s in DEVELOPMENT}
    if {(r["policy"],int(r["seed"])) for r in rows}!=required or len(rows)!=len(required):
        raise ValueError("missing or duplicate development result")
    for seed in DEVELOPMENT:
        cases = [r for r in rows if int(r["seed"])==seed]
        if any(len({r.get(k) for r in cases})!=1 for k in PAIR):
            raise ValueError("unmatched handoff")
    results = {}
    for key in METHODS:
        current = [r for r in rows if r["policy"]==key]
        success = sum(int(r["complete"]) for r in current)
        risks = sum(any(int(r[k] or 0) for k in RISK) for r in current)
        results[key] = dict(complete=success,risk=risks,accepted=bool(success and risks==0))
    return dict(dev=DEVELOPMENT,test=NEW,horizon_s=30,results=results,
                eligible=[k for k,r in results.items() if r["accepted"]],
                scratch_5="ineligible_0_of_6_v1")
