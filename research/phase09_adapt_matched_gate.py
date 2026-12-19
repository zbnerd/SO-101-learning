"""Frozen groups and safety eligibility for a distinct 9r test, before rollout."""
DEVELOPMENT = tuple(range(3301000,3301006))
NEW = tuple(range(3303000,3303024))
RISK = ("collision","unexpected","wrong","drop","recontact")
PAIR = ("scene","initial","lower_state","lower_prefix","close_state","close_prefix")


def freeze(rows,scores,hashes):
    methods = ("full_5","mix_5","scratch_17","full_17")
    if len(rows)!=len(DEVELOPMENT)*len(methods) or {
        (r["policy"],int(r["seed"])) for r in rows
    }!={(k,s) for k in methods for s in DEVELOPMENT}:
        raise ValueError("missing or repeated development record")
    for seed in DEVELOPMENT:
        cases = [r for r in rows if int(r["seed"])==seed]
        for f in PAIR:
            if len({r.get(f) for r in cases})!=1:
                raise ValueError(("unmatched handoff",seed,f))
    report = {}
    for key in methods:
        sample = [r for r in rows if r["policy"]==key]
        complete = sum(int(r["complete"]) for r in sample)
        risky = sum(any(int(r[k] or 0) for k in RISK) for r in sample)
        match = None
        if key.endswith("_5"):
            score, = (r for r in scores if r["label"]==key)
            # Different container bytes alone do not invalidate matching metrics and 6/6 full traces.
            match = bool(score["same_metrics"] and all(
                r["sha256"]==hashes[key][str(r["seed"])] for r in sample))
        report[key] = dict(complete=complete,risk=risky,prior_traces=match,
                           accepted=bool(complete and risky==0 and match is not False))
    return dict(eligible=[k for k in methods if report[k]["accepted"]],results=report,
                test=NEW,dev=DEVELOPMENT,horizon_s=30,scratch_5="ineligible_0_of_6_v1")
