"""10i–l retrospective audit only. No training or policy imports."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/"results/phase09-adapt-v1"
OUT = ROOT/"results/phase10-hybrid-v1"
FIG = ROOT/"figures/phase10/hybrid"
STAGES = ("OBSERVE","SELECT_TARGET","PLAN_APPROACH","APPROACH","REOBSERVE","DESCEND",
          "GRASP","VERIFY_GRASP","LIFT","PLAN_TRANSPORT","VERIFY_FREE_SPACE","PLACE",
          "RELEASE","RETRACT","VERIFY_PLACEMENT","RETURN_HOME")
REASONS = {
    "object": "target_scene target_not_observed target_no_consensus target_unconfirmed view_shape",
    "destination": "bin_uncertain", "occlusion_risk": "blind_zone blind_sweep bin_occluded",
    "approach": "approach_initial_interference approach_rate view_obstacle",
    "limits": "lower_range lower_rate", "motion_check": "lower_proxy residual close_table_or_self",
    "grasp": "no_contact unilateral unstable", "lift_ik": "lift_ik", "transport_search": "plan_budget",
    "envelope": "plan_envelope", "placement": "no_free_patch lower_link"}
LABEL = {reason:k for k,s in REASONS.items() for reason in s.split()}


def csv_rows(f):
    with f.open() as stream:
        return list(csv.DictReader(stream))


def write(f,rows):
    with f.open("w") as stream:
        w = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def paired(rows, size, count):
    cases = defaultdict(dict)
    for r in rows:
        key = int(r["seed"])
        assert r["policy"] not in cases[key]
        cases[key][r["policy"]] = r
    assert len(cases)==size and len({tuple(sorted(v)) for v in cases.values()})==1
    for group in cases.values():
        assert len(group)==count
        for key in ("scene","initial","group"):
            values = {r[key] for r in group.values()}
            assert len(values)==1 and all(values),key
    assert len({r["scene"] for r in rows})==size
    return cases


def interval(y,n):
    z = 1.95996398454
    if n==0:
        return (None,None)
    p = y/n
    d = z*math.sqrt(y*(1-p)+z*z/4)
    return max(0,(y+z*z/2-d)/(n+z*z)),min(1,(y+z*z/2+d)/(n+z*z))


def transition(a,b):
    gain,loss = sorted(b-a), sorted(a-b)
    n = len(gain)+len(loss)
    p = min(1.,2*sum(math.comb(n,i) for i in range(min(len(gain),len(loss))+1))/2**n)
    return dict(gain=len(gain),loss=len(loss),net=len(b)-len(a),exact_p=p,
                gained=','.join(map(str,gain)),lost=','.join(map(str,loss)))


def winners(cases):
    return {k:{s for s,v in cases.items() if int(v[k]["complete"])} for k in next(iter(cases.values()))}


def audit():
    OUT.mkdir(exist_ok=True)
    small = [r for p in 'abc' for r in csv_rows(OLD/f"grid_{p}_trials.csv")]
    a = paired(small,30,8)
    wins = winners(a)
    names = ("diffusion_scratch_17_43","diffusion_full_17_43")
    valid = {r["name"]:r for r in csv_rows(OLD/"grid_scores.csv")}
    assert valid[names[0]]["split"]==valid[names[1]]["split"]
    scratch,full = (n+"_jaw" for n in names)
    delta = transition(wins[scratch],wins[full])
    assert delta["gain"]==6 and not delta["loss"]
    assert {s for s,v in a.items() if v[full]["reason"]=="unilateral"}=={3304000,3304008,3304017,3304015}
    assert a[3304011][full]["reason"]=="target_unconfirmed" and 3304004 in wins[full]-wins[scratch]
    assert [k for k,v in wins.items() if 3304003 in v]==["bc_vision_30_43_jaw"]
    for v in a.values():
        for key in ("close_prefix","close_state"):
            assert len({r[key] for r in v.values()})==1
    held = [sum(int(v[k]["hold"]) for v in a.values()) for k in (scratch,full)]
    assert held==[17,25]
    grid = {k:len(v) for k,v in wins.items()}
    assert [grid[k] for k in ("classical",full,scratch,"act_full_17_43_jaw")]==[23,20,14,12]
    assert max(y for k,y in grid.items() if k.startswith("bc"))==10
    check = ("seed","policy","close_state","learned","bilateral","hold","push_mm","peak_pad_n",
             "grip_drift_mm","min_mm","primary","forecast","reason","complete","strict_complete")
    write(OUT/"recheck_9r.csv",[{k:r[k] for k in check} for r in small])
    large = [r for p in ("reference","imitation","hybrid","decisions")
             for r in csv_rows(ROOT/f"results/phase10-control-v1/{p}_trials.csv")
             if int(r["seed"]) in {3410000+1000*j+s for j in range(1,5) for s in range(30)}]
    b = paired(large,120,15)
    win10 = winners(b)
    failed = sorted(set(b)-set.union(*win10.values()))
    assert len(failed)==75
    errors = []
    for s in failed:
        vs = list(b[s].values())
        stage = max((r["failure"] for r in vs),key=STAGES.index)
        last = [r for r in vs if r["failure"]==stage]
        errors.append(dict(seed=s,group=vs[0]["group"],furthest_failure=stage,
                           last_reasons="|".join(sorted({r["reason"] for r in last})),
                           families="|".join(sorted({LABEL[r["reason"]] for r in last})),
                           reasons=json.dumps(Counter(r["reason"] for r in vs),sort_keys=True),
                           collision=sum(int(r["collision"] or 0) for r in vs),
                           drop=sum(int(r["drop"] or 0) for r in vs)))
    write(OUT/"unresolved75.csv",errors)
    report = dict(grid=grid,transition=delta,hold=held,reason=Counter(
        v[full]["reason"] for v in a.values() if v[full]["reason"]),
        validation={n:{k:float(valid[n][k]) for k in ("rmse_deg","false_close","jaw_deg")} for n in names},
        union_10h=len(b)-len(failed),control_10h={k:len(v) for k,v in win10.items()},
        furthest=Counter(r["furthest_failure"] for r in errors),
        incidents={k:sum(r[k] for r in errors) for k in ("collision","drop")})
    (OUT/"baseline.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
