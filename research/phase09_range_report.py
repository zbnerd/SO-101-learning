"""Analysis only. Rebuild tables and figures from the saved Kaggle audit, never a rollout."""
from collections import Counter, defaultdict
import json
import math

import numpy as np

from phase09_range_archive import OUT, FIG, ROOT, read, write
from phase09_range_layout import POLICIES, HISTORICAL

# Each conditional denominator is an observed entry, not the previous truth label.
CHECKS = dict(detected=None,selected="detected",ik="PLAN_APPROACH",plan="PLAN_APPROACH",
              down="DESCEND",descended="DESCEND",bilateral="GRASP",hit="GRASP",
              gate="GRASP",qualified="GRASP",lift="LIFT",hold="LIFT",lift9j="LIFT",hold9j="LIFT",
              plan_planned="PLAN_TRANSPORT",transfer="TRANSPORT",lower="PLACE",
              opened="RELEASE",withdraw="RETRACT",verified="VERIFY_PLACEMENT",
              physical="RELEASE",placed="RELEASE",home_pose="RETURN_HOME",home="RETURN_HOME",first=None,complete=None,
              strict_complete=None,safe_stop=None,collision=None,unexpected=None,
              drop=None,recontact="RETRACT",wrong=None)
GAUGES = ("xy_mm","xyz_mm","closest_mm","peak_pad_n","prelift_push_mm","push_mm","slip_max",
          "slip_mm","grip_drift_mm","duration","elapsed","monitor_s","guard_ms","placement_mm")


def wilson(k,n):
    if not 0<=k<=n:
        raise ValueError((k,n))
    if not n:
        return None,None
    z = 1.959963984540054
    p = k/n
    centre = (k+z*z/2)/(n+z*z)
    half = z*math.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
    return max(0.,centre-half),min(1.,centre+half)


def rate(k,n):
    lo,hi = wilson(k,n)
    return dict(k=k,n=n,rate=k/n if n else None,lo95=lo,hi95=hi)


def flag(row,k):
    return int(row.get(k) or 0)


def failure(r):
    reason,s = r["reason"],r["failure"]
    if r["group"]=="3b":
        return "preview"
    if flag(r,"complete"):
        return "complete"
    if s in ("OBSERVE","SELECT_TARGET"):
        return "initial_scene"
    if reason in ("lower_link","lower_wall","lower_floor"):
        return "collision_check"
    if s in ("ESTIMATE_POSE","REOBSERVE","VERIFY_DESTINATION","VERIFY_FREE_SPACE") or reason=="width":
        return "reobserve"
    if reason.endswith("_ik"):
        return "ik"
    if flag(r,"collision") or flag(r,"recontact") or reason in (
            "approach_path","approach_initial_interference","plan_self_table","plan_envelope",
            "blocked_exit","lower_collision","close_collision"):
        return "collision_check"
    if reason in ("horizon","motion_limit","joint_limit","state_timeout","stale","command_range"):
        return "safety_budget"
    if s in ("PLAN_APPROACH","PLAN_GRASP","PLAN_TRANSPORT"):
        return "path"
    if s in ("APPROACH","DESCEND"):
        return "approach"
    if s=="GRASP":
        return "close"
    if s=="VERIFY_GRASP":
        return "grip"
    if s in ("LIFT","VERIFY_HOLD","TRANSPORT"):
        return "lift_transfer"
    if s in ("RETRACT","RETURN_HOME") or reason.startswith(("withdraw_","exit_")):
        return "retreat_home"
    if s in ("PLACE","VERIFY_SUPPORT","RELEASE","VERIFY_PLACEMENT"):
        return "support_place"
    return "other"


def split(rows,fields):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in fields)].append(r)
    return sorted(result.items())


def measurements(xs):
    a = np.asarray(xs,dtype=float)
    if not a.size:
        return dict(n=0)
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std()),median=float(np.median(a)),
                p95=float(np.percentile(a,95)),maximum=float(a.max()))


def seen(r,condition):
    if condition is None:
        return True
    if condition.isupper():
        return condition in r["states"].split("|")
    return bool(flag(r,condition))


def aggregate(rows):
    rates,gauges,failures,by_shape = [],[],[],[]
    for (group,policy),cell in split(rows,("group","policy")):
        common = dict(group=group,policy=policy)
        if group=="3b":
            continue
        for k,cond in CHECKS.items():
            den = [r for r in cell if seen(r,cond)]
            n = sum(flag(r,k) for r in den)
            rates.append(dict(**common,metric=k,scope="all",**rate(sum(flag(r,k) for r in cell),len(cell))))
            if cond:
                rates.append(dict(**common,metric=k,scope=cond,**rate(n,len(den))))
        for name in GAUGES:
            xs = [r[name] for r in cell if r.get(name) and
                  (name!="peak_pad_n" or flag(r,"steps"))]
            gauges.append(dict(**common,metric=name,**measurements(xs)))
        for (shape,),v in split(cell,("shape",)):
            by_shape.append(dict(**common,shape=shape,**rate(sum(flag(r,"complete") for r in v),len(v)),
                                 strict=sum(flag(r,"strict_complete") for r in v)))
        for (kind,state,reason),v in split(cell,("category","failure","reason")):
            if kind!="complete":
                failures.append(dict(**common,category=kind,state=state,reason=reason,n=len(v),
                                     seeds=" ".join(r["seed"] for r in v)))
    write("rates.csv",rates)
    write("gauges.csv",gauges)
    write("failures.csv",failures)
    write("shapes.csv",by_shape)


def paired(rows):
    out = []
    for (group,),v in split(rows,("group",)):
        for a,b in (("fsm","act"),("fsm","goal"),("fsm","goal_history"),("goal","goal_history")):
            for metric in ("","_strict"):
                wins = [r["seed"] for r in v if flag(r,b+metric)>flag(r,a+metric)]
                losses = [r["seed"] for r in v if flag(r,b+metric)<flag(r,a+metric)]
                n = len(v)
                both = sum(flag(r,a+metric)*flag(r,b+metric) for r in v)
                m = len(wins)+len(losses)
                p = min(1.,2*sum(math.comb(m,j) for j in range(min(len(wins),len(losses))+1))/2**m)
                out.append(dict(group=group,reference=a,candidate=b,
                                score=metric.lstrip("_") or "complete",n=n,both=both,
                                better=len(wins),worse=len(losses),neither=n-m-both,
                                delta_pp=100*(len(wins)-len(losses))/n,exact_p=p,
                                wins=" ".join(wins),losses=" ".join(losses)))
    write("discordance.csv",out)


def closure_effect(rows):
    """Keep early exits in the paired denominator, even without support measurements."""
    table = []
    for (group,seed),cell in split([r for r in rows if r["policy"].startswith("goal")],
                                   ("group","seed")):
        a,b = sorted(cell,key=lambda r:r["policy"])
        row = dict(group=group,seed=seed,entered=int(bool(a["preclose"])),
                   gain=flag(b,"complete")-flag(a,"complete"))
        for r in (a,b):
            for name in ("stop","reason","issued","push_mm","grip_drift_mm","initial_load",
                         "load","lower","opened","withdraw","physical","complete"):
                row[r["policy"]+"_"+name] = r[name]
        table.append(row)
    write("closure_effect.csv",table)


def old_cases(rows):
    out = []
    for p in sorted((ROOT/"results").glob("phase09-roll-*-v1/*.json")):
        d = json.loads(p.read_text())
        i = d["items"].index("block")
        for ep in d["episodes"]:
            pos = ep["scene"]
            seed = pos["seed"]
            old = ep["scores"]
            assert seed in HISTORICAL
            a,b = sorted([r for r in rows if int(r["seed"])==seed],key=lambda r:r["group"])
            for r in (a,b):
                np.testing.assert_allclose([float(r[k]) for k in ("cube_x","cube_y","dest_x","dest_y","dest_yaw")],
                                           [*pos["objects_xy"][i],*pos["bin_xy"],pos["bin_yaw"]],atol=1e-9)
            out.append(dict(seed=seed,old=d["kind"],old_grasp=int(old["grasp"][i]),
                            old_place=int(old["placed"][i]),old_mm=old["min_mm"][i],
                            new3a_mm=a["closest_mm"],new3a_grip=flag(a,"hit"),new3a_home=a["complete"],
                            new3a_reason=a["reason"],preview3b=b["reason"],detections=b["objects"]))
    assert len(out)==20
    write("legacy.csv",out)


def timing():
    records = read(OUT/"events.csv")
    # The FSM records the wall time spent in the PREVIOUS state upon transition.
    timing = Counter()
    for r in records:
        if r["previous"]:
            timing[r["track"],r["previous"]] += float(r["wall_s"])
    grouped = defaultdict(list)
    for (track,state),sec in timing.items():
        group,_,policy = track.split("_",2)
        grouped[group,policy,state].append(sec)
    write("timing.csv",[dict(group=g,policy=k,stage=s,**measurements(xs))
                        for (g,k,s),xs in sorted(grouped.items())])


def spatial(rows):
    out = []
    for item,groups in (("cube",("oB","oD")),("dest",("oC","oD"))):
        for group in (*groups,"+".join(groups)):
            cell = [r for r in rows if r["group"] in (groups if "+" in group else (group,))]
            xy = np.array([[float(r[item+"_x"]),float(r[item+"_y"])] for r in cell])*1000
            ok = np.array([flag(r,"complete") for r in cell])
            for facet,values,edges in (
                    ("r_mm",np.linalg.norm(xy,axis=1),np.linspace(*((172,276) if item=="cube" else (177,248)),5)),
                    ("theta_rad",np.arctan2(xy[:,1],xy[:,0]),np.linspace(-1.28,1.28,5))):
                for a,b in zip(edges[:-1],edges[1:]):
                    mask = (values>=a)&(values<b)
                    out.append(dict(item=item,group=group,facet=facet,low=a,high=b,
                                    **rate(int(ok[mask].sum()),int(mask.sum()))))
    write("spatial.csv",out)


def report():
    rows = read(OUT/"trials.csv")
    for r in rows:
        r["category"] = failure(r)
        r["safe_stop"] = int(r["stop"]=="SAFE_STOP")
    aggregate(rows)
    timing()
    paired(read(OUT/"pairs.csv"))
    closure_effect(rows)
    old_cases(rows)
    spatial(rows)
    data = []
    for (group,policy),cell in split(rows,("group","policy")):
        if group=="3b":
            continue
        data.append(dict(group=group,policy=policy,n=len(cell),
                    **{k:sum(flag(r,k) for r in cell) for k in CHECKS},
                    categories=dict(Counter(r["category"] for r in cell))))
    (OUT/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    return rows


if __name__=="__main__":
    report()
