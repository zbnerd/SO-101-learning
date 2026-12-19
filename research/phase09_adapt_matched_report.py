"""Paired held-out 9r comparison. All inputs are immutable Kaggle measurements."""
import itertools
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from phase09_adapt_archive import FIG, OUT, read
from phase09_adapt_matched_archive import load
from phase09_adapt_matched_gate import NEW, RISK
from phase09_adapt_report import changes, rates, write, wilson


def stage_flags(r):
    sent = bool(int(r["learned"]))
    return dict(delegated=bool(int(r["delegated"])),sent=sent,
        verified_grasp=bool(int(r["gate"])),hold=bool(int(r["hold"])),
        complete=bool(int(r["complete"])),strict=bool(int(r["strict_complete"])))


def handoff_drift(tracks):
    refs = read(OUT/"trials.csv")+read(OUT/"factor_trials.csv")
    reference_steps = read(OUT/"steps.csv")+read(OUT/"factor_steps.csv")
    observed = read(OUT/"matched_dev_steps.csv")
    if (OUT/"matched_repeat_dev_steps.csv").exists():
        observed.extend(read(OUT/"matched_repeat_dev_steps.csv"))
    starts = {r["track"]:r for r in observed if r["step"]=="0"}
    old = {r["track"] for r in refs if r["policy"] in ("diffusion_full","diffusion_mix")}
    targets = []
    for (_,seed,name),d in tracks.items():
        row = d["meta"]
        if row["partition"]!="dev" or not name.endswith("_5"):
            continue
        mode = name.split("_")[-2]
        ref, = [r for r in refs if r["track"] in old and int(r["seed"])==seed
                        and r["policy"]=="diffusion_"+mode]
        cmds = [r for r in reference_steps if r["track"]==ref["track"] and int(r["applied"])]
        at = np.asarray([int(x["frame"]) for x in cmds])
        assert all(ref[f]==row[f] for f in ("initial","scene","close_prefix","close_state"))
        assert len(cmds)==int(row["learned"])==50 and (d["state"][at]=="GRASP").all()
        delta = d["command"][at,5]-np.array([float(x["jaw_cmd"]) for x in cmds])
        targets.append(dict(seed=seed,model=name,original=ref["policy"],
            first_rgb_equal=int(cmds[0]["rgb"]==starts[row["track"]]["rgb"]),
            first_prediction_equal=int(cmds[0]["prediction"]==starts[row["track"]]["prediction"]),
            first_jaw_delta_rad=delta[0],equal_trace=int(
            ref["sha256"]==row["sha256"]),equal_completion=int(ref["complete"]==row["complete"]),
            equal_strict=int(ref["strict_complete"]==row["strict_complete"]),
            equal_stop=int(ref["stop"]==row["stop"]),max_jaw_delta_rad=np.abs(delta).max(),
            prior_steps=ref["steps"],steps=row["steps"]))
    write(OUT,"matched_reproduction.csv",targets)


def integrated():
    folder = OUT.parent/"phase10-control-v1"
    methods = (("reference","E"),("imitation","I"),("decisions","T"))
    if not all((folder/(prefix+"_trials.csv")).exists() for prefix,_ in methods):
        return
    rows = []
    for prefix,k in methods:
        test = [r for r in read(folder/(prefix+"_trials.csv"))
                if r["policy"]==k and r["seed"].startswith("341")]
        assert len(test)==120
        rows.extend(test)
    assert len({r["scene"] for r in rows})==120
    assert {r["scene"] for r in rows}.isdisjoint(r["scene"] for r in read(OUT/"matched_new.csv"))
    for seed in {r["seed"] for r in rows}:
        cases = [r for r in rows if r["seed"]==seed]
        assert {r["policy"] for r in cases}=={"E","I","T"}
        for key in ("scene","initial","lower_state","lower_prefix","close_state","close_prefix"):
            assert len({r[key] for r in cases})==1
        assert len({int(r["learned"]) for r in cases if r["policy"]!="E"})==1
    out = []
    for group in ("narrow","cube","bin","both","all"):
        subset = [r for r in rows if group=="all" or r["group"]==group]
        for change in changes(subset,[("E","T"),("I","T")]):
            out.append(dict(group=group,**change))
    write(OUT,"matched_integrated.csv",out)
    counts = Counter((r["policy"],int(r["learned"]),r["stop"],r["failure"],
                      r["reason"] if not int(r["complete"]) else "") for r in rows)
    write(OUT,"matched_integrated_stops.csv",[
        dict(policy=p,commands=sent,stop=stop,failure=failure,reason=reason,episodes=n)
        for (p,sent,stop,failure,reason),n in sorted(counts.items())])


def report(tracks,repeat=False):
    dev = read(OUT/"matched_dev.csv")
    rows = read(OUT/"matched_new.csv")
    scores = read(OUT/"matched_scores.csv")
    if repeat:
        dev.extend(read(OUT/"matched_repeat_dev.csv"))
        if (OUT/"matched_repeat_new.csv").exists():
            rows.extend(read(OUT/"matched_repeat_new.csv"))
    handoff_drift(tracks)
    write(OUT,"matched_dev_rates.csv",rates(dev))
    stats = rates(rows)
    names = [item["policy"] for item in stats]
    for item in stats:
        part = [r for r in rows if r["policy"]==item["policy"]]
        count = [r for r in part if int(r["learned"])]
        item["before_delegation"] = "" if item["policy"]=="classical" else len(part)-item["delegated"]
        item["after_learned"] = sum(int(r["complete"]) for r in count)
        item["strict_ci_low"],item["strict_ci_high"] = wilson(item["strict_complete"],len(part))
        item["risks"] = sum(any(int(r[k] or 0) for k in RISK) for r in part)
        item["first"] = sum(int(r["first"]) for r in part)
        item["retried"] = sum(int(r["retries"])>0 for r in part)
        item["restored"] = item["complete"]-item["first"]
    pairs = list(itertools.combinations(names,2))
    write(OUT,"matched_new_rates.csv",stats)
    write(OUT,"matched_pairs.csv",changes(rows,pairs))
    evidence = []
    for r in rows:
        d = tracks["narrow",int(r["seed"]),r["policy"]]
        at = np.flatnonzero(d["state"][:-1]=="GRASP")
        q = d["command"][at,5]
        evidence.append(dict(policy=r["policy"],seed=r["seed"],commands=len(q),
            min_rad=q.min() if len(q) else None,final_rad=q[-1] if len(q) else None,
            reopen_rad=q[-1]-q.min() if len(q) else None,
            contact_peak_n=r["peak_pad_n"],failure=r["failure"],reason=r["reason"],**stage_flags(r)))
    write(OUT,"matched_jaw.csv",evidence)
    jaw_groups = []
    for name in names:
        for held in (True,False):
            close = [q for q in evidence if q["policy"]==name and q["commands"]==50 and q["hold"]==held]
            if close:
                column = ("min_rad","final_rad","reopen_rad","contact_peak_n")
                jaw_groups.append(dict(policy=name,held=int(held),episodes=len(close),
                        **{field:np.median([float(q[field]) for q in close]) for field in column}))
    write(OUT,"matched_jaw_medians.csv",jaw_groups)
    eligible = {item["policy"]:item for item in stats}
    threshold = .8
    receipt = dict(target=threshold,counts=[5,17],policy="full",certified_reduction=None,
        scratch_5="ineligible_development",reason="No independent 5-demo scratch result.")
    receipt["observed"] = {k:item["complete"]/len(NEW)>=threshold for k,item in eligible.items()}
    (OUT/"matched_interpretation.json").write_text(json.dumps(receipt,indent=2)+"\n")

    fig,axes = plt.subplots(2,2,figsize=(12,7.1),layout="constrained")
    a,b,c,d = axes.ravel()
    colors = ("#356c9d","#d4812b","#18917d")
    first = [r["label"] for r in scores]
    a.bar(range(len(scores)),[float(r["rmse_deg"]) for r in scores],
          color=[colors[("scratch","full","mix").index(r["mode"])] for r in scores])
    a.set_xticks(range(len(first)),first)
    a.set(ylabel="6-axis RMSE (deg)",title="Validation · 691 expert frames")
    x = np.arange(len(names))
    for i,key in enumerate(("hold","complete","strict_complete")):
        b.bar(x+.245*(i-1),[item[key] for item in stats],width=.245,color=colors[i],label=key)
    labels = [k.replace("replica_","") for k in names]
    b.set_xticks(x,labels)
    b.set(title="Held-out episodes · 24 per controller",ylim=(0,31),ylabel="Completed stage")
    b.legend(fontsize=8,ncol=3)
    levels = ("stop","grasp","hold","complete","strict")
    grid = []
    for name in names:
        trials = [tracks["narrow",s,name] for s in NEW]
        r = [t["meta"] for t in trials]
        grid.append([sum(int(v[k]) for k in ("gate","hold","complete","strict_complete")) for v in r])
        close = [q for q in evidence if q["policy"]==name and q["final_rad"] is not None]
        d.scatter([int(q["seed"])-NEW[0] for q in close],[q["final_rad"] for q in close],
                  alpha=.75,s=23,label=name.replace("replica_",""))
    from matplotlib.colors import ListedColormap
    color = ListedColormap(["#ab392b","#de9156","#efc35d","#79bcb8","#184e6b"])
    im = c.imshow(grid,aspect="auto",vmin=-.5,vmax=4.5,cmap=color,interpolation="none")
    c.set_yticks(range(len(names)),labels)
    c.set_xticks(range(0,len(NEW),2))
    c.set(title="Same 24 layouts",xlabel="Seed offset from 3303000")
    fig.colorbar(im,ax=c,orientation="horizontal",ticks=np.arange(5),shrink=.9,
                 aspect=32).ax.set_xticklabels(levels)
    d.set(title="Final jaw command · grasp entries only",ylabel="rad",xlabel="Seed offset from 3303000")
    d.legend(fontsize=8,ncol=2)
    fig.savefig(FIG/"matched.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    tracks = load()
    repeat = (OUT/"matched_repeat_run.json").exists()
    if repeat:
        tracks.update(load(True))
    report(tracks,repeat)
    integrated()
