"""Matched 9r outcomes, including episodes that ended before policy delegation."""
from collections import Counter
import json
from math import sqrt
from statistics import mean, median

import matplotlib.pyplot as plt
import numpy as np

from phase09_adapt_grid_archive import BATCHES, FREEZE, OUT, FIG, load, read, RISK
from phase09_domain_report import write


def interval(x,n):
    if not n:
        return None,None
    z = 1.95996398454
    a = (x+z*z/2)/(n+z*z)
    half = z*sqrt(x*(1-x/n)+z*z/4)/(n+z*z)
    return max(0.,a-half),min(1.,a+half)


def pairs(rows):
    successes = {}
    for r in rows:
        successes.setdefault(r["policy"],{})[int(r["seed"])] = int(r["complete"])
    for k,a in successes.items():
        for j,b in successes.items():
            if k==j:
                continue
            assert a.keys()==b.keys()
            outcome = Counter((a[s],b[s]) for s in a)
            yield dict(reference=k,policy=j,n=len(a),both=outcome[1,1],neither=outcome[0,0],
                       gain=outcome[0,1],loss=outcome[1,0],net=sum(b.values())-sum(a.values()),
                       gained_seeds=" ".join(str(s) for s in sorted(a) if b[s]>a[s]),
                       lost_seeds=" ".join(str(s) for s in sorted(a) if b[s]<a[s]))


def summary(rows):
    for k in dict.fromkeys(r["policy"] for r in rows):
        part = [r for r in rows if r["policy"]==k]
        done = [r for r in part if int(r["complete"])]
        n = len(part)
        low,high = interval(len(done),n)
        counts = {f:sum(int(r[f] or 0) for r in part) for f in
                  ("selected","ik","plan","descended","delegated","learned","bilateral","gate","lift","hold",
                   "transfer","opened","withdraw","verified","physical","home","first","complete",
                   "strict_complete","fallback",*RISK)}
        applied = sum(int(r["learned"])>0 for r in part)
        clean = sum(not int(r["fallback"] or 0) and int(r["learned"])>0 for r in done)
        yield dict(policy=k,n=n,**counts,applied_episodes=applied,unassisted_after_handoff=clean,
                   rate=len(done)/n,low=low,high=high,conditional=clean/applied if applied else None,
                   strict_rate=counts["strict_complete"]/n,
                   sim_s=mean(float(r["duration"]) for r in part),
                   success_s=median(float(r["duration"]) for r in done) if done else None,
                   cpu_wall_s=mean(float(r["elapsed"]) for r in part),
                   reasons=json.dumps(Counter(r["reason"] for r in part if not int(r["complete"])),
                                      sort_keys=True))


def plot(results):
    fig,(ax,steps) = plt.subplots(1,2,figsize=(12,1.9+len(results)*.47),
                                  gridspec_kw=dict(width_ratios=[1.5,1]),layout="constrained")
    names = [r["policy"].replace("_43_jaw","").replace("_"," ") for r in results]
    y = np.arange(len(names))
    colors = ["#33475e" if k=="classical" else "#305fa4" if "scratch" in k else "#048675" for k in names]
    for j,r in enumerate(results):
        ax.hlines(j,r["low"],r["high"],color=colors[j],linewidth=2)
        ax.scatter(r["rate"],j,color=colors[j],s=53)
        ax.text(1.05,j,f"{r['complete']}/{r['n']}",va="center",fontsize=9)
    ax.set(yticks=y,yticklabels=names,xticks=[0,.25,.5,.75,1],xticklabels=["0","25","50","75","100"],
           ylim=(len(names)-.5,-.5), xlim=(-.03,1.24),xlabel="Complete (%)   /   Wilson 95% interval",
           title="From HOME to placement and HOME")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.axvline(.8,color="#b27331",ls=":",lw=1)
    ax.grid(axis="x",alpha=.2)
    keys = ("selected","descended","bilateral","hold","physical","complete")
    arr = np.array([[r[k] for k in keys] for r in results])
    steps.imshow(arr,cmap="Blues",vmin=0,vmax=results[0]["n"],aspect="auto")
    for (i,j),v in np.ndenumerate(arr):
        steps.text(j,i,str(v),ha="center",va="center",color="white" if v>.5*results[0]["n"] else "#112538")
    steps.set(yticks=[],xticks=np.arange(len(keys)),xticklabels=["Select","Lower","Pads","Hold","Place","Done"],
              title="Stage counts   /   all 30 scenes")
    fig.savefig(FIG/"grid_outcomes.png",dpi=155)
    plt.close(fig)


def report():
    dev = [d["meta"] for d in load("dev").values()]
    write(OUT,"grid_dev_summary.csv",list(summary(dev)))
    write(OUT,"grid_dev_pairs.csv",list(pairs(dev)))
    if not all((OUT/f"grid_{t}_run.json").exists() for t in BATCHES):
        return
    plan = json.loads(FREEZE.read_text())
    test = [d["meta"] for tag in BATCHES for d in load(tag).values()]
    assert len({r["scene"] for r in test+dev})==36
    assert len(test)==30*(1+len(plan["eligible"]))
    results = list(summary(test))
    write(OUT,"grid_test_summary.csv",results)
    write(OUT,"grid_test_pairs.csv",list(pairs(test)))
    plot(results)


if __name__=="__main__":
    report()
