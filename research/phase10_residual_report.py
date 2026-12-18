"""Summarize sealed episodes and plot response curves. No fitting or policy evaluation."""
from collections import Counter,defaultdict
from math import sqrt

import matplotlib.pyplot as plt
import numpy as np

from phase10_residual_archive import OUT,FIG,read,write,cfg

COLORS = {"E":"#2f536d","G":"#8763a5","R":"#068774","W":"#c7592d"}
NAMES = {"E":"Classical 9q E","G":"Residual BC","R":"Residual PPO","W":"PPO + force cost"}
STAGES = ("selected","plan","down","bilateral","gate","hold","qualified","hold9j",
          "transfer","physical","verified","withdraw","home","complete","strict_complete",
          "collision","unexpected","wrong","drop","recontact","recontacts")


def rate(rows,k):
    hits = sum(int(r.get(k) or 0)>0 for r in rows)
    n = len(rows)
    if n==0:
        return dict(n=0,success=0)
    z = 1.959963984540054
    p = hits/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(n=n,success=hits,rate=p,lower=max(0.,center-half),upper=min(1.,center+half))


def group(rows,key):
    result = defaultdict(list)
    for r in rows:
        result[r[key]].append(r)
    return result


def summary():
    training = read(OUT/"train.csv")
    learning,stages,paired,metrics = [],[],[],[]
    modes = group(training,"policy")
    exposure = []
    for k,rows in sorted(modes.items()):
        eligible = [r for r in rows if int(r["decisions"])]
        exposure.append(dict(replica=rows[0]["replica"],policy=k,force_weight=rows[0]["force_weight"],
            episodes=len(rows),entered=len(eligible),decisions=sum(int(r["decisions"]) for r in eligible),
            partial_success=sum(float(r["score"])>0 for r in rows),
            mean_all=np.mean([float(r["score"]) for r in rows]),
            mean_given_entry=np.mean([float(r["score"]) for r in eligible]) if eligible else None,
            peak_given_entry=np.mean([float(r["peak_pad_n"]) for r in eligible]) if eligible else None))
    for k,data in sorted(modes.items()):
        for b,batch in sorted(group(data,"batch").items()):
            active = [r for r in batch if int(r["decisions"])]
            scores = np.array([float(r["score"]) for r in batch])
            learning.append(dict(policy=k,batch=int(b)+1,entered=len(active),
                decisions=sum(int(r["decisions"]) for r in batch),n=len(batch),
                mean=scores.mean(),std=scores.std(ddof=1),positive=int(sum(scores>0)),
                grasped=sum(int(r["gate"]) for r in batch),
                peak=float(np.mean([float(r["peak_pad_n"]) for r in active])) if active else None))
    for table in ("validation","fault","trials"):
        if not (OUT/(table+".csv")).exists():
            continue
        values = read(OUT/(table+".csv"))
        baseline = {r["seed"]:r for r in values if r["policy"]=="E"}
        for k,rows in sorted(group(values,"policy").items()):
            passed = [r for r in rows if r["gate"]=="1"]
            for key in STAGES:
                stages.append(dict(table=table,policy=k,stage=key,scope="all",**rate(rows,key)))
                if key in ("hold","hold9j","complete","strict_complete"):
                    stages.append(dict(table=table,policy=k,stage=key,scope="gate",**rate(passed,key)))
            for name,sample in [("peak_pad_n",passed),("prelift_push_mm",passed),
                                ("grip_drift_mm",passed),("elapsed",rows),("reward",rows),
                                ("duration",rows),("residual_cost",rows),("lower_ms",rows),("close_ms",rows)]:
                v = np.array([float(r[name]) for r in sample if r.get(name)])
                if v.size:
                    metrics.append(dict(table=table,policy=k,name=name,n=v.size,
                        mean=v.mean(),median=np.median(v),sd=v.std(),p95=np.quantile(v,.95),max=v.max()))
            for r in rows:
                old = baseline[r["seed"]]
                paired.append(dict(table=table,policy=k,seed=r["seed"],group=r["group"],
                    base=int(old["complete"]),current=int(r["complete"]),
                    transition=int(r["complete"])-int(old["complete"]),
                    fault=r["fault"],reason=r["reason"],prior=old["reason"],
                    reward=float(r["reward"])))
    write("population",exposure)
    write("curves",learning)
    write("rates",stages)
    write("paired",paired)
    write("metrics",metrics)
    return learning,stages


def draw():
    learning,stages = summary()
    fig,ax = plt.subplots(1,3,figsize=(11.5,3.7),layout="constrained")
    for k,label in [("R","Time"),("W","Time + force")]:
        models = [r for r in learning if r["policy"].startswith(k)]
        for a,name,ylabel in zip(ax,("mean","positive","peak"),
                                 ("Return / episode","Qualified holds / 6","Peak pad load (N)")):
            b = sorted(group(models,"batch").items())
            v = np.array([[r[name] for r in batch] for _,batch in b],float)
            mean,sd = v.mean(1),v.std(1,ddof=1)
            x = np.arange(1,len(v)+1)*cfg.BATCH
            a.plot(x,mean,color=COLORS[k],marker="o",label=label)
            a.fill_between(x,mean-sd,mean+sd,color=COLORS[k],alpha=.13,linewidth=0)
            a.set(ylabel=ylabel,xlabel="Episodes per training seed",xticks=x)
            a.grid(axis="y",alpha=.2)
            a.spines[["top","right"]].set_visible(False)
    ax[0].legend(frameon=False)
    fig.suptitle("Residual PPO    /    mean ± SD across three seeds    /    partial task only",ha="left",x=.02)
    fig.savefig(FIG/"train.png",dpi=160)
    plt.close(fig)
    faults = read(OUT/"fault.csv")
    trajectories = group(read(OUT/"fault_events.csv"),"track")
    detail = []
    for r in faults:
        events = trajectories[r["track"]]
        recovery = [e for e in events if e["state"]=="RECOVERY"]
        start = recovery[0] if recovery else None
        end = events[-1]
        detail.append(dict(track=r["track"],fault=r["fault"],policy=r["policy"],
            triggered=r["triggered"],outcome=r["outcome"],reason=r["reason"],
            retries=len(recovery),first_retry=start["event"] if start else "",
            end_s=float(end["sim_s"]),since_entry=r["since_entry"],
            retry_to_stop_s=float(end["sim_s"])-float(start["sim_s"]) if start else None,
            max_rise_mm=r["max_rise_mm"],drift_mm=r["grip_drift_mm"],peak_pad_n=r["peak_pad_n"]))
    write("fault_timing",detail)
    policies = sorted(group(faults,"policy"))
    breakdown = []
    fig,axes = plt.subplots(1,len(policies),figsize=(10,4.5),layout="constrained",squeeze=False)
    palette = {"safe_stop":"#4d6695","timeout_stop":"#7587af","recovered":"#07816a",
               "recovery_failed":"#d19a36","other_stop":"#9a5e40","unsafe":"#af3138",
               "not_reached":"#d2dce4"}
    for col,k in enumerate(policies):
        a = axes[0,col]
        grouped = group([r for r in faults if r["policy"]==k],"fault")
        left = np.zeros(len(cfg.EVENTS))
        for outcome,color in palette.items():
            count = [sum(v["outcome"]==outcome for v in grouped[e]) for e in cfg.EVENTS]
            if sum(count):
                a.barh(cfg.EVENTS,count,left=left,color=color,label=outcome.replace("_"," "))
                left += count
        assert (left==2).all()
        for event,rows in grouped.items():
            breakdown.append(dict(policy=k,fault=event,**Counter(r["outcome"] for r in rows),
                          reached=sum(int(r["attempted"]) for r in rows),
                          passed=sum(int(r["pass_case"]) for r in rows)))
        a.invert_yaxis()
        a.set(title=NAMES[k],xticks=(0,1,2),xlim=(0,2),xlabel="Episodes")
        a.spines[["top","right"]].set_visible(False)
        a.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=3,
                 fontsize=8,frameon=False)
    fig.savefig(FIG/"faults.png",dpi=160)
    plt.close(fig)
    write("disturbances",breakdown)
    if not (OUT/"trials.csv").exists():
        return
    rows = [r for r in stages if r["table"]=="trials" and r["scope"]=="all"]
    fig,a = plt.subplots(figsize=(9,4.2),layout="constrained")
    keys = ("selected","plan","down","gate","hold","transfer","verified","complete","strict_complete")
    for i,(k,series) in enumerate(sorted(group(rows,"policy").items())):
        values = {r["stage"]:r for r in series}
        x = np.arange(len(keys))+(i-1)*.23
        y = np.array([values[s]["rate"] for s in keys])
        a.bar(x,y,width=.21,color=COLORS[k],label=NAMES[k])
        a.errorbar(x,y,yerr=np.maximum(0,np.array([y-[values[s]["lower"] for s in keys],
                [values[s]["upper"] for s in keys]-y])),fmt="none",capsize=2,alpha=.6,
                ecolor="#102737",linewidth=.8)
    a.set(xticks=np.arange(len(keys)),xticklabels=("Select","Plan","Lower","Grasp","Hold",
          "Carry","Confirm","HOME","Strict"),ylim=(0,1.05),ylabel="Fraction of all scenes")
    a.legend(loc="lower left",ncol=3,bbox_to_anchor=(0,1.02),frameon=False)
    a.spines[["top","right"]].set_visible(False)
    a.grid(axis="y",alpha=.2)
    fig.savefig(FIG/"paired.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    draw()
