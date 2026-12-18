"""Matched attribution on saved releases. No fitting and no changes to admission rules."""
from statistics import mean
import numpy as np
from phase09_range_report import flag, split
from phase10_archive import ROOT, OUT, FIG, read, save
from phase10_report import plt, done, ci, BLUE, GREEN, ORANGE
from phase10_baseline import read_audit


def midpoint():
    """Check the same six 10d validation scenes against a non-learned residual midpoint."""
    neutral = read(OUT/"hybrid_midpoint_trials.csv")
    data = read(ROOT/"results/phase10-residual-v1/validation.csv")
    assert len(neutral)==6
    rows = []
    for z in neutral:
        sample = [r for r in data if r["seed"]==z["seed"] and r["policy"] in ("E","G","R")]
        assert len(sample)==3 and z["policy"]=="Z"
        for r in sample:
            assert (r["initial"],r["scene"])==(z["initial"],z["scene"])
            assert r["lower_prefix"]==z["lower_prefix"]
        for r in sample+[z]:
            rows.append({k:r.get(k,"") for k in
                 ("seed","policy","group","lower_delta","close_delta","bilateral","peak_pad_n",
                  "prelift_push_mm","slip_mm","hold","verified","complete","strict_complete","reason")})
    save(OUT/"midpoint.csv",rows)


def attribute(test,regression):
    history = read_audit()
    misses = [r for r in regression if int(r["seed"]) in set(history["failed"])]
    contrasts = []
    for purpose,sample,arms in (("new",test,("DO","DP","OP","PQ","QK","PJ","PL","ET","IT","ER","GR")),
                                 ("missed",misses,("OP","PQ","QK","OU","UQ","UV","VX","XK","QX"))):
        for a,b in arms:
            records = {(r["seed"],r["policy"]):r for r in sample}
            if not all(any(k==key for _,k in records) for key in (a,b)):
                continue
            for s in sorted({s for s,_ in records}):
                x,y = records[s,a],records[s,b]
                row = dict(set=purpose,seed=s,base=a,method=b,group=x["group"],
                    same_rollout=int(x["sha256"]==y["sha256"]),
                    base_action=x.get("action",""),chosen=y.get("action",""),
                    rescan=y.get("rescan",""),route=y.get("route_action",""),
                    last_method=y.get("final_method",""),original=x["reason"],final=y["reason"])
                for metric in ("selected","hold","plan_planned","transfer","verified","complete","strict_complete"):
                    row[metric] = flag(y,metric)-flag(x,metric)
                contrasts.append(row)
    save(OUT/"effects.csv",contrasts)
    interventions = []
    for subset,batch in (("missed",misses),("new",test)):
        for (k,),v in split(batch,("policy",)):
            for key in ("action","rescan","route_action","final_method"):
                for (choice,),data in split([r for r in v if r.get(key)],(key,)):
                    interventions.append(dict(set=subset,policy=k,feature=key,value=choice,
                        **ci(sum(flag(r,"complete") for r in data),len(data)),
                        **{m:sum(flag(r,m) for r in data) for m in ("selected","plan_planned","hold","transfer","verified")},
                        duration=mean(float(r["duration"]) for r in data)))
    save(OUT/"interventions.csv",interventions)
    missing = {}
    for (s,),v in split(misses,("seed",)):
        missing[s] = {r["policy"]:r for r in v}
    methods = [k for k in "OPQK" if all(k in d for d in missing.values())]
    assert len(missing)==73 and methods
    old = [r for r in read(ROOT/"results/phase09-payload-v1/trials.csv") if r["seed"] in missing]
    stages = ("selected","plan","bilateral","hold","transfer","verified","complete")
    stage_names = ["Target","Plan","Contact","Hold","Carry","Sensor","HOME"]
    prev = {s:max(sum(flag(r,k) for k in stages) for r in old if r["seed"]==s) for s in missing}
    order = sorted(missing,key=lambda s:(prev[s],int(s)))
    fig,(ax,bx) = plt.subplots(2,1,figsize=(12,5.8),gridspec_kw={"height_ratios":[3,2]})
    x = np.arange(len(stages))
    for i,k in enumerate(methods):
        counts = [sum(flag(d[k],m) for d in missing.values()) for m in stages]
        bars = ax.bar(x+(i-(len(methods)-1)/2)*.18,counts,width=.178,
               label=dict(O="Visibility",P="PPO",Q="PPO + rescan",K="+ routing")[k],
               color=["#91a8bf",BLUE,GREEN,ORANGE][i])
        ax.bar_label(bars,padding=1,fontsize=9)
    ax.set(xticks=x,xticklabels=stage_names,ylabel="Scenes (of 73)")
    ax.set_ylim(0,max(4,ax.get_ylim()[1]*1.34))
    ax.legend(frameon=False,ncol=4,loc="upper right")
    grid = [[prev[s] for s in order]]+[[sum(flag(missing[s][k],m) for m in stages)
                                          for s in order] for k in methods]
    bx.grid(False)
    heat = bx.imshow(grid,aspect="auto",cmap="YlGnBu",vmin=0,vmax=7)
    bx.set(yticks=range(len(methods)+1),yticklabels=["Old best"]+methods,
           xlabel="Same 73 scenes, ordered by previous milestone count",xticks=[])
    fig.colorbar(heat,ax=bx,label="Criteria met",ticks=range(8),pad=.01)
    done(fig,FIG/"recovery.png","All seven earlier controllers failed  /  regression only")
    save(OUT/"milestones.csv",[dict(seed=s,previous_max=prev[s],
          **{k:grid[i+1][j] for i,k in enumerate(methods)}) for j,s in enumerate(order)])


def penalties():
    data = read(OUT/"cost_sensitivity.csv")
    group = sorted({r["policy"] for r in data})
    columns = list(dict.fromkeys(r["name"] for r in data))
    lookup = {(r["policy"],r["name"]):float(r["mean_penalty"]) for r in data}
    x = np.array([[lookup[k,m] for m in columns] for k in group])
    fig,ax = plt.subplots(figsize=(10,6))
    ax.grid(False)
    ax.imshow(x,cmap="Oranges",vmin=0,vmax=max(.03,x.max()*1.18),aspect="auto")
    ax.set(yticks=range(len(group)),yticklabels=group,xticks=range(len(columns)),xticklabels=columns)
    for (i,j),v in np.ndenumerate(x):
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>.7*x.max() else "#2b2c30")
    done(fig,FIG/"penalty.png","Change in mean return if cost weight = 1  /  debit magnitude, no retraining")
