"""Generate charts and confidence intervals from saved measurements only."""
from collections import Counter
import json
from math import sqrt
from statistics import mean, median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase10_archive import OBS, OUT, ROOT, FIG, read, save, check_observation
from phase10_baseline import read_audit

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.color":"#e1e7ed","axes.axisbelow":True})
BLUE,ORANGE,GREEN = "#175580","#c75525","#008573"
PANELS = ROOT/"figures/phase10/observation"


def ci(k,n):
    if not n:
        return dict(k=k,n=n,rate=None,low=None,high=None)
    z = 1.95996398454
    p,c = k/n,z*z/n
    center = (p+c/2)/(1+c)
    radius = z*sqrt(p*(1-p)/n+c/(4*n))/(1+c)
    return dict(k=k,n=n,rate=p,low=max(0,center-radius),high=min(1,center+radius))


def done(fig,path,title):
    fig.suptitle(title,fontsize=15,fontweight="bold",x=.05,ha="left",color="#123452")
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(path,dpi=140,bbox_inches="tight")
    plt.close(fig)


def overview():
    check_observation()
    PANELS.mkdir(exist_ok=True,parents=True)
    decisions = read(OBS/"decisions.csv")
    test = [r for r in decisions if r["split"]=="test"]
    strategies = ("home","fixed_first","random","heuristic","bandit","ppo")
    rows = []
    for arm in strategies:
        for part in ("all","occluded"):
            subset = [r for r in test if r["arm"]==arm and (part=="all" or not int(r["home_clear"]))]
            rows.append(dict(arm=arm,group=part,**ci(sum(int(r["success"]) for r in subset),len(subset)),
                             found=sum(int(r["found"]) for r in subset),
                             reward=mean(float(r["reward"]) for r in subset)))
    save(OBS/"summary.csv",rows)
    data = read(OBS/"learning.csv")
    fig,axes = plt.subplots(1,2,figsize=(11,4.2))
    logs = []
    for i,arm in enumerate(("sparse","dense","potential","curriculum","imitate","time0","time4")):
        runs = [r for r in data if r["arm"]==arm]
        val = [r for r in decisions if r["arm"]==arm and r["split"]=="valid"]
        counts = [sum(int(r["success"]) for r in val if int(r["model_seed"])==s) for s in (43,101,269)]
        logs.append(dict(arm=arm,validation_counts="|".join(map(str,counts)),mean_rate=np.mean(counts)/24,
                         sd=np.std(counts,ddof=1)/24))
        for ax,key in zip(axes,("reward","success")):
            y = np.array([float(r[key]) for r in runs]).reshape(3,36).mean(0)
            ax.plot(32*np.arange(1,37),y,label=arm,ls="--" if i in (2,5) else "-",lw=1.5)
            ax.set_xlabel("Sampled decisions per training seed")
    save(OBS/"ablation.csv",logs)
    axes[0].set_title("Mean training return")
    axes[1].set_title("Object and bin verified / decision")
    axes[1].legend(ncol=2,fontsize=8)
    done(fig,PANELS/"learning.png","One-decision pilot  /  3 training seeds, repeated access to 80 scenes")
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,part in zip(axes,("all","occluded")):
        items = [r for r in rows if r["group"]==part]
        ax.barh(strategies,[r["rate"] for r in items],color=[BLUE]*3+[GREEN]*2+[ORANGE])
        for j,r in enumerate(items):
            ax.plot([r["low"],r["high"]],[j,j],color="#172934",lw=1.6)
            ax.text(.98,j,f"{r['k']}/{r['n']}",va="center",ha="right")
        ax.set(xlim=(0,1),title="All scenes" if part=="all" else "HOME failed to see bin")
        ax.invert_yaxis()
    done(fig,PANELS/"choices.png","Object and destination verified  /  Wilson 95% intervals")
    print(logs)


if __name__=="__main__":
    overview()
