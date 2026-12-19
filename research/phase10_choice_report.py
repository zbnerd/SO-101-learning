"""Post-hoc inference checks on the matched, one-decision development experiment."""
from collections import Counter
import json
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

from phase10_choice import ARMS, METHODS
from phase10_hybrid_archive import CHOICE, CFIG, load
from phase10_hybrid_baseline import csv_rows, write, interval, transition


def compare():
    tracks = load("choice")
    rows = csv_rows(CHOICE/"validation.csv")
    curve = csv_rows(CHOICE/"curve.csv")
    data = []
    for seed in (43,47,53):
        reference = {int(r["seed"]) for r in rows if r["method"]=="fixed" and int(r["complete"])}
        for label in METHODS:
            sample = [r for r in rows if int(r["train_seed"])==seed and r["method"]==label]
            ids = {int(r["seed"]) for r in sample if int(r["complete"])}
            assert len(sample)==6
            low,high = interval(len(ids),6)
            freq = Counter(r["arm"] for r in sample)
            data.append(dict(seed=seed,method=label,episodes=len(sample),completed=len(ids),low=low,high=high,
                            reward=mean(float(r["reward"]) for r in sample),
                            **{k:freq[k] for k in (*ARMS,"not_reached")},**transition(reference,ids)))
    write(CHOICE/"summary.csv",data)
    costs = []
    for track in tracks.values():
        r = track["meta"]
        if r["subset"]!="validation":
            continue
        for key,unit in {"switch":int(r["delegated"]), "retry":int(r["retries"] or 0),
                         "decision_ms":float(r.get("selector_ms") or 0)/33.33,
                         "veto":any(a["decision"]!="clear" for a in track["actions"])}.items():
            # No extra incentive to force a retry or cancel a legitimate veto.
            cost = min(float(unit),1.)*int(r["complete"])
            for weight in (0.,.1,.5,1.):
                costs.append(dict(seed=r["seed"],arm=r["policy"],feature=key,feature_value=float(unit),
                                  weight=weight,complete=r["complete"],cost=weight*cost,
                                  reward=float(r["reward"])-weight*cost))
    write(CHOICE/"costs.csv",costs)
    fig,ax = plt.subplots(1,3,figsize=(13,4.3),layout="constrained")
    for i,s in enumerate((43,47,53)):
        values = [float(r["return_mean"]) for r in curve if int(r["seed"])==s]
        ax[0].plot(np.arange(5,41),np.convolve(values,[.2]*5,mode="valid"),label=s)
    ax[0].legend(title="Train seed",frameon=False)
    ax[0].set(xlabel="PPO update (5-update trailing mean)",ylabel="Sampled training return")
    colors = ["#036970","#e28136","#746caa","#cdd2d9"]
    labels = (*ARMS,"not_reached")
    for i,s in enumerate((43,47,53)):
        row = [r for r in data if r["method"]=="ppo" and r["seed"]==s][0]
        x = 0
        for color,k in zip(colors,labels):
            ax[1].barh(str(s),row[k],left=x,color=color,label=k if not i else None)
            x += row[k]
    ax[1].set(xlabel="Validation episodes",ylabel="PPO training seed",xlim=(0,6))
    ax[1].legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1),fontsize=8,frameon=False)
    for i,s in enumerate((43,47,53)):
        ax[2].scatter([r["completed"] for r in data if r["seed"]==s],np.arange(len(METHODS))+.15*(i-1),
                      s=27,label=s)
    ax[2].set(yticks=range(len(METHODS)),yticklabels=METHODS,xlim=(-.1,6.1),xlabel="Completed out of 6")
    ax[2].axvline(4,ls=":",lw=1,color="#516070")
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
    fig.suptitle("10j   |   One jaw switch, matched development rollouts",fontweight="bold")
    fig.savefig(CFIG/"policy.png",dpi=150)
    plt.close(fig)
    return data


if __name__=="__main__":
    print(json.dumps([r for r in compare() if r["method"]=="ppo"],indent=2))
