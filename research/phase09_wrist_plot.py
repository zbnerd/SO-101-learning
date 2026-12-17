"""Plot the paired arm measurements and one-input effects from Kaggle's wrist probe."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/"results/phase09-wrist-probe-v1"
NAMES = {
    "reset_wrist_flex":"Wrist flex at start",
    "reset_shoulder_lift":"Shoulder lift at start",
    "reset_elbow_flex":"Elbow at start",
    "reset_gripper":"Gripper at start",
    "no_jaw_history":"Zero gripper history",
    "first_top":"First top image",
    "first_wrist":"First wrist image",
    "real_top":"Train top images",
    "real_wrist":"Train wrist images",
    "real_both":"Train image pairs",
}


def read(name):
    with (FOLDER/name).open() as f:
        return list(csv.DictReader(f))


def plot():
    meta = json.loads((FOLDER/"wrist.json").read_text())
    trace, effects = read("hold.csv"), read("probes.csv")
    keys = [(k,s) for k in "AC" for s in ("11","23","37","53","71")]
    fig, axes = plt.subplots(2,2,figsize=(12,8.0),height_ratios=[1,1.3],layout="constrained")
    for ax,code,name in zip(axes[0],"ws",("Wrist flex","Shoulder lift")):
        for trial,color,label in (("original","#345985","History masked"),
                                  ("held","#c05827","Masked + wrist target held")):
            series = np.array([[float(x[f"{trial}_{code}_deg"]) for x in trace
                                if (x["condition"],x["seed"])==key] for key in keys])
            assert series.shape==(10,121)
            t = np.arange(121)/meta["fps"]
            ax.plot(t,series.T,color=color,lw=.9,alpha=.22)
            ax.plot(t,np.median(series,axis=0),color=color,lw=2.2,label=label)
        threshold = meta["references"]["validation_min_deg"] if code=="w" else -99
        ax.axhline(threshold,ls="--",color="#64516c",lw=.9)
        ax.set(xlim=(0,4),xlabel="Time (s)",ylabel="Angle (°)",title=name+"   |   10 trials and median")
        if code=="w":
            ax.legend(fontsize=8,loc="lower left")
    for ax,axis in zip(axes[1],("wrist","shoulder")):
        for i,(key,name) in enumerate(NAMES.items()):
            for k,delta,color in (("A",-.12,"#345985"),("C",.12,"#cd602d")):
                y = [float(x[axis+"_change"]) for x in effects if x["condition"]==k
                     and x["intervention"]==key and x["window"]=="before"]
                assert len(y)==5
                ax.scatter(y,np.full(5,i+delta),color=color,alpha=.55,s=18,label=k if i==0 else None)
                ax.plot([min(y),max(y)],[i+delta]*2,lw=1,color=color,alpha=.45)
        ax.axvline(0,ls="--",lw=1,color="#45555e")
        ax.set(yticks=np.arange(len(NAMES)),yticklabels=list(NAMES.values()),
               title=axis.title()+"   |   Change in predicted residual",
               xlabel="Native units    ← lower target      higher target →")
        ax.set_ylim(len(NAMES)+.5,-.7)
        ax.legend(ncol=2,loc="lower right",fontsize=8)
    fig.suptitle("SO-101    /    BC epoch 8    /    Arm history masked    /    No added delay")
    fig.savefig(ROOT/"figures/phase09/wrist.png",dpi=145)
    plt.close(fig)


def closed_loop():
    curves = read("hold.csv")
    with (FOLDER.parent/"phase09-wrist-input-v1/trace.csv").open() as f:
        trace = list(csv.DictReader(f))
    fig, axes = plt.subplots(2,2,figsize=(11,6.8),layout="constrained",sharex=True,sharey="row")
    t = np.arange(121)/30
    for col,k in enumerate("AC"):
        for row,j in enumerate(("wrist","shoulder")):
            ax = axes[row,col]
            for code,name,color in (("original","Masked BC","#446382"),
                                     ("elbow_flex","Elbow input at start","#07826f"),
                                     ("wrist_flex","Wrist input at start","#b1424b"),
                                     ("held","Wrist target at start","#b47624")):
                fixed = code in ("original","held")
                key = code+"_"+j[0]+"_deg" if fixed else j+"_deg"
                data = curves if fixed else trace
                y = np.array([[float(x[key]) for x in data if x["condition"]==k and x["seed"]==seed
                               and (fixed or x["input_fixed"]==code)] for seed in ("11","23","37","53","71")])
                assert y.shape==(5,121)
                ax.plot(t,np.median(y,axis=0),color=color,lw=2,label=name)
            ax.axhline(31.808 if row==0 else -99,ls="--",lw=1,color="#7b707e")
            ax.grid(axis="y",alpha=.2)
            ax.set_xlim(0,4)
        axes[0,col].set_title("A   /   Stock damping" if col==0 else "C   /   4 × damping")
        axes[1,col].set_xlabel("Time (s)")
    axes[0,0].set_ylabel("Wrist flex (°)")
    axes[1,0].set_ylabel("Shoulder lift (°)")
    fig.suptitle("SO-101    /    BC with arm history masked    /    Median of 5 layouts")
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=4,loc="outside lower center")
    fig.savefig(ROOT/"figures/phase09/wrist_input.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    plot()
    closed_loop()
