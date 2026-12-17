"""Plot saved per-trial Kaggle metrics. No model, scene, labels or simulation required."""
from collections import Counter
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/phase09-pregrasp-v1"
OUT=ROOT/"figures/phase09/pregrasp"


def rows(filename,**filters):
    with (DATA/(filename+".csv")).open() as stream:
        return [r for r in csv.DictReader(stream) if all(r[k]==str(v) for k,v in filters.items())]


def column(data,key):
    return np.array([float(r[key]) if r[key] else np.nan for r in data])


def save(fig,name):
    fig.tight_layout(pad=2.2)
    fig.savefig(OUT/name,dpi=135)
    plt.close(fig)


def main():
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                         "axes.axisbelow":True,"grid.alpha":.18,"font.size":10})
    fig,ax=plt.subplots(2,2,figsize=(12,7))
    methods=["depth","grid","grid_locked","transfer","transfer_locked"]
    for j,key in enumerate(methods):
        g=rows("fresh_summary",method=key)
        ax[0,0].bar(np.arange(3)+(j-2)*.16,column(g,"f1"),width=.15,label=key)
    ax[0,0].set(xticks=np.arange(3),xticklabels=["Same model","New shape","Overlap"],
                title="Box F1 by observed class (macro)",ylim=(0,1.08))
    ax[0,0].legend(fontsize=7,ncol=2)
    for key in ("pen","block","yellow_tube"):
        g=rows("rotation",split="test",name=key)
        for a,field in zip((ax[0,1],ax[1,0]),("yaw_deg","wrist_rad")):
            values=column(g,field)
            if key=="pen" and field=="yaw_deg":
                values=np.rad2deg(np.unwrap(np.deg2rad(values),period=np.pi))
            a.plot(column(g,"angle_deg"),values,"o-",label=key)
            a.set_xlabel("Fixture yaw (deg)")
            a.legend(fontsize=8)
    ax[0,1].set_title("Closing axis (deg), symmetric solutions")
    ax[1,0].set_title("Selected wrist command (rad)")
    g=rows("routes",split="test",mode="search",crowded=0)
    keys=list(dict.fromkeys(r["name"] for r in g))
    ax[1,1].barh(keys,[sum(int(r["success"]) for r in g if r["name"]==k) for k in keys],color="#108570")
    ax[1,1].set(title="Independent static stop / 5 per class",xlim=(0,5.1))
    save(fig,"benchmarks.png")
    fig,ax=plt.subplots(2,2,figsize=(12,7))
    g=rows("schedule")
    for hz in ("5","10"):
        sample=[r for r in g if r["hz"]==hz]
        for a,f in zip(ax[0],("jitter_ms","plan_ms")):
            z=column(sample,f)
            a.plot(np.flatnonzero(np.isfinite(z)),z[np.isfinite(z)],".-",label=hz+" Hz")
            a.legend()
            a.set_xlabel("Control slot")
    ax[0,0].set_title("Hold loop start jitter (ms)")
    ax[0,1].set_title("Plan completion incl. injected stall (ms)")
    for file,seed,title,color in (("route_trace",1940000,"Direct / unobstructed","#3268a0"),
                                  ("detours",2040202,"Detour / bottle","#e27232")):
        g=rows(file,seed=seed)
        if file=="route_trace":
            g=[r for r in g if r["mode"]=="search"]
        ax[1,0].plot(column(g,"y")*1000,column(g,"z")*1000,label=title,color=color,lw=2)
    ax[1,0].fill_between([.08*1000-17,.08*1000+17],[75,75],color="gray",alpha=.4,label="Bottle Y-Z extent")
    ax[1,0].legend(fontsize=8)
    ax[1,0].set(xlabel="Y (mm)",ylabel="TCP Z (mm)",title="Two different scenes / elevation")
    g=rows("integrated",split="test",method="pbvs")
    counts=Counter(r["status"] for r in g)
    ax[1,1].bar(counts.keys(),counts.values(),color="#ba4e42")
    ax[1,1].set(title="v11 feedback terminal states / 24",ylabel="Trials")
    save(fig,"motion.png")
    if not (DATA/"fusion_trace.csv").exists():
        return
    fig,ax=plt.subplots(2,2,figsize=(12,7))
    options=[x for x in rows("parked",method="fusion") if int(x["seed"])%100>=3]
    picked=next((x for x in options if x["case"]=="combined" and x["success"]=="1"),
                next((x for x in options if x["changes"]!="0"),options[0]))
    for method in ("fixed","fusion"):
        g=rows("parked_trace",seed=picked["seed"],method=method)
        for a,field in zip(ax[0],("err_mm","angle")):
            a.plot(column(g,"frame")/30,column(g,field),label=method)
            a.set_xlabel("Simulation time (s)")
            a.legend()
        if method=="fusion":
            for f in ("target_x","estimate_x","x"):
                ax[1,0].plot(column(g,"frame")/30,column(g,f)*1000,label=f)
            ax[1,0].set(xlabel="Simulation time (s)",ylabel="Base X (mm)",title="Object, estimate and TCP")
            ax[1,0].legend()
    for a,value,title in zip(ax[0],(5,10),("XYZ (mm)","Axis (deg)")):
        a.axhline(value,color="k",ls=":")
        a.set_title(title+" / "+picked["case"]+" / "+picked["seed"])
    for k,method in enumerate(("fixed","fusion")):
        g=[x for x in rows("parked",method=method) if int(x["seed"])%100>=3]
        keys=list(dict.fromkeys(x["case"] for x in g))
        ax[1,1].barh(np.arange(len(keys))+.33*k,[sum(int(x["success"]) for x in g if x["case"]==j)
                     for j in keys],height=.32,label=method)
    ax[1,1].set(yticks=np.arange(len(keys))+.16,yticklabels=keys,title="Paired stops / 3 per condition",xlim=(0,4.5))
    ax[1,1].legend()
    save(fig,"correction.png")
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    g=rows("parked_trace",seed=2100504,method="fusion")
    for key in ("yaw","actual_yaw"):
        ax[0].plot(column(g,"frame")/30,np.rad2deg((column(g,key)+np.pi/4)%(np.pi/2)-np.pi/4),label=key)
    ax[0].set(title="Combined / 2100504",ylabel="Angle modulo 90 (deg)",xlabel="Time (s)")
    ax[0].legend()
    for k,title in ((2100504,"Pass"),(2100503,"Outside 5 mm"),(2100103,"Stop")):
        g=rows("parked_trace",seed=k,method="fusion")
        ax[1].plot(column(g,"frame")/30,column(g,"err_mm"),label=title)
    ax[1].axhline(5,ls=":",color="k")
    ax[1].set_yscale("log")
    ax[1].set(title="Independent trials",ylabel="TCP error (mm)",xlabel="Time (s)")
    ax[1].legend(fontsize=8)
    cases=Counter("success" if x["success"]=="1" else "before start" if not int(x["started"])
                  else "5 mm" if x["status"]=="finished" else "stop" for x in options)
    ax[2].bar(cases.keys(),cases.values(),color=["#268369","#cd6445","#ac7242","#b4885b"])
    ax[2].set(title="Outcome / 21 new layouts",ylabel="Count")
    ax[2].tick_params(axis="x",rotation=15)
    save(fig,"outcome.png")


if __name__=="__main__":
    main()
