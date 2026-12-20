"""Supplement to the native MuJoCo viewer. No command or model API."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from phase09_gates_viewer import ROOT,DATA,FIG,read,ZipFile,BytesIO,verify

BLUE="#236184"
RED="#be4d32"
GREEN="#087960"


def graph(job,seed,track):
    lookup=dict(seed=str(seed),kind=track,algorithm="P4",mode="F",order="cost",buffer="B4")
    q,=[r for r in read(DATA/job/"queries.csv") if all(r[k]==v for k,v in lookup.items())]
    groups=defaultdict(list)
    for r in read(DATA/job/"edges.csv"):
        if int(r["seed"])==seed and r["kind"]==track and r["action"]!="replan":
            groups[r["parent"].split("/")[-1]].append(r)
    return q,groups


def replay(run,seed):
    candidates=[r for r in read(DATA/run/"trials.csv") if int(r["seed"])==seed and r["policy"]!="off"]
    row,=candidates
    with ZipFile(FIG/run/"replay.zip") as z:
        with np.load(BytesIO(z.read(row["track"]+".npz"))) as a:
            verify(row,a)
            return row,dict(a)


def plots(job,seed,track,group,episode):
    fig,ax=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    def draw():
        nonlocal group
        for a in ax.flat:
            a.clear()
            a.spines[["top","right"]].set_visible(False)
        q,g=graph(job,seed,track)
        row,d=replay("chain",episode)
        fig.suptitle(f"Geometry only     #{seed}   {track}   L{q['level']}    |    T5 regression     #{episode}   {row['stop']}",
                     weight="bold",size=14)
        left,right=ax[0]
        left.set_title(f"Plan candidates    {q['status']}     {len(g)} expanded parents",loc="left")
        left.set_xlim(-.4,1.5)
        left.set_xticks([])
        left.set_yticks([])
        left.spines[["left","bottom"]].set_visible(False)
        path=q["order_found"] or "No plan"
        left.set_xlabel(f"Forecast    {path}",loc="left")
        if g:
            group%=len(g)
            parent,records=list(g.items())[group]
            left.scatter(0,0,color=BLUE,s=110)
            left.text(-.35,0,"#"+parent)
            y=np.linspace(1,-1,len(records))
            for j,(a,r) in enumerate(zip(y,records)):
                ok=r["status"]=="feasible"
                col=GREEN if ok else RED
                left.plot([.03,.7],[0,a],lw=.8,color=col,alpha=.55)
                left.scatter(.7,a,color=col,s=18)
                if j%max(1,(len(y)+13)//14)==0:
                    label=r["reason"] or "feasible"
                    left.text(.75,a,f"{r['action']} {r['actor']}   {int(r['axis'])*90} deg   {label}   {float(r['cost']):.2f}",
                              size=8,va="center")
            left.text(-.37,-.97,f"Parent {group+1}/{len(g)}\n{len(records)} edges",size=9)
        options=[r for r in read(DATA/"chain/options.csv") if int(r["seed"])==episode]
        right.set_title("T5 candidate cost   |   partial paths excluded",loc="left")
        for j,r in enumerate(options):
            full=r["T4"]=="1"
            cost=float(r["cost"]) if full else 0.
            label="selected" if r["selected"]=="1" else "viable" if full else r["reason"]
            right.barh(j,cost,color=GREEN if label=="selected" else BLUE)
            right.text(cost+.2,j,label,va="center",color=GREEN if label=="selected" else BLUE if full else RED,size=9)
        right.set_xlim(0,38)
        right.set_yticks(range(len(options)))
        right.invert_yaxis()
        bottom,pads=ax[1]
        bottom.set_title("Approved command and encoder   |   gripper",loc="left")
        pads.set_title("Pad force at control boundaries   |   N",loc="left")
        t=d["time"]
        bottom.plot(t,np.rad2deg(d["q"][:,5]),color=BLUE,label="angle (deg)")
        if len(t)>1:
            bottom.step(t[1:],np.rad2deg(d["command"][:,5]),color="#bd7b13",label="applied (deg)")
            for i,k in enumerate(["left","right"]):
                pads.plot(t[1:],d["sensor"][:,i],color=(GREEN,BLUE)[i],label=k)
            for name in ("GRASP","LIFT","TRANSPORT","PLACE","RETURN_HOME"):
                idx=np.where(d["state"]==name)[0]
                if len(idx):
                    bottom.axvline(t[idx[0]],color="#748994",alpha=.35)
                    bottom.text(t[idx[0]],.55,name,fontsize=7,rotation=90,transform=bottom.get_xaxis_transform())
            pads.legend(frameon=False)
        bottom.legend(frameon=False,loc="upper right")
        bottom.set_xlabel("Simulation time (s)")
        pads.set_xlabel("Simulation time (s)    |    use 600 Hz tape to verify peaks")
        fig.canvas.draw_idle()
    def change(event):
        nonlocal group,episode,track,seed
        if event.key in ("left","right"):
            group+=1 if event.key=="right" else -1
        elif event.key=="o":
            track="oracle" if track=="sensor" else "sensor"
        elif event.key in ("up","down"):
            seeds=sorted({int(r["seed"]) for r in read(DATA/job/"queries.csv")})
            seed=seeds[(seeds.index(seed)+(1 if event.key=="up" else -1))%len(seeds)]
            group=0
        elif event.key in ("n","p"):
            trials=[int(r["seed"]) for r in read(DATA/"chain/trials.csv")]
            episode=trials[(trials.index(episode)+(1 if event.key=="n" else -1))%len(trials)]
        else:
            return
        draw()
    fig.canvas.mpl_connect("key_press_event",change)
    draw()
    return fig


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("--job",default="calibrated")
    c.add_argument("--seed",type=int,default=3961000)
    c.add_argument("--episode",type=int,default=3802005)
    c.add_argument("--oracle",action="store_true")
    c.add_argument("--save",action="store_true")
    a=c.parse_args()
    if a.save:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig=plots(a.job,a.seed,"oracle" if a.oracle else "sensor",0,a.episode)
    if a.save:
        fig.savefig(FIG/"candidates.png",dpi=140)
    else:
        plt.show()
