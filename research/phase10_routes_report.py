"""Charts and secondary costs for the measured phase 10k planning records."""
from collections import Counter
from statistics import median
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from phase10_routes_archive import OUT, FIG, write, read

COLORS = ["#23558a","#ca632f","#117c79","#8f4e8b"]
LABEL = {"A":"Direct","B":"Raised","C":"Lateral","D":"RRT-Connect 64","R192":"RRT-Connect 192",
         "cartesian":"Cartesian","rrt":"RRT","star":"RRT*","informed":"Informed pruning",
         "prm":"PRM","smooth":"Smoothing","noise":"Perturbation"}


def terms(row):
    if int(row["planned"]) != 1 or row["landing"]!="clear":
        return None
    scales = dict(path_m=1.,frames=900,joint_rad=15.,v=2.01,a=6.1,jerk=80.,plan_ms=1000.)
    out = {k:float(np.clip(float(row[k])/cap,0,1)) for k,cap in scales.items()}
    out["clearance"] = 1.-float(np.clip(float(row["clear_mm"])/20,0,1))
    return out


def costs():
    rows, ranked = [], []
    paths = read(OUT/"paths.csv")
    for p in paths:
        values = terms(p)
        if values is None:
            continue
        row = dict(track=p["track"],method=p["method"])
        for drop in ["all",*values]:
            row[drop] = np.mean([cost for name,cost in values.items() if name!=drop])
        rows.append(row)
    write(OUT/"costs.csv",rows)
    for seed in sorted(set(r["track"] for r in rows)):
        allowed = [r for r in rows if r["track"]==seed]
        ranked.append(dict(track=seed,**{k:min(allowed,key=lambda x:x[k])["method"]
                      for k in rows[0] if k not in ("track","method")}))
    write(OUT/"choices.csv",ranked)
    print("Feasible",len(ranked),"cost winners",Counter(x["all"] for x in ranked),
          "changes", {k:sum(x[k]!=x["all"] for x in ranked)
                      for k in rows[0] if k not in ("track","method","all")})


def plot_methods():
    rows = read(OUT/"methods.csv")
    fig,(a,b) = plt.subplots(1,2,figsize=(10.5,5.7),sharey=True,layout="constrained")
    y = np.arange(len(rows))
    a.barh(y,[int(r["planned"]) for r in rows],height=.64,color="#b2d0eb",label="Transport passes")
    a.barh(y,[int(r["landing"]) for r in rows],height=.36,color=COLORS[0],label="Also passes placement preview")
    a.set_yticks(y,[LABEL[r["method"]] for r in rows])
    a.invert_yaxis()
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.11),frameon=False)
    a.set_xlabel("Plans")
    t = [float(r["median_ms"]) for r in rows]
    b.barh(y,t,height=.58,color=COLORS[2])
    for j,c in enumerate(t):
        b.text(c+max(t)*.012,j,f"{c:.0f}",va="center",fontsize=9)
    b.set_xlim(0,max(t)*1.14)
    b.set_xlabel("Median planner time (ms)")
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.xaxis.grid(alpha=.25)
    fig.suptitle(f"Transport proposals from {rows[0]['n']} held states · planning only",fontweight="bold")
    fig.savefig(FIG/"planning.png",dpi=160)
    plt.close(fig)


def plot_paths():
    rows = read(OUT/"points.csv")
    track = "old_square_bin_3304003_E"
    tracks = [r for r in rows if r["track"]==track]
    methods = ("A","B","C","D")
    fig,(a,b) = plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
    for i,m in enumerate(methods):
        p = [r for r in tracks if r["method"]==m]
        if not p:
            print("No trajectory",m)
            continue
        x,y,z = [1000*np.array([float(r[k]) for r in p]) for k in ("x","y","z")]
        line = dict(lw=2.1,color=COLORS[i],label=LABEL[m],ls=("-","-","--",":")[i])
        a.plot(x,y,**line)
        b.plot(np.arange(len(p))/30,z,**line)
        a.scatter(x[0],y[0],color=COLORS[i],s=18)
    a.set(xlabel="TCP X (mm)",ylabel="TCP Y (mm)",title="Top view")
    b.set(xlabel="Time since transport start (s)",ylabel="TCP Z (mm)",title="Height profile")
    a.legend(frameon=False,fontsize=8)
    for ax in (a,b):
        ax.grid(alpha=.23)
    fig.suptitle("3304003 · Transport proposals, including rejected paths",fontweight="bold")
    fig.savefig(FIG/"proposals.png",dpi=160)
    plt.close(fig)


def plot_clearance():
    walls = read(OUT/"walls.csv")
    fig,axes = plt.subplots(2,2,figsize=(10.1,6.3),sharex=True,sharey=True,layout="constrained")
    for ax,(s,seed) in zip(axes.ravel(),((s,seed) for seed in (3630003,3304003) for s in ("round","square"))):
        key = f"{'dev' if seed>3600000 else 'old'}_{s}_bin_{seed}_E"
        rows = [r for r in walls if r["track"]==key]
        if not rows:
            ax.set_title(f"{seed} · {s} · no preview")
            continue
        t = [float(r["sim_s"]) for r in rows]
        for part,col in zip(("gripper","wrist","arm"),COLORS):
            if part+"_mm" in rows[0]:
                y = np.array([float(r[part+"_mm"]) for r in rows])
                ax.plot(t,np.where(y==0,np.nan,y),lw=1.3,marker=".",ms=3,label=part,color=col)
                ax.scatter(np.asarray(t)[y==0],y[y==0],s=6,c=col,alpha=.35)
        first = next((x for x in rows if x["status"]!="clear"),None)
        if first:
            ax.axvline(float(first["sim_s"]),ls="--",lw=1,color="#272742")
        ax.grid(alpha=.23)
        ax.set_title(f"{seed} · {s}")
    for ax in axes[:,0]:
        ax.set_ylabel("Distance query (mm)")
    for ax in axes[-1,:]:
        ax.set_xlabel("Hypothetical descent (s)")
    lines,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(lines+[Line2D([],[],ls="--",color="#272742"), Line2D([],[],ls="",marker=".",color="grey")],
               labels+["first veto","ambiguous zero returns at baseline"],ncols=5,
               frameon=False,loc="outside lower center")
    fig.suptitle("Geometry queries on a copy · raised route B · no physical descent",fontweight="bold")
    fig.savefig(FIG/"clearance.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False})
    costs()
    plot_methods()
    plot_paths()
    plot_clearance()
