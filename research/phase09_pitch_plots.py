"""Figures from the signed reduced Kaggle results. Never import a controller."""
from collections import Counter
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from phase09_pitch_stats import OUT,load,read,write,JOBS,flag,cause
from phase09_pitch_collect import FIG
from phase09_gates_analysis import plt

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#bdcbd6","axes.titleweight":"bold","text.color":"#133043",
                     "axes.labelcolor":"#133043","axes.titlelocation":"left","axes.titlepad":12,
                     "xtick.color":"#425d70","ytick.color":"#425d70"})
BLUE="#205697"
TEAL="#0d897b"
ORANGE="#d36738"
PURPLE="#854daf"
GRAY="#8498aa"
COLORS=[GRAY,"#c48331",TEAL,"#3e809e",BLUE,"#394573",PURPLE,"#00746b"]
GROUPS=["Baseline range","Cube","Bin","Cube + bin"]


def save(fig,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(path.with_suffix(".png"),dpi=155,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


def plot_rates(base,labels,path):
    table={(x["policy"],x["group"]):x for x in read(base/"summary.csv")}
    overall=[table[k,"all"] for k in labels]
    fig,(ax,b)=plt.subplots(1,2,figsize=(12,4.8),layout="constrained",width_ratios=[1.25,1])
    x=np.arange(len(labels))
    values=np.array([float(r["rate"]) for r in overall])
    low,high=[np.array([float(r[key]) for r in overall]) for key in ("low95","high95")]
    ax.bar(x,100*values,color=COLORS,width=.64)
    ax.errorbar(x,100*values,100*np.vstack([values-low,high-values]),fmt="none",color="#1d3243",capsize=3)
    ax.scatter(x,[100*int(r["strict_complete"])/int(r["n"]) for r in overall],s=40,color="white",
               edgecolors="#1d3243",zorder=3,label="Strict")
    ax.scatter(x,[100*float(r["conditional"]) if r["conditional"] else np.nan for r in overall],
               marker="D",color=ORANGE,s=38,zorder=4,label="Given target approval")
    ax.set(xticks=x,xticklabels=list(labels),ylim=(0,110),ylabel="Completion (%)")
    ax.set_title(f"Paired scenes  /  n = {overall[0]['n']} per arm   ·   95% Wilson")
    ax.legend(frameon=False,ncol=2,loc="upper center",fontsize=9)
    matrix=np.array([[int(table[k,g]["complete"]) for k in labels] for g in JOBS])
    total=int(table[labels[0],JOBS[0]]["n"])
    b.imshow(matrix,vmin=0,vmax=total,cmap="GnBu",aspect="auto")
    for (i,j),v in np.ndenumerate(matrix):
        b.text(j,i,str(v),ha="center",va="center",color="white" if v>.6*total else "#102f46",weight="bold")
    b.set(yticks=np.arange(4),yticklabels=GROUPS,xticks=x,xticklabels=list(labels))
    b.set_title(f"Completed tasks out of {total} per cell")
    save(fig,path/"completion")
    fig,(ax,b)=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for k,color,r in zip(labels,COLORS+["#b34b77","#4678a0"],overall):
        xx=float(r["mean_elapsed"])
        yy=int(r["complete"])
        ax.scatter(xx,yy,color=color,s=90)
        ax.annotate(k,(xx,yy),xytext=(4,5 if labels.index(k)%2 else -14),textcoords="offset points",weight="bold")
    ax.set(xlabel="Mean wall time (s)",ylabel="Completed tasks")
    ax.margins(.18)
    ax.set_title("Cost of lookahead and perception")
    paired=[x for x in read(base/"pairs.csv") if x["group"]=="all" and x["reference"]=="A" and x["metric"]=="complete"]
    idx=np.arange(len(paired))
    b.barh(idx,[-int(x["loss"]) for x in paired],color=ORANGE,label="Lost")
    b.barh(idx,[int(x["gain"]) for x in paired],color=TEAL,label="Gained")
    b.axvline(0,lw=1,color="#354955")
    b.set(yticks=idx,yticklabels=[x["candidate"] for x in paired],xlabel="Matched scenes")
    b.invert_yaxis()
    b.legend(frameon=False,loc="upper right")
    b.set_title("Transitions relative to A")
    save(fig,path/"tradeoffs")


def spatial(rows,labels,path):
    ncols=3 if len(labels)==9 else 4
    nrows=(len(labels)+ncols-1)//ncols
    fig,axes=plt.subplots(nrows,ncols,figsize=(13,3*nrows),layout="constrained",sharex=True,sharey=True)
    for ax in axes.flat[len(labels):]:
        ax.axis("off")
    for k,ax in zip(labels,axes.flat):
        current=[r for r in rows if r["policy"]==k]
        u,v,c=np.array([[float(x["cube_x"])*1000,float(x["cube_y"])*1000,flag(x)] for x in current]).T
        bins=[np.arange(30,311,28),np.arange(-280,281,40)]
        hits=np.histogram2d(u,v,bins=bins,weights=c)[0]
        n=np.histogram2d(u,v,bins=bins)[0]
        im=ax.pcolormesh(*bins,np.ma.masked_where(n==0,100*hits/np.maximum(n,1)).T,vmin=0,vmax=100,cmap="viridis")
        ax.scatter(u,v,c="white",s=4,alpha=.56)
        ax.set_title(f"{k}   {int(c.sum())}/{len(c)}")
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Completed per occupied cell (%)")
    fig.supxlabel("Cube X (mm)   ·   white dots show trials, empty bins have no data")
    fig.supylabel("Cube Y (mm)")
    save(fig,path/"workspace")
    stages=Counter((x["policy"],cause(x)) for x in rows if not flag(x))
    keys=sorted(set(k for p,k in stages),key=lambda n:(-sum(stages[p,n] for p in labels),n))
    mat=np.array([[stages[p,k] for p in labels] for k in keys])
    fig,ax=plt.subplots(figsize=(8,max(3,len(keys)*.38)),layout="constrained")
    ax.imshow(mat,aspect="auto",cmap="Oranges",vmin=0)
    for (i,j),n in np.ndenumerate(mat):
        if n:
            ax.text(j,i,str(n),ha="center",va="center",color="white" if n>.62*mat.max() else "#172d42")
    ax.set(xticks=np.arange(len(labels)),xticklabels=list(labels),yticks=np.arange(len(keys)),yticklabels=keys)
    ax.set_title("First terminal failure per run")
    save(fig,path/"failures")


def plot_angles(rows,path,base):
    # Per-stage solver calls. The second lift profile reuses the endpoint IK.
    live=[r for r in rows if r["forecast"]=="0"]
    if not live:
        return
    fig,axes=plt.subplots(2,2,figsize=(11,7.2),layout="constrained")
    method=[]
    for ax,stage in zip(axes[0],("entry","lift")):
        obs=[r for r in live if r["stage"]==stage]
        sel=[r for r in obs if flag(r,"chosen")]
        if sel:
            x,y,z=np.array([[1000*float(a["radius"]),np.degrees(float(a["azimuth"])),np.degrees(float(a["delta"]))] for a in sel]).T
            im=ax.scatter(x,y,c=z,cmap="viridis",s=72,edgecolors="white",linewidths=.4)
            fig.colorbar(im,ax=ax,label="Added pitch (deg)")
        ax.set(xlabel="Observed radius (mm)",ylabel="Bearing (deg)")
        ax.set_title(f"Selected fallback   /   {stage}   ·   {len(sel)} decisions")
        endpoint=[r for r in obs if r["profile"]!="quintic"]
        for k in sorted({a["method"] for a in endpoint}):
            group=[a for a in endpoint if a["method"]==k]
            method.append(dict(stage=stage,method=k,queries=len(group),found=sum(flag(a,"ik") for a in group),
                     selected=sum(flag(a,"chosen") for a in obs if a["method"]==k),
                     ms=sum(float(a["ms"]) for a in group)))
        if endpoint:
            degrees=np.degrees([float(a["delta"]) for a in endpoint])
            hist=np.arange(0,max(8,degrees.max()+2),2)
            n=np.histogram(degrees,hist)[0]
            m=np.histogram(degrees,hist,weights=[flag(r,"ik") for r in endpoint])[0]
            axes[1,0].plot(hist[:-1][n>0]+1,100*m[n>0]/n[n>0],".-",label=stage)
        accepted=[a for a in obs if a["sigma"]]
        if accepted:
            axes[1,1].scatter([float(a["path_limit"]) for a in accepted],[float(a["sigma"]) for a in accepted],alpha=.65,label=stage)
    write(base/"solver.csv",method)
    for ax in axes[1]:
        if ax.has_data():
            ax.legend(frameon=False)
    axes[1,0].set(xlabel="Added pitch (deg), 2 degree bins",ylabel="Endpoint IK found (%)",ylim=(-3,105))
    axes[1,0].set_title("Pooled probes including shared solves")
    axes[1,1].set(xlabel="Path limit margin (rad)",ylabel="Smallest Jacobian singular value")
    axes[1,1].set_title("Candidates passing the path check")
    save(fig,path/"angles")


def pair(rows,path):
    by={(x["seed"],x["policy"]):x for x in rows}
    wins=[x for x in rows if flag(x) and not flag(by[x["seed"],"A"])]
    if not wins:
        return
    win=max(wins,key=lambda x:(x["group"]=="both",x["policy"]=="H",x["policy"]=="C",flag(x,"strict_complete")))
    seed=win["seed"]
    fig,axes=plt.subplots(3,2,figsize=(11,7),sharex=True,layout="constrained")
    names=["Base","Shoulder","Elbow","Wrist pitch","Wrist roll","Aperture"]
    for k,color in zip(dict.fromkeys(["A","C","G",win["policy"]]),[GRAY,BLUE,ORANGE,TEAL]):
        row=by[seed,k]
        with ZipFile(FIG/row["job"]/"replay.zip") as archive:
            with np.load(BytesIO(archive.read(row["track"]+".npz"))) as d:
                for j,ax in enumerate(axes.flat):
                    ax.plot(d["time"],np.degrees(d["q"][:,j]),color=color,lw=1.4,label=k)
                    ax.scatter(d["time"][-1],np.degrees(d["q"][-1,j]),s=24,color=color)
                    ax.set_title(names[j])
    axes[0,0].legend(ncol=4,frameon=False)
    fig.supxlabel("Simulation time (s)")
    fig.supylabel("Encoder (deg)")
    fig.suptitle(f"Scene {seed}   /   A stopped at {by[seed,'A']['reason']}   ·   {win['policy']} completed")
    save(fig,path/"trajectory")


def sensing():
    root=OUT/"sensing"
    if not (root/"contrasts.csv").is_file():
        return
    fig,axes=plt.subplots(2,2,figsize=(12,7.8),layout="constrained")
    ax,b,c,d=axes.flat
    rows=read(root/"contrasts.csv")
    total=[int(r["plans"]) for r in rows if r["level"]=="all"]
    ax.bar(np.arange(8),total,color=[GRAY]+[BLUE]*5+[TEAL,ORANGE])
    ax.bar_label(ax.containers[0],padding=2)
    ax.set(xticks=np.arange(8),xticklabels=["O"+str(i) for i in range(8)],ylim=(0,110))
    ax.set_title("Plans found out of 110  /  no physical execution")
    gaps=[x for x in read(root/"envelopes.csv") if x["level"]=="2"]
    b.barh([x["method"].upper() for x in gaps],[int(x["blocked"]) for x in gaps],color=[GRAY]+[BLUE]*5)
    b.bar_label(b.containers[0],padding=2)
    b.invert_yaxis()
    b.set(xlim=(0,460))
    b.set_title("L2  /  flagged first-edge pairs out of 400")
    g=read(root/"errors.csv")
    for k,name,color in (("observed_mm","Original",BLUE),("circle_mm","Surface fit",ORANGE)):
        values=np.sort([float(x[k])-float(x["nominal_mm"]) for x in g])
        c.step(values,np.arange(1,len(g)+1)/len(g),label=name,color=color,lw=2)
    c.axvline(0,ls="--",color=GRAY)
    c.legend(frameon=False,loc="lower right")
    c.set(xlabel="Estimated minus registered radius (mm)",ylabel="Cumulative fraction")
    c.set_title("Matched instances  /  n = "+str(len(g)))
    obs=read(root/"detection.csv")
    names=[x["method"] for x in obs]
    y=np.arange(len(obs))
    d.barh(y+.18,[int(x["tp"]) for x in obs],height=.34,color=TEAL,label="Cube detected")
    d.barh(y-.18,[int(x["bin_clear"]) for x in obs],height=.34,color=BLUE,label="Bin clear")
    d.set(yticks=y,yticklabels=names,xlim=(0,120))
    d.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.09))
    d.set_title("Stored final HOME observation  /  n = 120")
    save(fig,FIG/"perception")


def draw():
    sensing()
    for mode in ("development","test"):
        jobs=["development"] if mode=="development" else list(load(OUT/"freeze.json")["jobs"])
        base,path=(OUT/"development",FIG/"development") if mode=="development" else (OUT,FIG)
        if not (base/"summary.csv").exists():
            continue
        labels="ABCDEFGH" if mode=="test" else "ABCDEFGHPL"
        original=[dict(r,job=j) for j in jobs for r in read(OUT/j/"trials.csv") if r["split"]!="regression"]
        angles=[r for j in jobs if (OUT/j/"angles.csv").exists() for r in read(OUT/j/"angles.csv")]
        plot_rates(base,labels,path)
        spatial(original,labels[:8],path)
        plot_angles(angles,path,base)
        pair(original,path)


if __name__=="__main__":
    draw()
