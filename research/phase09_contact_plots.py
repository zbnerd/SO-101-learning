"""Analysis of saved Kaggle CSV metrics. Run with MPLBACKEND=Agg. No simulator or weights."""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/phase09-contact-v1"
OUT=ROOT/"figures/phase09/contact"
METHODS=("oracle","fixed","visual","gentle","centered","opening","adaptive")
LABELS=("Oracle","Fixed","Visual","Gentle","Centered","Opening","Adaptive")
COLORS=["#697d94","#7486ab","#ba5e45","#df9439","#009189","#326ca2","#66499d"]


def read(name):
    with (DATA/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def nums(rows,key):
    return np.array([float(r[key]) for r in rows if r.get(key)])


def save(fig,name):
    for ax in fig.axes:
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(pad=1.8)
    fig.savefig(OUT/(name+".png"),dpi=145,bbox_inches="tight")
    plt.close(fig)


def export(path):
    """Audit immutable Kaggle metrics, collect the video pair and summarize conditional medians."""
    with open(path) as stream:
        logs=list(csv.DictReader(stream))
    samples=read("contact")
    negative=read("empty")
    seed=str(json.loads((DATA/"replay.json").read_text())["seed"])
    groups={}
    for x in logs:
        groups.setdefault((x["seed"],x["method"]),[]).append(x)
    for r in samples:
        seq=groups.get((r["seed"],r["method"]),[])
        assert len(seq)==int(r["frames"])
        if not seq:
            continue
        np.testing.assert_allclose(float(r["peak_n"]),max(nums(seq,"peak_n")))
        if int(r["classified"]):
            last=seq[-3:]
            assert int(r["hit"])==all(int(z["same_cube"]) for z in last)
            assert not int(r["qualified"]) or min(nums(last,"left").min(),nums(last,"right").min())>=.15
        if r["method"]=="gentle" and r["status"]=="finished":
            other=groups[r["seed"],"centered"]
            if len(other)==len(seq):
                np.testing.assert_array_equal(nums(seq,"jaw_cmd"),nums(other,"jaw_cmd"))
    selected=[x for x in logs if x["seed"]==seed and x["method"] in ("visual","adaptive")]
    with (DATA/"sequence.csv").open("w") as f:
        fields="seed method stage frame time gap_mm z left right cube_x cube_y cube_z same_cube".split()
        writer=csv.DictWriter(f,fields,extrasaction="ignore",lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    stats=[]
    for method in METHODS:
        group=[r for r in samples if r["method"]==method]
        closed=[r for r in group if int(r["classified"])]
        neg=[r for r in negative if r["method"]==method]
        row=dict(method=method,total=len(group),empty_controls=len(neg),
                 clear_empty=sum(x["prediction"]=="empty" for x in neg),
                 false_positive=sum(x["prediction"]=="bilateral_candidate" for x in neg),
                 adjudicated=sum((x["prediction"]=="bilateral_candidate")==bool(int(x["hit"]))
                                 for x in closed))
        for key in "started down descended classified hit qualified empty wrong early collision overload".split():
            row[key]=int(nums(group,key).sum())
        for key in "error_mm deg push_mm turn_deg relative_mm before_mm gap_mm peak_n sim_s speed accel jerk".split():
            arr=nums(closed,key)
            for suffix,pct in (("median",50),("p95",95),("max",100)):
                row[key+"_"+suffix]=round(float(np.percentile(arr,pct)),6) if arr.size else ""
        row["median_wall_s"]=round(float(np.median(nums(closed,"pre_s")+nums(closed,"wall_s"))),6) if closed else ""
        stats.append(row)
    with (DATA/"summary.csv").open("w") as f:
        writer=csv.DictWriter(f,list(stats[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)


def geometry():
    fig,ax=plt.subplots(1,3,figsize=(13,3.9))
    rows=read("aperture")
    x=nums(rows,"command")
    ax[0].plot(x,nums(rows,"nominal_mm"),color=COLORS[5],label="FK")
    ax[0].scatter(x[::3],nums(rows,"measured_mm")[::3],s=10,color=COLORS[2],label="1 s")
    ax[0].set(xlabel="Jaw command (rad)",ylabel="Minimum gap (mm)",title="Empty gripper")
    ax[0].legend(frameon=False)
    pads=[r for r in read("pads") if float(r["tilt"])==float(r["yaw"])==0]
    for side in (0,1):
        part=[r for r in pads if int(r["side"])==side]
        ax[1].plot(nums(part,"jaw"),nums(part,"along_mm"),"o-",color=COLORS[2+side*2],
                   label=["Fixed pad","Moving pad"][side])
    ax[1].plot(nums(part,"jaw"),nums(pads,"along_mm").reshape(-1,2).mean(1),"k--",label="Midpoint")
    ax[1].set(title="Fixed arm, TCP initially at 20 mm",xlabel="Jaw angle (rad)",ylabel="Position along closure axis (mm)")
    ax[1].legend(fontsize=8,frameon=False)
    heights=sorted({int(r["z_mm"]) for r in read("ik_levels")})
    grid=np.zeros((3,len(heights)),int)
    for idx,tilt in enumerate((0.,.08,.16)):
        for r in read("ik_levels"):
            if float(r["tilt"])==tilt:
                grid[idx,heights.index(int(r["z_mm"]))]+=int(int(r["contacts"])>0)
    ax[2].imshow(grid,cmap="Oranges",vmin=0,vmax=2.6,aspect="auto")
    for (i,j),value in np.ndenumerate(grid):
        ax[2].text(j,i,str(value),ha="center",va="center",color="white" if value else "#384052")
    ax[2].set_xticks(range(len(heights)),heights)
    ax[2].set_yticks(range(3),["0.00","0.08","0.16"])
    ax[2].set(title="Table collisions / 2 closing axes",xlabel="Commanded height (mm)",ylabel="Pitch (rad)")
    save(fig,"jaw")


def paired(rows):
    fig,axs=plt.subplots(3,1,figsize=(10.5,8.5),sharex=True)
    metrics=("push_mm","peak_n","turn_deg")
    labels=("Peak object shift (mm)","Peak normal load per pad (N)","Peak yaw change (deg)")
    for ax,key,title in zip(axs,metrics,labels):
        for j,m in enumerate(METHODS):
            data=[r for r in rows if r["method"]==m and int(r["classified"])]
            vals=nums(data,key)
            if vals.size:
                ax.scatter(j+np.linspace(-.14,.14,len(vals)),vals,s=19,color=COLORS[j],alpha=.72)
                ax.plot([j-.26,j+.26],[np.median(vals)]*2,color="#142c41",lw=2)
        ax.set_ylabel(title)
        ax.set_ylim(bottom=0)
        if key=="push_mm":
            ax.axhline(2,ls="--",color=COLORS[2],label="2 mm limit")
            ax.legend(frameon=False,loc="upper right")
    axs[0].set_title("Paired test layouts with executed closure  /  lines show medians")
    axs[-1].set_xticks(range(len(LABELS)),LABELS)
    save(fig,"paired")


def example():
    seed=str(json.loads((DATA/"replay.json").read_text())["seed"])
    events=read("sequence")
    fig,axes=plt.subplots(3,2,figsize=(12,8.2),sharex=True)
    for j,m in enumerate(("visual","adaptive")):
        rows=[r for r in events if r["method"]==m and r["seed"]==seed]
        t=nums(rows,"time")
        t=t-t[0]
        for ax in axes[:,j]:
            k=next(i for i,x in enumerate(rows) if x["stage"]=="close")
            ax.axvspan(t[k],t[-1],color="#d8dfe6",alpha=.45)
        axes[0,j].plot(t,nums(rows,"gap_mm"),color=COLORS[5],label="Gap")
        axes[0,j].plot(t,1000*nums(rows,"z"),color=COLORS[0],label="TCP height")
        axes[0,j].legend(frameon=False)
        axes[0,j].set_title(["Visual + fixed closure","Visual + adaptive closure"][j]+f"  /  {seed}")
        axes[1,j].plot(t,nums(rows,"left"),color=COLORS[2],label="Fixed pad")
        axes[1,j].plot(t,nums(rows,"right"),color=COLORS[4],ls="--",label="Moving pad")
        axes[1,j].legend(frameon=False)
        axes[1,j].set_ylim(0,12)
        xyz=np.array([nums(rows,"cube_"+k) for k in "xyz"])
        axes[2,j].plot(t,np.linalg.norm(xyz-xyz[:,:1],axis=0)*1000,color=COLORS[6])
        axes[2,j].axhline(2,ls="--",color=COLORS[2])
        axes[2,j].set_ylim(0,10)
        axes[2,j].set_xlabel("Simulation seconds after first descent sample")
    for a,y in zip(axes[:,0],("Distance (mm)","Pad load (N)","Object shift (mm)")):
        a.set_ylabel(y)
    save(fig,"sequence")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)>1:
        export(sys.argv[1])
    geometry()
    paired(read("contact"))
    example()
