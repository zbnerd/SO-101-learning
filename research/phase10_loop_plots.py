"""Generate comparison panels from audited results only. No model or simulator imports."""
from collections import Counter
import numpy as np
from phase09_pitch_plots import plt, save, TEAL, GRAY, BLUE, ORANGE, PURPLE
from phase10_loop_cpu import OUT, FIG, JOBS, read, load
from phase10_loop_stats import LABELS, flag

COLORS = [GRAY, BLUE, ORANGE, TEAL]
NAMES = ["A  FSM","B  T5","C  YOLO + FSM","D  YOLO + T5"]


def panel(width=12,height=4.3,**kwargs):
    return plt.subplots(1,2,figsize=(width,height),layout="constrained",**kwargs)


def heat(ax, counts, columns, labels, title, top, unit=1):
    array=np.array(counts,dtype=float)
    ax.imshow(array,cmap="Blues",vmin=0,vmax=top,aspect="auto")
    ax.set(xticks=range(len(columns)),xticklabels=columns,yticks=range(len(labels)),yticklabels=labels)
    ax.set_title(title)
    for (i,j),v in np.ndenumerate(array):
        label="—" if not np.isfinite(v) else (f"{v:.0f}%" if unit==100 else str(int(v)))
        ax.text(j,i,label,ha="center",va="center",color="white" if v>.54*top else "#153655",
                weight="semibold",fontsize=10)


def outcomes(report, folder):
    index={(r["group"],r["policy"]):r for r in report["rates"]}
    group=[index["all",k] for k in LABELS]
    n=group[0]["n"]
    fig,(a,b)=panel(width_ratios=[1.1,1])
    for j,r in enumerate(group):
        rate=100*r["rate"]
        a.barh(j,rate,color=COLORS[j],height=.60)
        a.errorbar(rate,j,xerr=[[rate-100*r["lo95"]],[100*r["hi95"]-rate]],fmt="none",capsize=4,color="#18374c")
        a.scatter(100*r["strict_complete"]/n,j,marker="D",s=46,color="white",edgecolors="#18374c",
                  zorder=3,label="Strict" if not j else None)
        a.text(107,j,f'{r["complete"]} / {n}',ha="center",va="center",fontsize=10)
    a.legend(frameon=False,loc="lower right")
    a.set(yticks=range(4),yticklabels=NAMES,xlim=(0,116),xticks=range(0,101,20),ylim=(3.8,-.5),xlabel="Completion (%)")
    a.set_title("Task completion   ·   Wilson 95% intervals")
    heat(b,[[index[g,k]["complete"] for g in JOBS] for k in LABELS],
         ["Nominal","Cube","Bin","Both"],list(LABELS),f"Completed tasks per {n//4} layouts",n//4)
    save(fig,folder/"outcomes")


def pipeline(report,folder):
    series = [("first_bin","Bin accepted"),("select_ok","Target confirmed"),("plan","Approach approved"),
              ("approached","Approached"),("gate","Grasp verified"),("hold","Lift + hold"),
              ("bin_after_lift","Bin rechecked"),("plan_planned","Carry approved"),
              ("transfer","Transport"),("physical","Physical placement"),("verified","Sensor verification"),
              ("withdraw","Retraction"),("home","Home"),("complete","Completed"),("strict_complete","Strict")]
    table={(r["stage"],r["policy"]):r for r in report["stages"] if r["group"]=="all"}
    fig,axes=panel(11,6.2)
    for axis,key,title in zip(axes,("rate","conditional"),("All layouts","Given entry to each check")):
        heat(axis,[[100*v if (v:=table[s,k][key]) is not None else np.nan for k in LABELS] for s,_ in series],
             list(LABELS),[x[1] for x in series],title,100,100)
    save(fig,folder/"pipeline")
    stops=Counter()
    for x in report["failures"]:
        if x["group"]=="all":
            stops[x["code"],x["policy"]]+=x["count"]
    codes=sorted({s for s,k in stops},key=lambda s:-sum(stops[s,k] for k in LABELS))
    pairs=[r for r in report["contrasts"] if r["metric"]=="complete" and r["contrast"] in ("AC","BD")]
    fig,(a,b)=panel(12,max(4.3,.36*len(codes)))
    heat(a,[[stops[s,k] for k in LABELS] for s in codes],list(LABELS),codes,
         "Terminal failures   ·   trials",max(stops.values(),default=1))
    pos=np.arange(len(pairs))
    right=[p["gain"] for p in pairs]
    left=[-p["loss"] for p in pairs]
    b.barh(pos,right,color=TEAL,label="Gained",height=.62)
    b.barh(pos,left,color=ORANGE,label="Lost",height=.62)
    b.axvline(0,color="#253b4c",lw=.7)
    limit=max(max(right),-min(left),1)+1.2
    b.set(xlim=(-limit,limit),ylim=(len(pairs)+.2,-.7),yticks=pos,
          yticklabels=[f'{p["group"]}   {p["contrast"][0]} → {p["contrast"][1]}' for p in pairs],
          xlabel="Changed outcomes (paired scenes)")
    for i,(x,y) in enumerate(zip(left,right)):
        b.text(x-.22,i,str(-x),va="center",ha="right",color=ORANGE)
        b.text(y+.22,i,str(y),va="center",color=TEAL)
    b.legend(frameon=False,ncol=2,loc="lower center")
    b.set_title("Whole-Mix effect on task completion")
    save(fig,folder/"failures")


def geometry(base,report,folder):
    rows=read(base/"cases.csv")
    fig,(a,b)=panel(11,4.5)
    for j,k in enumerate(LABELS):
        vals=sorted(float(r["bin_err_mm"]) for r in rows if r["policy"]==k and r["bin_err_mm"])
        if vals:
            a.step(vals,100*np.arange(1,len(vals)+1)/len(vals),where="post",label=f"{k}   n={len(vals)}",color=COLORS[j])
    a.set(xlabel="3D centre error (mm)",ylabel="Empirical cumulative share (%)",ylim=(0,103))
    a.set_title("First bin estimate accepted by FSM")
    a.legend(frameon=False)
    for i,k in enumerate("BD"):
        found=[r for r in rows if r["policy"]==k and flag(r,"choices_n")]
        for ok,marker,offset,color in ((0,"x",-.13,ORANGE),(1,"o",.13,TEAL)):
            xs=[float(r["search_s"]) for r in found if flag(r,"tamp")==ok]
            b.scatter(xs,np.full(len(xs),i+offset),s=20,alpha=.66,marker=marker,color=color,
                      label=["Rejected","Plan found"][ok] if i==0 else None)
        b.text(.97,.90-.45*i,f'{sum(flag(r,"tamp") for r in found)} / {len(found)} planned',
               transform=b.transAxes,ha="right",va="center")
    b.set(xlabel="T5 search time per query scene (wall s)",yticks=[0,1],yticklabels=["B","D"],ylim=(1.55,-.65))
    b.set_title("Geometric T5 plans   ·   prior to motion")
    b.legend(frameon=False,ncol=2,loc="lower left")
    save(fig,folder/"geometry")
    packets=[x for x in read(base/"rim.csv") if x["first"]=="1" and x["policy"]=="C"]
    # C and D use identical primary images. Count each scene once.
    fig,(a,b)=panel()
    for key,color,name in (("kept",TEAL,"Clear"),("lost",ORANGE,"Depth clear → veto"),
                           ("other",GRAY,"Other veto")):
        points=[p for p in packets if p["mask_sectors"] and
                ("lost" if flag(p,"clear_lost") else "kept" if p["returned"]=="clear" else "other")==key]
        a.scatter([float(p["iou"]) for p in points],[int(p["mask_sectors"]) for p in points],
                  s=32,color=color,label=f"{name} ({len(points)})",alpha=.75)
    a.axhline(30.5,color=PURPLE,ls="--",lw=1)
    a.set(xlabel="Mask IoU",ylabel="Occupied rim sectors out of 32",ylim=(None,33))
    a.set_title("HOME   ·   proposals with a measured rim")
    a.legend(frameon=False,loc="best",fontsize=9)
    times=[x for x in report["timing"] if x["group"]=="all"]
    for j,t in enumerate(times):
        lo,hi=t["total_ms_median"],t["total_ms_p95"]
        b.plot([lo,hi],[j,j],lw=3,color=COLORS[j])
        b.scatter(lo,j,marker="o",s=46,color=COLORS[j],label="Median" if not j else None)
        b.scatter(hi,j,marker="D",s=36,color=COLORS[j],label="P95" if not j else None)
    b.axvline(1000/30,color=PURPLE,ls="--",label="One 30 Hz tick")
    b.set(xlim=(0,None),ylim=(3.9,-.6),yticks=range(4),yticklabels=list(LABELS),xlabel="Wall time per destination observation (ms)")
    b.set_title("Depth capture through geometry check")
    b.legend(frameon=False,ncol=3,loc="lower center",fontsize=9)
    save(fig,folder/"sensing")


def appearance(report,folder):
    fig,(a,b)=panel(11.5,4.3)
    for i,domain in enumerate(("stock","visual_dr")):
        subset=[x for x in report["appearance"] if x["domain"]==domain and x["group"]=="all"]
        pos=np.arange(len(subset))
        axis=(a,b)[i]
        for j,(key,label,color) in enumerate((("hits","IoU ≥ 0.50",BLUE),("depth_clear","Depth clear",GRAY),
                                              ("combined_clear","YOLO + depth clear",ORANGE))):
            bars=axis.bar(pos+.24*(j-1),[100*x[key]/x["n"] for x in subset],width=.22,color=color,label=label)
            axis.bar_label(bars,labels=[str(x[key]) for x in subset],padding=3,fontsize=9)
        axis.set(xticks=pos,xticklabels=[f'{x["visibility"]}\nn={x["n"]}' for x in subset],
                 ylim=(0,115),ylabel="Share of layouts (%)",yticks=range(0,101,20))
        axis.set_title(["Standard HOME","Visual randomization"][i]+
                       f'   ·   absent alarms {subset[0]["false_alarm"]}/{subset[0]["n"]}')
        axis.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=3,frameon=False,fontsize=9)
    save(fig,folder/"appearance")


def plots(dev=False):
    base=OUT/("development" if dev else "analysis")
    folder=FIG/"development" if dev else FIG
    report=load(base/"summary.json")
    assert report["inventory"]["audited"]==report["inventory"]["attempts"]
    outcomes(report,folder)
    pipeline(report,folder)
    geometry(base,report,folder)
    if not dev:
        appearance(report,folder)


if __name__ == "__main__":
    import sys
    plots("--dev" in sys.argv)
