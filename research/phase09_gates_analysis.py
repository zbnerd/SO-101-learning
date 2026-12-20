"""Descriptive diagnostics on archived Kaggle output, no fitting or dispatch."""
from collections import Counter
import numpy as np
from phase09_gates_cpu import OUT,read,write,save
from phase09_gates_collect import FIG
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE="#17669a"
GREEN="#008676"
RED="#bd4929"


def load(path):
    return read(OUT/(path+".csv"))


def plot(path,title,labels,counts,maximum,unit,base=None):
    fig,ax=plt.subplots(figsize=(8.8,max(3.3,1.5+.37*len(labels))),layout="constrained")
    colors=[BLUE if base is None or v==base else GREEN if v>base else RED for v in counts]
    bars=ax.barh(labels,counts,color=colors,height=.62)
    ax.bar_label(bars,padding=4,fmt="%g")
    ax.set_xlim(min(0,1.32*min(counts)),maximum*1.07)
    ax.invert_yaxis()
    ax.set_title(title,loc="left",weight="bold",pad=14)
    ax.set_xlabel(unit)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="x",alpha=.14)
    if base is not None:
        ax.axvline(base,color="#202124",ls="--",lw=1)
    fig.savefig(FIG/(path+".png"),dpi=150)
    plt.close(fig)


def perception():
    FIG.mkdir(parents=True,exist_ok=True)
    a=load("pixels/audit")
    frames=load("pixels/frames")
    obs=load("pixels/objects")
    occ={(r["seed"],r["name"]):float(r["arm_occlusion"]) for r in load("pixels/visibility") if r["frame"]=="2" and r["view"]=="0"}
    assert len(a)==120 and all(x["match"]=="1" for x in a)
    sh=load("shadow/shadow")
    base={x["seed"]:int(x["approve"]) for x in sh if x["case"]=="old" and x["rule"]=="baseline"}
    assert all(base[x["seed"]]==int(x["initial"]=="ready") for x in a)
    rules={r["rule"] for r in sh}
    analysis=[]
    for x in a:
        s=x["seed"]
        f=[r for r in frames if r["seed"]==s and r["frame"]=="2"]
        alerts=[o for o in obs if o["seed"]==s and o["view"]=="0" and o["frame"]=="2" and o["status"]=="occluded"]
        changes=[r["rule"] for r in sh if r["seed"]==s and not base[s] and r["approve"]=="1"]
        analysis.append(dict(seed=s,final=x["original"],rechecked=x["recheck"],orphan_only=x["orphan_only"],
                     flags=x["reject"],blocked_count=len(x["reject"].split("|")) if x["reject"] else 0,
                     halo=len(alerts),flag_without_loss=sum(occ[s,r["truth"]]==0 for r in alerts),
                     cube_fraction=occ[s,"block"],bin_fraction=occ[s,x["shape"]],
                     views=";".join(r["reject"] or "ready" for r in sorted(f,key=lambda r:r["view"])),
                     changes="|".join(changes)))
    write(OUT/"attribution.csv",analysis)
    rejects=[x for x in analysis if x["final"]=="target_scene"]
    causes=Counter(k for r in rejects for k in r["flags"].split("|"))
    result=dict(n=len(rejects),alerts=sum(r["halo"] for r in rejects),
                false_halo=sum(r["flag_without_loss"] for r in rejects),
                orphan_only=sum(int(r["orphan_only"]) for r in rejects),flags=causes,
                isolated=sum(x["blocked_count"]==1 for x in rejects))
    save(OUT/"attribution.json",result)
    plot("pixels","Initial target checks in the 23 final scene refusals",*zip(*causes.most_common()),23,
         "Layouts with the flag (overlap allowed)")
    summary=[]
    for k in sorted(rules):
        valid=[x for x in sh if x["case"]=="old" and x["rule"]==k]
        alerts=[x for x in sh if x["case"]!="old" and x["rule"]==k and x["approve"]=="1"]
        plus=[r["seed"] for r in valid if not base[r["seed"]] and r["approve"]=="1"]
        summary.append(dict(rule=k,accepted=sum(int(x["approve"]) for x in valid),gain=len(plus),
                            added_over_final=sum(x["seed"] in plus and not int(x["allow"]) for x in a),
                            lost=sum(base[r["seed"]] and r["approve"]=="0" for r in valid),
                            adverse=len(alerts),extrinsic=sum(x["case"]=="extrinsic" for x in alerts),
                            obstacle=sum(x["case"]=="obstacle" for x in alerts)))
    write(OUT/"shadow_rates.csv",summary)
    interest=["baseline","orphan_off","one_pixel","p60","p70","p80","p90","no_halo","n1","rim80","no_front","no_count"]
    plot("shadow","Single-rule counterfactuals before review",interest,
         [next(r["accepted"] for r in summary if r["rule"]==k) for k in interest],120,"First-pass approvals out of 120",57)
    print(result)


def vision():
    scores=load("vision/scores")
    raw=load("vision/matches")
    totals=[]
    occluded=[]
    for k in ("A","B","Bt","C","D"):
        vals=[r for r in scores if r["method"]==k]
        rows=[r for r in raw if r["method"]==k]
        xy=np.array([float(r["error_mm"]) for r in rows if r["error_mm"]])
        total=lambda key:sum(int(r[key]) for r in vals)
        tp,fp,fn=(total(n) for n in ("tp","fp","fn"))
        totals.append(dict(method=k,tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/240,
             f1=2*tp/max(1,2*tp+fp+fn),map50=np.mean([float(x["ap50"]) for x in vals]),
             map5095=np.mean([float(x["ap50_95"]) for x in vals]),xyz_n=len(xy),
             rmse_mm=np.sqrt(np.mean(xy**2)),p95_mm=np.percentile(xy,95),
             mask_iou=np.mean([float(x["mask_iou"]) for x in rows if x["hit"]=="1"]),
             unknown=sum(int(r["false_object"]) for r in rows if r["unknown"]),
             ms=np.mean([float(x["ms"]) for x in rows if x["ms"] and not x["unknown"]])))
        for lo,hi in ((-1,0),(0,.25),(.25,1)):
            group=[x for x in rows if x["truth"] and lo<float(x["occ"])<=hi]
            occluded.append(dict(method=k,lo=lo,hi=hi,n=len(group),hits=sum(int(x["hit"]) for x in group)))
    write(OUT/"methods.csv",totals)
    write(OUT/"occlusion.csv",occluded)
    plot("vision","Matched visible boxes at IoU 0.50",["Depth","Grid","Transferred grid","COCO masks + Depth","Grid AND Depth"],
         [r["tp"] for r in totals],240,"True positive instances out of 240")
    print([(r["method"],r["tp"],round(r["rmse_mm"],2),r["unknown"]) for r in totals])


def paths():
    trial=load("paths/trials")
    x=[r for r in trial if r["expected"]=="approach_initial_interference"]
    plans=load("paths/plans")
    geometry=load("paths/geometry")
    entry=load("entry/entry")
    data={}
    for k in dict.fromkeys((r["pitch"],r["dz"],r["theta"],r["restart"]) for r in entry):
        items=[r for r in entry if (r["pitch"],r["dz"],r["theta"],r["restart"])==k]
        data[" / ".join(k)]=sum(int(r["ok"]) for r in items)
    plot("entry","68 mm entry preview, before any dispatch",list(data),list(data.values()),5,
         "Passed out of 5. Labels show pitch, height offset, yaw offset and restart.")
    only=[x for x in plans if x["method"]=="B" and x["offset"]=="0" and x["rise"]=="0"]
    counts=Counter((p["first_link"]+" / "+p["first_obstacle"]) for p in only)
    plot("paths","First envelope veto on raised transport",list(counts),list(counts.values()),9,"Layouts out of 9")
    summary=dict(approach_recoveries=sum(int(r["approved"]) for r in x),n=len(x),
       planning=Counter(r["status"] for r in plans),first=counts,entry=data,
       initial=sum(int(r["start_valid"])==0 for r in only),goal=sum(int(r["goal_valid"])==0 for r in only),
       zero_geom_distances=sum(float(r["min_geom_mm"])==0 for r in geometry if r["method"]=="geom"))
    save(OUT/"paths_summary.json",summary)
    print(summary)


if __name__=="__main__":
    perception()
    vision()
    paths()
