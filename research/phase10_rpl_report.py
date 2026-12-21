"""Summarize immutable CPU exports. No controller or training parameters are chosen here."""
from collections import Counter
import numpy as np
from phase10_rpl_notebook import OUT,FIG,save,load
from phase09_gates_cpu import read,write
from phase09_pitch_plots import plt,save as plot,TEAL,GRAY,BLUE,ORANGE


def depth():
    rows=read(OUT/"depth/depth.csv")
    assert len(rows)==432 and len({r["uid"] for r in rows})==144
    out=[]
    for key in ("block","round_bin","square_bin"):
        for off in ("all","0.0","-0.085","0.085"):
            items=[r for r in rows if r["label"]==key and (off=="all" or r["offset"]==off)]
            gt,pred,tp=(sum(int(r[k]) for r in items) for k in ("present","predicted","tp"))
            matched=[r for r in items if int(r["tp"])]
            out.append(dict(label=key,view=off,n=len(items),gt=gt,predictions=pred,tp=tp,
                            precision=tp/max(pred,1),recall=tp/max(gt,1),f1=2*tp/max(1,gt+pred),
                            iou=np.mean([float(r["iou"]) for r in matched]),
                            xyz_rmse_mm=np.sqrt(np.mean([float(r["xyz_mm"])**2 for r in matched]))))
    write(OUT/"depth_summary.csv",out)
    subset={r["uid"]:r for r in rows if r["label"]=="block"}
    hits={r["uid"] for r in rows if r["label"]!="block" and int(r["tp"])}
    times=np.array([float(r["class_ms"])+float(r["bin_ms"]) for r in subset.values()])
    clear={i for i,r in subset.items() if r["status"]=="clear" and r["destination"]==r["shape"]}
    return dict(detected=len(hits),clear=len(clear),both=len(clear&hits),status=Counter(x["status"] for x in subset.values()),
                mean_ms=times.mean(),median_ms=np.median(times),p95_ms=np.percentile(times,95))


def demonstrations():
    rows=[row for name in ("episodes","bridge") for row in read(OUT/name/"trials.csv")]
    out=[]
    for group in ("narrow","cube","bin","both","bridge"):
        for policy in "AG":
            b=[r for r in rows if r["group"]==group and r["policy"]==policy]
            out.append(dict(group=group,policy=policy,n=len(b),no_motion=sum(not int(x["steps"]) for x in b),
                **{k:sum(int(x[k] or 0) for x in b) for k in ("select_ok","plan","hold","complete","strict_complete",
                     "steps","wrong","collision","unexpected","drop","recontact","recontacts")},
                mean_elapsed=np.mean([float(x["elapsed"]) for x in b])))
    write(OUT/"paired.csv",out)
    pair={r["seed"]:{v["policy"]:v for v in rows if v["seed"]==r["seed"]} for r in rows}
    assert len(pair)==40 and len(rows)==80
    for a in pair.values():
        assert a["A"]["initial"]==a["G"]["initial"] and a["A"]["split"]==a["G"]["split"]
    profile=Counter(a["A"]["complete"]+a["G"]["complete"] for a in pair.values())
    sizes=[int(b["size"]) for name in ("episodes","bridge") for b in read(OUT/name/"receipts.csv")]
    return dict(profile=profile,physics=sum(int(r["steps"]) for r in rows),storage=sum(sizes),
        completed=sum(int(r["complete"]) for r in rows),strict=sum(int(r["strict_complete"]) for r in rows),
        failures=Counter(r["reason"] for r in rows if not int(r["complete"])),
        expert_scenes=Counter(r["split"] for r in pair.values() for r in [r["G"] if int(r["G"]["strict_complete"]) else r["A"]] if int(r["strict_complete"])))


def fusion():
    rows=read(OUT/"fusion/fusion.csv")
    assert len(rows)==384 and not any(int(x["issued"]) for x in rows)
    output=[]
    for item in ("block","bin"):
        matched={}
        for mode in ("central","minus","plus","median"):
            data=[r for r in rows if (r["label"]=="block")== (item=="block") and r["mode"]==mode]
            assert len(data)==48
            matched[mode]={r["scene"]:r for r in data if int(r["matched_class"])}
        paired=matched["central"].keys()&matched["median"].keys()
        for mode,d in matched.items():
            xy=np.asarray([float(r["xy_mm"]) for r in d.values()])
            dz=np.asarray([float(r["z_to_origin_mm"]) for r in d.values()])
            output.append(dict(item=item,mode=mode,n=48,matched=len(d),xy_rmse_mm=np.sqrt(np.mean(xy**2)),
                z_to_origin_mean_mm=dz.mean(),paired=len(paired) if mode in ("central","median") else None,
                paired_rmse_mm=np.sqrt(np.mean([float(d[i]["xy_mm"])**2 for i in sorted(paired)]))
                        if mode in ("central","median") else None))
    write(OUT/"fusion_summary.csv",output)


def graphics():
    prior=load(OUT/"baseline.json")
    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,3.6),layout="constrained")
    names=["Nominal","Cube","Bin","Both"]
    for d,c,label in zip(prior["stages"],[BLUE,TEAL,ORANGE,GRAY],names):
        a.plot(range(5),[d[k] for k in ("first_bin","select_ok","plan","hold","complete")],marker="o",color=c,label=label)
    a.set(xticks=range(5),xticklabels=["Bin","Confirm","Plan","Hold","Home"],ylim=(-1,33),ylabel="Scenes out of 30")
    a.set_title("9y G   |   Where attempts stopped")
    a.legend(ncol=2,loc="center right",frameon=False)
    for j,(k,v) in enumerate(prior["causes"].items()):
        b.barh(j,v,color=[ORANGE,TEAL,BLUE][j])
        b.text(v+.2,j,f"{v} scenes",va="center")
    b.set(yticks=range(3),yticklabels=list(prior["causes"]),xlim=(0,18),xlabel="First six candidates agreed within each scene")
    b.invert_yaxis()
    b.set_title("21 pre-grasp route refusals")
    plot(fig,FIG/"baseline")
    rows=read(OUT/"paired.csv")
    stats=read(OUT/"depth_summary.csv")
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,3.7),layout="constrained")
    for i,k in enumerate("AG"):
        group=[r for r in rows if r["policy"]==k]
        bars=a.bar(np.arange(5)+(i-.5)*.38,[int(r["complete"])/int(r["n"]) for r in group],
                   width=.37,color=[GRAY,TEAL][i],label=["Classical","9y G"][i])
        a.bar_label(bars,labels=[r["complete"]+"/"+r["n"] for r in group],fontsize=8,padding=2)
    a.set(xticks=range(5),xticklabels=names+["Local shift"],yticks=np.arange(0,1.01,.2),ylim=(0,1.27),ylabel="Completion rate")
    a.set_title("40 new training / validation scenes")
    a.legend(ncol=2,frameon=False,loc="upper right")
    for j,k in enumerate(("precision","recall","f1")):
        b.bar(np.arange(3)+(j-1)*.23,[float(r[k]) for r in stats if r["view"]=="all"],
              width=.22,label=k,color=[BLUE,TEAL,GRAY][j])
    b.set(xticks=range(3),xticklabels=["Cube","Round bin","Square bin"],yticks=np.arange(0,1.01,.2),ylim=(0,1.23),ylabel="Score at mask IoU 0.50")
    b.legend(ncol=3,frameon=False)
    b.set_title("Depth classifier   |   144 validation views")
    plot(fig,FIG/"pilot")


if __name__=="__main__":
    result=dict(demonstrations=demonstrations(),depth=depth())
    print(result)
    save(OUT/"summary.json",result)
    fusion()
    graphics()
