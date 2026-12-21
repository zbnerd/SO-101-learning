"""Check saved GPU lineage and summarize paired RGB-only validation, using reduced metrics."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import sys
import numpy as np
from phase09_adapt_archive import source
from phase09_gates_cpu import read,write
from phase09_pitch_plots import plt,save as plot,BLUE,TEAL,ORANGE
from phase10_rpl_generalize import interval,pair
from phase10_rpl_notebook import OUT,FIG,digest,save,load
from phase10_full_saved import verify

ROOT=OUT/"full-continue-v2"
PARENT=OUT/"full-real-v2"
DOMAINS=("real","stock","randomized")
MODELS=("B","E","Full")


def collect(work):
    raw=work/"full-continue2out"/"rpl_full_real"
    info=verify("full-continue",raw)
    expected=load(OUT/"full-continue/run.json")
    meta,cells=source(work/"full-continue2src")
    assert meta["id"]==expected["id"] and meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    assert meta["machine_shape"]=="NvidiaTeslaT4" and meta["model_sources"]==expected["models"]
    assert sha256(json.dumps(cells).encode()).hexdigest()==expected["source"]
    assert sorted(i.split("/")[1] for i in meta["kernel_sources"])==sorted(i.split("/")[1] for i in expected["inputs"])
    names=(raw/"files.txt").read_text().splitlines()
    assert len(names)==len(set(names))==590
    assert digest(raw/"inventory.json")==digest(PARENT/"inventory.json")
    assert (raw/"history.jsonl").read_bytes().startswith((PARENT/"history.jsonl").read_bytes())
    assert info["signature"]==load(PARENT/"progress.json")["signature"]
    ROOT.mkdir(exist_ok=True)
    files=("history.jsonl","progress.json","precision.jsonl","recovery.json","files.txt")
    for name in files:
        target=ROOT/name
        if not target.exists():
            copyfile(raw/name,target)
        assert digest(target)==digest(raw/name)
    save(ROOT/"run.json",dict(expected,version=2,source_equal_to_v1=True,count=len(names),
                               collected={k:digest(raw/k) for k in files},
                               parent="full-real-v2",parent_inventory=digest(raw/"inventory.json"),
                               completed=True,checkpoints=info["checkpoints"]))


def history():
    meta=load(ROOT/"run.json")
    assert digest(PARENT/"inventory.json")==meta["parent_inventory"]
    for k,h in meta["collected"].items():
        assert digest(ROOT/k)==h
    p=load(ROOT/"progress.json")
    audit=load(OUT/"full-continue-receipt-v2/full_receipt.json")
    assert audit["verified"] and not audit["optimizer_steps"]
    assert audit["sha256"]["best.pt"]==audit["sha256"]["final.pt"]
    hist=[json.loads(x) for x in (ROOT/"history.jsonl").read_text().splitlines()]
    retries=[json.loads(x) for x in (ROOT/"precision.jsonl").read_text().splitlines()]
    assert p==hist[-1] and p["completed"] and len(hist)==meta["checkpoints"]
    assert p["fp32_retries"]==len(retries)
    assert all(e["action"]=="retry_same_batch_fp32" for e in retries)
    steps=[e["step"] for e in retries]
    assert set(steps)<={r["step"] for r in hist}
    cursors=[(r["step"],r["val_step"]) for r in hist]
    assert sorted(set(cursors))==cursors
    assert [tuple(r["cursor"]) for r in audit["slots"]]==cursors[-2:]
    rows=[]
    for r in hist:
        n=r["images"]
        v=r["validation"]
        assert r["signature"]==p["signature"] and n==min(r["step"]*16,p["train"])
        assert v["images"]==min(r["val_step"]*16,p["val_n"])
        assert not v["images"] or r["step"]==p["steps"]
        assert r["rank_samples"]==[(n+1)//2,n//2]
        assert r.get("fp32_retries",0)==sum(t<=r["step"] for t in steps)
        rows.append(dict(step=r["step"],train=n,episodes=r["episodes"],lr=r["lr"],
                         train_mean=r["mean"] if n else "",train_last=r["loss"] if n and not v["images"] else "",
                         retry=int(r["step"] in steps and not v["images"]),validation=v["images"],
                         validation_loss=v["loss"] if v["images"] else "",
                         weak_hit50=v["hit50"] if v["images"] else "",weak_iou=v["mean_iou"] if v["images"] else ""))
    write(ROOT/"curve.csv",rows)
    train=[r for r in rows if r["train"] and not r["validation"]]
    val=[r for r in rows if r["validation"]]
    fig,(a,b)=plt.subplots(1,2,figsize=(11,3.7),layout="constrained")
    a.plot([r["step"] for r in train],[r["train_mean"] for r in train],color=BLUE,lw=2)
    a.axvline(16200,color="#8393a2",ls="--",label="Restored 16,200")
    a.scatter(steps,[r["train_mean"] for r in train if r["retry"]],s=36,color=ORANGE,label="FP32 retry",zorder=4)
    a.set(title="One epoch   /   cumulative training loss",xlabel="Optimizer step",ylabel="Mean loss")
    a.legend(frameon=False)
    b.plot([r["validation"] for r in val],[r["weak_iou"] for r in val],color=TEAL,marker=".",lw=2)
    b.set(title="Fixed final model   /   agreement with teachers",xlabel="Validation images scored",ylabel="Cumulative mask IoU")
    plot(fig,FIG/"full_finish")
    print("Hit50",round(p["validation"]["hit50"]*p["val_n"]),p["val_n"])


def scores(rows):
    reference={}
    stats=[]
    flags={}
    for tag in MODELS:
        cohort=[x for x in rows if x["stage"]==tag]
        index={x["uid"]:tuple(x[k] for k in ("domain","group","shape","present","mask_px")) for x in cohort}
        if len(index)!=1024 or len(cohort)!=1024 or (reference and reference!=index):
            raise ValueError("Unmatched scored masks")
        reference=index
        for x in cohort:
            present=int(x["present"])
            detected=int(x["detections"])>0
            if (present not in (0,1) or present!=(int(x["mask_px"])>0)
                    or detected!=(float(x["confidence"])>=.25)
                    or not 0<=float(x["top_iou"])<=1
                    or int(x["hit"])!=(present and detected and float(x["top_iou"])>=.5)
                    or int(x["false_alarm"])!=(not present and detected)):
                raise ValueError("Inconsistent score")
        for domain in DOMAINS:
            subset=[x for x in cohort if x["domain"]==domain]
            pos=[x for x in subset if int(x["present"])]
            neg=[x for x in subset if not int(x["present"])]
            if domain=="real":
                assert len(pos)==64 and not neg
            else:
                assert len(pos)==len(neg)==240
                assert Counter((x["group"],x["shape"]) for x in pos)==Counter(
                    {(g,s):30 for g in ("narrow","cube","bin","both") for s in ("round_bin","square_bin")})
                assert {x["uid"][:-1]+"0" for x in pos}=={x["uid"] for x in neg}
            for col,pool in (("hit",pos),("false_alarm",neg)):
                if not pool:
                    continue
                values={x["uid"]:int(x[col]) for x in pool}
                flags[tag,domain,col]=values
                k,n=sum(values.values()),len(pool)
                lo,hi=interval(k,n)
                stats.append(dict(model=tag,domain=domain,metric=col,count=k,n=n,rate=k/n,
                               low95=lo,high95=hi,mean_iou=float(np.mean([float(x["top_iou"]) for x in pool]))
                               if col=="hit" else ""))
    comparisons=[]
    for (tag,d,c),values in flags.items():
        if tag=="Full":
            for ref in ("B","E"):
                diff=pair(flags[ref,d,c],values)
                comparisons.append(dict(baseline=ref,model=tag,domain=d,metric=c,**diff))
    return stats,comparisons


def compare():
    folder=OUT/"full-shift"
    detail=load(folder/"shift.json")
    assert detail["commands"]==detail["optimizer_steps"]==0
    assert detail["config"]["sha256"]["Full"]==load(OUT/"full-continue-receipt-v2/full_receipt.json")["sha256"]["final.pt"]
    for name,h in load(folder/"run.json")["collected"].items():
        assert digest(folder/name)==h
    rows=read(folder/"shift.csv")
    assert len(rows)==3072
    stats,diffs=scores(rows)
    for r in stats:
        m=detail["metrics"][r["model"]]["domains"][r["domain"]]
        assert m["top1_hits" if r["metric"]=="hit" else "false_alerts"]==r["count"]
    write(folder/"summary.csv",stats)
    write(folder/"pairs.csv",diffs)
    localization=[]
    for r in stats:
        sub=[x for x in rows if x["domain"]==r["domain"] and x["stage"]==r["model"]
             and int(x["present"])==(r["metric"]=="hit")]
        conf=np.array([float(x["confidence"]) for x in sub])
        localization.append(dict(model=r["model"],domain=r["domain"],present=int(r["metric"]=="hit"),
                            n=len(sub),detected=int((conf>=.25).sum()),median_retained_score=float(np.median(conf)),
                            at_least_080=int((conf>=.80).sum()),
                            best_top_iou=max(float(x["top_iou"]) for x in sub) if r["metric"]=="hit" else ""))
    write(folder/"localization.csv",localization)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for ax,metric,title in zip(axes,("hit","false_alarm"),("Top mask IoU ≥ 0.50   /   higher is better",
                                                              "Alerts on absent bins   /   lower is better")):
        domains=DOMAINS if metric=="hit" else DOMAINS[1:]
        for i,(tag,color) in enumerate(zip(MODELS,(BLUE,ORANGE,TEAL))):
            group=[r for r in stats if r["model"]==tag and r["metric"]==metric]
            x=np.arange(len(domains))+(i-1)*.26
            y=np.array([100*r["rate"] for r in group])
            ax.bar(x,y,.24,color=color,label=tag)
            for a,v in zip(x,y):
                ax.text(a,v+2,f"{v:.1f}",ha="center",fontsize=9)
        ax.set(xticks=np.arange(len(domains)),xticklabels=["Real proxy"]*(metric=="hit")+["MuJoCo","Randomized"],
               ylabel="Images (%)",title=title,ylim=(0,113))
    axes[1].legend(frameon=False,loc="center left")
    plot(fig,FIG/"full_shift")


def twins():
    folder=OUT/"full-twins"
    assert digest(folder/"twins.csv")==load(folder/"run.json")["collected"]["twins.csv"]
    rows=read(folder/"twins.csv")
    reference={x["uid"]:x for x in read(OUT/"full-shift/shift.csv")
               if x["stage"]=="Full" and x["domain"]!="real" and int(x["present"])}
    assert len(rows)==len(reference)==480 and {x["uid"] for x in rows}==reference.keys()
    results=[]
    for d in ("stock","randomized"):
        group=[x for x in rows if x["domain"]==d]
        assert len(group)==240
        for r in group:
            ref=reference[r["uid"]]
            assert ref["domain"]==d and int(r["mask_px"])==int(ref["mask_px"])
            assert abs(float(r["iou"])-float(ref["top_iou"]))<1.e-5
            assert 0<=float(r["iou"])<=float(r["max_iou"])<=float(r["max_iou_001"])<=1
        common=[r for r in group if int(r["both"])]
        results.append(dict(domain=d,n=len(group),both_masks=len(common),
                       twin_overlap50=sum(float(r["twin_iou"])>=.5 for r in common),
                       median_twin_iou=np.median([float(r["twin_iou"]) for r in common]),
                       median_center_shift_px=np.median([float(r["center_px"]) for r in common]),
                       top_hit=sum(float(r["iou"])>=.5 for r in group),
                       any_hit=sum(float(r["max_iou"])>=.5 for r in group),
                       any_hit_001=sum(float(r["max_iou_001"])>=.5 for r in group)))
    write(folder/"summary.csv",results)
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    for d,color in (("stock",BLUE),("randomized",ORANGE)):
        group=[x for x in rows if x["domain"]==d]
        paired=[x for x in group if int(x["both"])]
        a.scatter([float(r["iou"]) for r in paired],[float(r["twin_iou"]) for r in paired],
                  alpha=.65,s=18,color=color,label=f"{d}  n={len(paired)}")
        values=np.sort([float(r["max_iou_001"]) for r in group])
        b.step(values,np.arange(1,241)/240,where="post",color=color,lw=2,label=d)
    a.set(xlim=(-.025,.62),ylim=(-.05,1.05),xlabel="Predicted vs. true bin mask IoU",
          ylabel="Predictions with vs. without bin, IoU",title="Conditional on two nonempty predictions")
    a.axhline(.5,color="gray",ls=":",lw=1)
    b.set(xlim=(-.025,.62),ylim=(-.05,1.05),xlabel="Best IoU among retained proposals",
          ylabel="Cumulative fraction",title="Score ≥ 0.01   /   all 240 positive scenes per set")
    for ax in (a,b):
        ax.axvline(.5,color="gray",ls="--",lw=1.2)
        ax.legend(frameon=True,facecolor="white",edgecolor="none",framealpha=.96,loc="lower right")
    plot(fig,FIG/"full_twins")
    print(results)


if __name__=="__main__":
    if len(sys.argv)>1:
        collect(Path(sys.argv[1]))
    history()
    if (OUT/"full-shift/run.json").is_file():
        compare()
    if (OUT/"full-twins/run.json").is_file():
        twins()
