"""Post-hoc checks for 9v/w and 9x. Reads reduced CSV only. No controller or solver."""
from collections import Counter, defaultdict
import numpy as np
from phase09_pitch_cpu import ROOT, OUT as PITCH, read, load, write, save
from phase09_pitch_xcpu import OUT
from phase09_pitch_collect import audit_proof
from phase09_pitch_stats import flag, pool_rows, matched
from phase09_pitch_plots import plt
from phase09_pitch_plots import save as plot, TEAL, BLUE, ORANGE

FIG=ROOT/"figures/phase09"


def draws(delta):
    """Resample whole scenes within the four position groups and two destination shapes."""
    rng=np.random.default_rng(803)
    assert len(delta)==8 and all(len(v)==15 for v in delta.values())
    means=sum(rng.choice(np.asarray(z),(10000,len(z))).mean(1) for z in delta.values())/len(delta)
    return np.percentile(means,[2.5,97.5])


def effects(rows,labels):
    pool=pool_rows(rows,labels)
    output=[]
    for a,b in ["AC","AG","AH","AE","AI","AJ","AK","AL","HI","IJ","JK","KL"]:
        if not set((a,b))<=set(labels):
            continue
        for metric in ("complete","strict_complete","select_ok","plan","hold","transfer","elapsed"):
            d=defaultdict(list)
            time=metric=="elapsed"
            for pair in pool.values():
                x,y=pair[a],pair[b]
                r=float(y[metric])-float(x[metric])
                d[x["group"],x["shape"]].append(r if time else r*100)
            low,high=draws(d)
            record=dict(reference=a,candidate=b,metric=metric,n=len(pool),units="s" if time else "pp",
                        delta=np.mean(list(d.values())),paired_low=low,paired_high=high)
            if not time:
                record.update(matched(pool,a,b,metric))
            output.append(record)
    return output


def support_check(rows,stages):
    """Was the actual rectangle plus the original horizontal safety margin enclosed?"""
    tracks={x["track"]:x for x in rows}
    out=[]
    seen=set()
    for x in stages:
        if x["stage"]!="extent" or x["refined"]!="1":
            continue
        r=tracks[x["track"]]
        key=(x["track"],x["forecast"],x["bin_x"],x["bin_y"],x["new_x"],x["new_y"])
        if key in seen:
            continue
        seen.add(key)
        # Ground truth here comes only from the score table. Never used by the live planner.
        angle=float(r["dest_yaw"])
        c,s=np.abs([np.cos(angle),np.sin(angle)])
        if r["shape"]=="square_bin":
            extent=np.array([104*c+91*s,104*s+91*c])
        else:
            extent=np.array([105.,105.])
        bias=np.array([float(r["dest_"+k])-float(x["bin_"+k]) for k in "xy"])*1000
        record=dict(track=x["track"],forecast=x["forecast"],shape=r["shape"],dx_mm=bias[0],dy_mm=bias[1],
                    sigma_mm=float(x["sigma"])*1000,complete=r["complete"])
        for label in ("old","new"):
            bounds=np.array([float(x[label+"_"+k]) for k in "xy"])*1000
            spare=bounds-np.abs(bias)-extent-12.
            record.update({label+"_x_mm":bounds[0],label+"_y_mm":bounds[1],label+"_residual_mm":spare.min()})
        out.append(record)
    return out


def results(root,subset):
    plan=load(root/"freeze.json")
    tracks=[r for job in plan["jobs"] for r in read(root/job/"trials.csv")]
    packets=[r for job in plan["jobs"] for r in read(root/job/"receipts.csv")]
    assert len(tracks)==len(packets)==120*len(plan["labels"])
    metrics=effects(tracks,plan["labels"])
    write(root/"paired_effects.csv",metrics)
    total={k:sum(int(x[k]) for x in packets) for k in ("size","samples","states","packets","exact","comparisons")}
    total["n"]=len(tracks)
    detailed=[]
    if root==OUT:
        stages=[r for job in plan["jobs"] for r in read(root/job/"stages.csv")]
        bounds=support_check(tracks,stages)
        write(root/"support_check.csv",bounds)
        total["support_rows"]=len(bounds)
        total["shortfalls"]=sum(int(x["new_residual_mm"]<0) for x in bounds)
        groups=defaultdict(list)
        for job in plan["jobs"]:
            for r in read(root/job/"choices.csv"):
                groups[r["track"]].append(r)
        for r in tracks:
            if r["policy"] not in "EIJKL":
                continue
            proposal=groups[r["track"]]
            assert len(proposal)==int(r["t5"])
            selected=[x for x in proposal if flag(x,"selected")]
            assert len(selected)<=1 and all(flag(x,"T4") for x in selected)
            detailed.append(dict(track=r["track"],policy=r["policy"],seed=r["seed"],group=r["group"],
                trials=len(proposal),connected=sum(flag(x,"T4") for x in proposal),
                selected=len(selected),reason=r["reason"],grasp_frames=int(r["issued"]),
                reached_approach=flag(r,"plan"),complete=flag(r),strict=flag(r,"strict_complete")))
        write(root/"precheck.csv",detailed)
        transitions(metrics)
    if (root/subset/"audit.csv").exists():
        audit_proof(root,root/subset)
        table=read(root/subset/"audit.csv")
        total.update(verified=len(table),common_failures=len({x["track"].split("_")[1] for x in table if flag(x,"common")}),
                     minimum_bin_mm=min(float(x["bin_mm"]) for x in table))
        by_track={x["track"]:x for x in tracks}
        negative=[x for x in table if float(x["bin_mm"])<0]
        total["raw_distance"]=dict(
            negative=len(negative), zero=sum(float(x["bin_mm"])==0 for x in table),
            scenes=len({by_track[x["track"]]["scene"] for x in negative}),
            negative_with_command=sum(int(x["commands"])>0 for x in negative),
            negative_after_start=sum(float(x["at_s"])>0 for x in negative),
            links=Counter(x["link"] for x in negative),
            stops=Counter(by_track[x["track"]]["reason"] for x in negative))
        if subset=="review":
            points=read(root/subset/"endpoints.csv")
            total["isolated_ik"]={mode:{k:sum(int(x[k]) for x in points if x["mode"]==mode)
                                   for k in ("pre","down","lift","dispatch")}
                                  for mode in ("zero","starts","angles","symmetry")}
            paths=read(root/subset/"reroute.csv")
            total["replan"]=dict(anchors=len({x["track"] for x in paths}),tested=len(paths),
                                found=sum(int(x["found"]) for x in paths), reasons=Counter(x["reason"] for x in paths))
        obs=read(root/subset/"detections.csv")
        for k in plan["labels"]:
            panel=[x for x in obs if x["track"].endswith("_"+k)]
            successes=[x for x in panel if flag(x,"matched")]
            errors=[float(x["xyz_mm"]) for x in successes]
            total[k]=dict(packets=len(panel),overlap=len(successes),class_ok=sum(x["name"]=="block" for x in successes),
                     visible_without_match=sum(not flag(x,"matched") and int(x["pixels"])>0 for x in panel),
                     status=dict(Counter(x["status"] for x in successes)),rmse_mm=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                     mean_iou=float(np.mean([float(x["iou"]) for x in successes])) if successes else None)
    save(root/"verification.json",total)
    print(root.name,{k:v for k,v in total.items() if len(k)>1})


def transitions(metrics):
    checks=["HI","IJ","JK","KL"]
    pairs={(x["reference"]+x["candidate"],x["metric"]):x for x in metrics}
    labels=[a+" → "+b for a,b in checks]
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    y=np.arange(4)
    for sign,key,color in ((1,"gain",TEAL),(-1,"loss",ORANGE)):
        v=[pairs[k,"complete"][key] for k in checks]
        a.barh(y,np.array(v)*sign,color=color,label="Gained" if sign==1 else "Lost",height=.56)
        for i,n in enumerate(v):
            if n:
                a.text(sign*(n+.16),i,str(n),ha="left" if sign==1 else "right",va="center")
    a.set_yticks(y,labels)
    a.invert_yaxis()
    a.axvline(0,color="0.45",lw=.8)
    a.margins(x=.24)
    a.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2)
    a.set_title("Paired completion changes  /  120 scenes")
    for name,dy,color in [("complete",-.14,TEAL),("strict_complete",.14,BLUE)]:
        v=np.array([[pairs[k,name][q] for k in checks] for q in ("delta","paired_low","paired_high")])
        b.errorbar(v[0],y+dy,xerr=np.maximum(0,[v[0]-v[1],v[2]-v[0]]),fmt="o",capsize=3,
                   color=color,label="Strict" if dy>0 else "Complete")
    b.axvline(0,color="0.45",lw=.8,ls=":")
    b.set_yticks(y,labels)
    b.invert_yaxis()
    b.set_title("Difference (pp) · paired 95% bootstrap")
    b.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2)
    plot(fig,FIG/"fusion"/"comparison")


if __name__=="__main__":
    for base,name in ((PITCH,"review"),(OUT,"x-audit"),(ROOT/"results/phase09-redesign-v1","y-audit")):
        if name=="y-audit" and not (base/name/"audit.csv").exists():
            continue
        if all((base/key/"trials.csv").exists() for key in load(base/"freeze.json")["jobs"]):
            results(base,name)
