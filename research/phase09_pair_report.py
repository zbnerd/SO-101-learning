"""9r-g. Derive descriptive diagnostics and paired comparisons from saved records."""
from collections import Counter, defaultdict
from io import BytesIO
from math import comb, sqrt
from statistics import mean, median
import sys
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

from phase09_pair_collect import FIG, OUT, load, write, dump
from phase09_range_archive import read
from phase09_range_report import flag, rate, seen
from phase09_pair_protocol import JOBS

AXES = ("base","shoulder","elbow","pitch","roll","jaw")
STAGES = dict(detected=None,selected="detected",ik="PLAN_APPROACH",plan="PLAN_APPROACH",
              approach="APPROACH",down="DESCEND",bilateral="GRASP",gate="GRASP",
              lift="LIFT",hold="LIFT",plan_planned="PLAN_TRANSPORT",transfer="TRANSPORT",
              physical="RELEASE",verified="VERIFY_PLACEMENT",placed="RELEASE",
              withdraw="RETRACT",home="RETURN_HOME",first=None,
              strict_complete=None,complete=None,collision=None,unexpected=None,drop=None,
              wrong=None,recontact="RETRACT",safe_stop=None)


def ratio(k,n):
    return k/n if n else None


def aggregate_probe(rows):
    def total(k):
        return sum(float(r[k]) for r in rows)
    n=total("frames")
    assert len({int(r["seed"]) for r in rows})==len(rows)==13 and n==11053
    out=dict(policy=rows[0]["policy"],frames=int(n),
             rmse_deg=sqrt(sum(total(f"sse{i}") for i in range(6))/(6*n)),
             mae_deg=sum(total(f"sae{i}") for i in range(6))/(6*n),
             sequence_rmse_deg=sqrt(total("sequence_sse")/total("sequence_n")),
             batch_ms=1000*total("seconds")/n,single_ms=total("single_ms")/len(rows))
    for i,key in enumerate(AXES):
        out[key+"_rmse"]=sqrt(total(f"sse{i}")/n)
        out[key+"_mae"]=total(f"sae{i}")/n
    for key in ("velocity","acceleration","jerk"):
        out[key+"_rmse"]=sqrt(total(key+"_sse")/total(key+"_n"))
    for key in ("rgb","history"):
        out[key+"_change"]=sqrt(total(key+"_sse")/(6*n))
        out[key+"_jaw_change"]=sqrt(total(key+"_jaw_sse")/n)
    for key in ("open","close","roll_pos","roll_neg"):
        tp,fp,fn,tn=[int(total(key+"_"+k)) for k in ("tp","fp","fn","tn")]
        assert tp+fp+fn+tn==11040
        if key=="close":
            assert tp+fn==572
        out.update({key+"_tp":tp,key+"_fp":fp,key+"_n":tp+fn,
                    key+"_recall":ratio(tp,tp+fn),key+"_false":ratio(fp,fp+tn),
                    key+"_precision":ratio(tp,tp+fp),key+"_f1":ratio(2*tp,2*tp+fp+fn)})
    movement=out["roll_pos_n"]+out["roll_neg_n"]
    out["roll_correct"]=ratio(out["roll_pos_tp"]+out["roll_neg_tp"],movement)
    out["roll_reversed"]=ratio(total("roll_reversed"),movement)
    return out


def probe():
    rows=read(OUT/"probe.csv")
    table={name:aggregate_probe([r for r in rows if r["policy"]==name]) for name in load(OUT/"weights.json")}
    assert len(rows)==156 and len(table)==12
    coverage={name:frozenset((r["seed"],r["frames"]) for r in rows if r["policy"]==name)
              for name in table}
    assert len(set(coverage.values()))==1
    changes=[]
    for kind in ("bc","act","diffusion"):
        def by_seed(tag):
            return {r["seed"]:r for r in rows if r["policy"]==kind+"_"+tag}
        old,new=by_seed("real34"),by_seed("real4367")
        for s in sorted(old):
            a,b=old[s],new[s]
            assert all(int(a[k+"_tp"])+int(a[k+"_fn"])==int(b[k+"_tp"])+int(b[k+"_fn"])
                       for k in ("open","close","roll_pos","roll_neg"))
            fields=("close_tp","close_fp","open_tp","roll_reversed")
            changes.append(dict(kind=kind,seed=s,frames=a["frames"],
                               jaw_rmse_delta_deg=(sqrt(float(b["sse5"]))-sqrt(float(a["sse5"])))
                                                   /sqrt(int(a["frames"])),
                               **{f+"_delta":int(b[f])-int(a[f]) for f in fields}))
    write(OUT/"probe_deltas.csv",changes)
    write(OUT/"metrics.csv",list(table.values()))
    for k,r in table.items():
        print(k,*[round(r[f],5) if r[f] is not None else "-" for f in
                  ("rmse_deg","close_false","close_recall","open_recall","roll_correct",
                   "roll_reversed","rgb_change","history_change","single_ms")])
    fig,axes=plt.subplots(2,3,figsize=(12,6.5),layout="constrained")
    for ax,key,title in zip(axes.flat,("rmse_deg","close_false","roll_reversed","close_recall",
                           "rgb_change","history_change"),
                           ("Command RMSE (deg)","False closure (%)","Reverse roll (%)",
                            "Closure recall (%)","RGB removal (deg RMS)","History removal (deg RMS)")):
        for i,(label,color) in enumerate(zip(("real34","real4367","sim100","transfer17"),
                                               ("#a0b5ce","#075e62","#d59a53","#705393"))):
            bars=[table[k+"_"+label][key] for k in ("bc","act","diffusion")]
            ax.bar(np.arange(3)+(i-1.5)*.19,np.array(bars)*(100 if "%" in title else 1),
                   width=.18,color=color,label=label)
        ax.set(title=title,xticks=range(3),xticklabels=["BC","ACT","Diffusion"])
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(fontsize=8,ncol=2,loc="upper center")
    axes[0,0].set_ylim(0,max(m["rmse_deg"] for m in table.values())*1.32)
    fig.suptitle("Same 11,053 expert observations   /   13 simulated validation episodes")
    fig.savefig(FIG/"probe.png",dpi=150)
    plt.close(fig)


def paired(reference,other):
    assert reference.keys()==other.keys() and reference
    wins=[s for s in sorted(reference) if not reference[s] and other[s]]
    losses=[s for s in sorted(reference) if reference[s] and not other[s]]
    m=len(wins)+len(losses)
    p=min(1.,2*sum(comb(m,k) for k in range(min(len(wins),len(losses))+1))/2**m)
    return dict(n=len(reference),gains=len(wins),losses=len(losses),mcnemar_p=p,
                gain_seeds=" ".join(map(str,wins)),loss_seeds=" ".join(map(str,losses)))


def closure(rows):
    """Match the exact 30 Hz command to the following sensor sample, including partial stops."""
    colors=["#506080","#df813c","#9564b4","#097667","#3187b3"]
    names=["fsm","bc_real4367_jaw","act_real4367_jaw","diffusion_real4367_jaw","diffusion_real34_jaw"]
    fig,axes=plt.subplots(2,1,figsize=(9,6),layout="constrained",sharex=True)
    table=[]
    with ZipFile(FIG/"dev/replay.zip") as z:
        for r in rows:
            if r["scope"] not in ("fsm","jaw"):
                continue
            with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as f:
                ix=np.flatnonzero(f["state"][:-1]=="GRASP")
                if not len(ix):
                    continue
                t=f["time"][ix+1]-f["time"][ix[0]]
                u=f["command"][ix,5]
                force=f["sensor"][ix,:2].max(axis=1)
                table.append(dict(seed=r["seed"],policy=r["policy"],reason=r["reason"],
                                  complete=r["complete"],elapsed_s=t[-1],first_cmd=u[0],
                                  last_cmd=u[-1],end_position=f["q"][ix[-1]+1,5],
                                  peak_sampled_n=force.max(),peak_physics_n=r["peak_pad_n"]))
                if int(r["seed"])==3700000 and r["policy"] in names:
                    color=colors[names.index(r["policy"])]
                    axes[0].plot(t,u,color=color,label=r["policy"].removesuffix("_jaw"))
                    axes[1].plot(t,force,color=color)
                    axes[1].plot(t[-1],force[-1],"o",color=color,ms=5)
    write(OUT/"dev_closure.csv",table)
    axes[0].legend(fontsize=8,ncol=3,loc="upper right")
    axes[0].set_ylim(.11,.71)
    axes[0].set(ylabel="Gripper target (rad)",title="Seed 3700000   /   same state at the start of closure")
    axes[1].axhline(12,color="firebrick",ls="--",lw=1)
    axes[1].set(ylabel="Higher pad force (N)",xlabel="Elapsed time in GRASP (s)")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.savefig(FIG/"closure.png",dpi=150)
    plt.close(fig)


def transitions(rows,labels):
    """Use the shared FSM as the denominator for reaching the point of delegation."""
    def passed(r):
        return flag(r,"complete")

    def result(r):
        return "complete" if passed(r) else r["failure"]+"/"+r["reason"]

    matched=defaultdict(dict)
    for r in rows:
        m=matched[(r["group"],int(r["seed"]))]
        assert r["policy"] not in m
        m[r["policy"]]=r
    table=[]
    for (group,seed),m in sorted(matched.items()):
        assert m.keys()==set(labels)
        ref=m["fsm"]
        reached=bool(ref["close_state"])
        assert all(r["close_state"]==ref["close_state"] and
                   r["close_prefix"]==ref["close_prefix"] for r in m.values())
        old=m["diffusion_real34_jaw"]
        new=m["diffusion_real4367_jaw"]
        comparison={f"{k}_{key}":r[key] for k,r in (("old",old),("new",new))
                    for key in ("strict_complete","push_mm","peak_pad_n","qualified","hold")}
        table.append(dict(group=group,seed=seed,shape=ref["shape"],opportunity=int(reached),
                          fsm=result(ref),real34=result(old),real4367=result(new),
                          change=passed(new)-passed(old),strict_change=flag(new,"strict_complete")-
                          flag(old,"strict_complete"),any_complete=max(map(passed,m.values())),**comparison,
                          **{k+"_complete":passed(m[k]) for k in labels if k!="fsm"}))
    return table


def quality(entries):
    """Separate all assigned scenes from pairs selected for success by both policies."""
    cases=[r for r in entries if r["group"]!="old"]
    common=[r for r in cases if r["real34"]==r["real4367"]=="complete"]
    ref=[r for r in cases if r["real34"]=="complete"]
    current=[r for r in cases if r["real4367"]=="complete"]
    assert len(cases)==120
    doc=dict(n=len(cases),opportunities=sum(r["opportunity"] for r in cases),
             union=sum(r["any_complete"] for r in cases),joint_n=len(common))
    for metric in ("strict_complete","hold"):
        left,right=[{r["seed"]:int(r[p+"_"+metric]) for r in cases} for p in ("old","new")]
        doc[metric]=paired(left,right)
    for tag,done in (("old",ref),("new",current)):
        doc[tag]=dict(complete=len(done),strict=sum(int(r[tag+"_strict_complete"]) for r in done),
                      push_above_2=sum(float(r[tag+"_push_mm"])>2 for r in done))
    fig,axs=plt.subplots(1,3,figsize=(11,4),layout="constrained",width_ratios=[1.4,1,1])
    for i,(tag,color,lab) in enumerate((("old","#516a88","34 demos"),("new","#067768","4,367 demos"))):
        y=[sum(int(r[tag+"_hold"]) for r in cases),doc[tag]["complete"],doc[tag]["strict"]]
        bars=axs[0].bar(np.arange(3)+(i-.5)*.37,y,.37,color=color,label=lab)
        axs[0].bar_label(bars,padding=2)
    axs[0].set(xticks=range(3),xticklabels=["Hold","HOME","Strict"],ylim=(0,57),
               title="All 120 new scenes",ylabel="Scenes")
    axs[0].legend(loc="upper right",fontsize=9)
    for ax,metric,title in zip(axs[1:],("push_mm","peak_pad_n"),("Peak displacement (mm)","Peak pad force (N)")):
        x,y=np.array([[float(r[t+"_"+metric]) for r in common] for t in ("old","new")])
        doc[metric]=dict(old=float(np.median(x)),new=float(np.median(y)),
                         paired_delta=float(np.median(y-x)),decreased=int(np.sum(y<x)))
        ax.plot([0,1],[x,y],color="#8493a8",alpha=.7,lw=1)
        ax.scatter(np.zeros_like(x),x,color="#516a88",s=18)
        ax.scatter(np.ones_like(y),y,color="#067768",s=18)
        ax.set(title=title,xticks=[0,1],xticklabels=["34","4,367"],xlim=(-.18,1.18),ylim=(0,None),
               xlabel=f"Only {len(common)} joint successes")
        if metric=="push_mm":
            ax.axhline(2,ls="--",lw=1,color="#ac3947")
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(FIG/"quality.png",dpi=150)
    plt.close(fig)
    dump(OUT/"quality.json",doc)


def physical(section):
    dev=section=="dev"
    freeze=load(OUT/"freeze.json")
    jobs=["dev"] if dev else list(freeze["jobs"])
    rows=[r for job in jobs for r in read(OUT/job/"trials.csv")]
    labels=load(OUT/"protocol.json")["controllers"] if dev else freeze["eligible"]
    groups=["narrow"] if dev else [*JOBS,"old","wide","new"]
    if not dev:
        transition=transitions(rows,labels)
        write(OUT/"test_transitions.csv",transition)
        quality(transition)
    rates,summary,reasons,pairs=[],[],[],[]
    for group in groups:
        groupset={"new":JOBS,"wide":JOBS[1:]}.get(group,[group])
        cell=[r for r in rows if r["group"] in groupset]
        results={}
        expected=6 if dev else dict(old=5,wide=90,new=120).get(group,30)
        for name in labels:
            sample=[r for r in cell if r["policy"]==name]
            assert len({r["seed"] for r in sample})==len(sample)==expected
            if not dev and group in JOBS:
                assert sorted(Counter(r["shape"] for r in sample).values())==[15,15]
            if not dev:
                offered=[r for r in sample if r["close_state"]]
                assert all(not flag(r,"complete") or r["close_state"] for r in sample)
                for key in ("gate","hold","complete","strict_complete"):
                    rates.append(dict(group=group,policy=name,metric=key,base="close_state",
                                      **rate(sum(flag(r,key) for r in offered),len(offered))))
            for r in sample:
                r["safe_stop"]=int(r["stop"]=="SAFE_STOP")
                r["approach"]=int(seen(r,"REOBSERVE"))
            meta=dict(group=group,policy=name)
            n=len(sample)
            scored=not name.endswith("_direct")
            metrics=STAGES if scored else dict(bilateral=None,lift=None,hold=None,safe_stop=None)
            cols={}
            for key,condition in metrics.items():
                ok=sum(flag(r,key) for r in sample)
                cols[key]=ok
                rates.append(dict(**meta,metric=key,base="all",**rate(ok,n)))
                if condition:
                    valid=[r for r in sample if seen(r,condition)]
                    rates.append(dict(**meta,metric=key,base=condition,
                                      **rate(sum(flag(r,key) for r in valid),len(valid))))
            causes=Counter((r["failure"],r["reason"]) for r in sample if not flag(r,"complete"))
            reasons.extend(dict(**meta,stage=f,reason=k,count=v) for (f,k),v in causes.most_common())
            drift=[float(r["grip_drift_mm"]) for r in sample if r.get("grip_drift_mm")]
            summary.append(dict(**meta,n=n,**cols,delegated=sum(flag(r,"delegated") for r in sample),
                      drift_n=len(drift),drift_median_mm=median(drift) if drift else None,
                      drift_max_mm=max(drift,default=None),
                      sim_s=mean(float(r["duration"]) for r in sample),
                      wall_s=mean(float(r["elapsed"]) for r in sample),
                      peak_n=max(float(r["peak_pad_n"]) for r in sample)))
            if scored:
                results[name]={int(r["seed"]):flag(r,"complete") for r in sample}
            if dev or group in ("narrow","new","wide"):
                print(group,name,cols.get("gate","-"),cols["hold"],cols.get("complete","-"),n,
                      causes.most_common(1))
        for k,other in results.items():
            if k!="fsm":
                pairs.append(dict(group=group,reference="fsm",policy=k,**paired(results["fsm"],other)))
            if "real4367" in k:
                prior=k.replace("real4367","real34")
                if prior in results:
                    pairs.append(dict(group=group,reference=prior,policy=k,**paired(results[prior],other)))
    for key,table in (("outcomes",summary),("stages",rates),("causes",reasons),("pairs",pairs)):
        if table:
            write(OUT/f"{section}_{key}.csv",table)
    if dev:
        closure(rows)
        return
    matrix=np.array([[next(r["complete"]/r["n"] for r in summary if
                      r["policy"]==k and r["group"]==g) for g in groups] for k in labels])
    fig,ax=plt.subplots(figsize=(10,2+len(labels)*.52),layout="constrained")
    ax.imshow(matrix,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    ax.set(yticks=np.arange(len(labels)),yticklabels=labels,xticks=np.arange(len(groups)),
           xticklabels=["Narrow","Cube","Bin","Both","Legacy","Wide","New"],
           title="Completed including HOME   /   all assignments, including safety stops")
    for (i,j),v in np.ndenumerate(matrix):
        n=[30,30,30,30,5,90,120][j]
        ax.text(j,i,f"{round(v*n)}/{n}",ha="center",va="center",color="white" if v>.56 else "#152e4f")
    fig.savefig(FIG/"outcomes.png",dpi=140)
    plt.close(fig)
    # Every new assignment contributes once, including stops before delegation.
    focus=["fsm","diffusion_real34_jaw","diffusion_real4367_jaw"]
    failure=Counter((r["policy"],r["reason"]) for r in rows
                    if r["group"]!="old" and not flag(r,"complete") and r["policy"] in focus)
    names=sorted({reason for _,reason in failure},key=lambda k:-sum(failure[n,k] for n in focus))
    fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
    for i,(label,color) in enumerate(zip(focus,("#464f65","#7d9db2","#007364"))):
        bars=ax.barh(np.arange(len(names))+(i-1)*.25,[failure[label,k] for k in names],
                     height=.25,color=color,label=label)
        ax.bar_label(bars,labels=[str(failure[label,k] or "") for k in names],padding=2,fontsize=8)
    ax.set(yticks=np.arange(len(names)),yticklabels=names,xlabel="Stopped trials per 120 assignments",
           title="Recorded stop reasons   /   new scenes only")
    ax.invert_yaxis()
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="lower right",fontsize=8)
    fig.savefig(FIG/"failures.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="probe":
        probe()
    else:
        assert arg in ("dev","test")
        physical(arg)
