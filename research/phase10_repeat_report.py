"""Summarize fixed Validation scenes across seeds without pooling repeated observations."""
from collections import Counter
import numpy as np
from phase09_gates_cpu import read,write,save
from phase09_pitch_plots import plt,save as plot,BLUE,TEAL,ORANGE,GRAY
from phase10_rpl_generalize import interval,pair
from phase10_rpl_notebook import FIG
from phase10_repeat_book import ROOT,OUT,SEEDS,PAIRED,audit,load,digest
from phase10_mix_vote import vote
from phase10_screen_saved import audit as screen_audit

ALL=(803,*SEEDS)
GROUPS=("narrow","cube","bin","both")


def verified(job):
    path=OUT/job
    run=load(path/"run.json")
    assert run["private"] and not run["gpu"] and run["version"]==1
    for key,val in run["collected"].items():
        assert digest(path/key)==val
    return path


def summaries():
    new=audit()
    records=screen_audit()[1]
    names={k.rsplit("_s",1)[0] for k in new}
    assert len(names)==8 and set(PAIRED)<=names
    data={k:v for k,v in records.items() if k in names}
    data.update(new)
    rows=[]
    scores={}
    for seed in ALL:
        suffix="" if seed==803 else f"_s{seed}"
        directory=verified("mix-screen-audit" if seed==803 else f"repeat-{seed}")
        receipt=load(directory/"mix_receipt.json")
        cfg=receipt["config"]
        times=load(directory/"timing.json")
        assert receipt["verified"] and receipt["version"]==2 and receipt["commands"]==receipt["optimizer_steps"]==0
        assert cfg["paired"]==[k+suffix for k in PAIRED] and cfg.get("repeat_seed",803)==seed
        assert cfg["bank"]==load(OUT/"mix-bank/bank_info.json")["manifest"]
        assert cfg["review"]==load(OUT/"real-labels/quality.json")["review"]
        tags={k+suffix for k in names}
        assert receipt["models"].keys()==times.keys()==cfg["progress"].keys()==(records.keys() if seed==803 else tags)
        cases=read(directory/"screen_pairs.csv")
        assert len(cases)==sum(r["n"] for r in times.values())==(5504 if seed==803 else 2432)
        for tag in sorted(tags):
            p=data[tag]
            root=OUT/"mix-screen-v2" if seed==803 else ROOT
            assert cfg["progress"][tag]==digest(root/("rpl_"+tag)/"progress.json")
            proof=receipt["models"][tag]
            assert proof["ddp"] and proof["t4_mentions"]>=2 and len(proof["sha256"])==4
            assert sorted(x["step"] for x in proof["slots"])==[120,125]
            assert all(x["rng_ranks"]==2 and x["optimizer_states"]>0 for x in proof["slots"])
            group=tag.removesuffix(suffix)
            cohort=[r for r in cases if r["stage"]==tag]
            assert len(cohort)==times[tag]["n"]==((1024 if seed==803 else 544) if group in PAIRED else 64)
            scores[tag]=[r for r in cohort if r["domain"]!="stock"]
            row=screen_row(tag,p,seed,group)
            row["cpu_ms"]=1000*times[tag]["seconds"]/len(cohort)
            row["panel_hits"]=sum(int(r["hit"]) for r in cohort if r["domain"]=="real")
            rows.append(row)
    return data,rows,scores


def screen_row(tag,p,seed,group):
    _,init,pct,dr=group.split("_")
    h,=p["history"]
    row=dict(model=tag,seed=seed,condition=group,init=init,real_pct=int(pct),dr=int(dr),train_loss=p["mean"],
             val_loss=h["validation_loss"],gpu0_sps=p["rank_rates"][0],gpu1_sps=p["rank_rates"][1],
             retries=sum(x["fp32"] for x in p["curve"]))
    for k,m in h["metrics"].items():
        row.update({k+"_"+metric:m[metric] for metric in ("hits","false_alerts","mask_ap","mask_ap50")})
    return row


def align(cases,base,paired):
    selected={r["uid"]:r for r in cases}
    expected={uid for uid,r in base.items() if paired or r["domain"]=="real"}
    if selected.keys()!=expected or len(cases)!=len(expected):
        raise ValueError("Unmatched or duplicate case")
    for uid,r in selected.items():
        if any(r[k]!=base[uid][k] for k in ("domain","group","present","shape","mask_px")):
            raise ValueError("Reference labels differ")
        detected=int(r["detections"])>0
        if (detected!=(float(r["confidence"])>=.25)
                or int(r["hit"])!=int(r["present"]=="1" and detected and float(r["top_iou"])>=.5)
                or int(r["false_alarm"])!=int(r["present"]=="0" and detected)):
            raise ValueError("Score inconsistent with detections")
    return selected


def consensus(stats,base,domain="randomized"):
    result=[]
    for group in (("real","all",*GROUPS) if domain=="randomized" else ("all",*GROUPS)):
        for metric in (("hit",) if group=="real" else ("hit","false_alarm")):
            left,right={},{}
            for uid,v in base.items():
                if not (v["domain"]==("real" if group=="real" else domain) and
                        (group in ("real","all") or v["group"]==group) and
                        int(v["present"])==int(metric=="hit")):
                    continue
                candidates=[stats[s][uid] for s in ALL]
                winner=vote([float(c["confidence"]) for c in candidates])
                left[uid]=int(v[metric])
                right[uid]=0 if winner is None else int(candidates[winner][metric])
            lo,hi=interval(sum(right.values()),len(right))
            result.append(dict(group=group,metric=metric,E=sum(left.values()),current=sum(right.values()),
                               low95=lo,high95=hi,**pair(left,right)))
    return result


def compare(rows,scores):
    base={r["uid"]:r for r in read(verified("full-shift")/"shift.csv")
          if r["stage"]=="E" and r["domain"] in ("real","randomized")}
    assert len(base)==544
    pairs=[]
    stats={}
    for r in rows:
        tag=r["model"]
        paired=r["condition"] in PAIRED
        index=align(scores[tag],base,paired)
        for group in (("real","all",*GROUPS) if paired else ("real",)):
            for metric in (("hit",) if group=="real" else ("hit","false_alarm")):
                domain="real" if group=="real" else "randomized"
                ids=[k for k,v in index.items() if v["domain"]==domain and
                     (group in ("all","real") or v["group"]==group) and int(v["present"])==int(metric=="hit")]
                a={k:int(base[k][metric]) for k in ids}
                b={k:int(index[k][metric]) for k in ids}
                n=len(a)
                assert n==(64 if group=="real" else 240 if group=="all" else 60)
                lo,hi=interval(sum(b.values()),n)
                pairs.append(dict(model=tag,seed=r["seed"],group=group,metric=metric,E=sum(a.values()),
                                  current=sum(b.values()),low95=lo,high95=hi,**pair(a,b)))
                if group=="all":
                    key="randomized_hits" if metric=="hit" else "randomized_false_alerts"
                    r["cpu_minus_gpu_"+metric]=sum(b.values())-r[key]
        if r["condition"]==PAIRED[0]:
            stats[r["seed"]]=index
    events=[]
    for uid,v in base.items():
        positive=v["present"]=="1"
        field="hit" if positive else "false_alarm"
        flags=[int(stats[s][uid][field]) for s in ALL]
        events.append(dict(uid=uid,group=v["group"],metric=field,E=int(v[field]),
                           **{f"seed{s}":flag for s,flag in zip(ALL,flags)},events=sum(flags),
                           max_confidence=max(float(stats[s][uid]["confidence"]) for s in ALL)))
    return pairs,events,consensus(stats,base)


def plots(rows,data):
    names=sorted(set(r["condition"] for r in rows))
    labels=[f"{p} {int(n)}% {'DR' if d=='1' else 'stock'}" for _,p,n,d in (k.split("_") for k in names)]
    fig,axes=plt.subplots(1,3,figsize=(12,4.6),layout="constrained")
    for i,(key,title,ref) in enumerate((("randomized_hits","Hits / 240",225),
            ("randomized_false_alerts","False alarms / 240",0),("panel_hits","Real outlines / 64",61))):
        ax=axes[i]
        for j,(seed,color) in enumerate(zip(ALL,(BLUE,TEAL,ORANGE))):
            points={r["condition"]:r[key] for r in rows if r["seed"]==seed}
            ax.scatter([points[n] for n in names],np.arange(len(names))+(j-1)*.19,s=29,label=seed,color=color)
        ax.axvline(ref,ls="--",color=GRAY,lw=1,label="Pilot E")
        ax.set(yticks=range(len(names)),yticklabels=labels if not i else [],title=title)
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.2)
    axes[0].legend(loc="upper center",fontsize=8)
    plot(fig,FIG/"repeat_scores")
    fig,axes=plt.subplots(2,4,figsize=(12,5.6),layout="constrained",sharex=True,sharey=True)
    for ax,name,label in zip(axes.flat,names,labels):
        for r,color in zip([r for r in rows if r["condition"]==name],(BLUE,TEAL,ORANGE)):
            y=np.array([x["loss"] for x in data[r["model"]]["curve"]]).reshape(-1,5).mean(1)
            ax.plot(range(5,126,5),y,color=color,label=r["seed"])
        ax.set_title(label)
    axes[0,0].legend(fontsize=8)
    fig.supxlabel("Training step")
    fig.supylabel("Mean loss over 5 steps")
    plot(fig,FIG/"repeat_loss")


def report():
    data,rows,scores=summaries()
    pairs,events,votes=compare(rows,scores)
    summary={}
    for category in ("real","hit","false_alarm"):
        group=[x for x in events if ("real" if x["group"]=="proxy" else x["metric"])==category]
        summary[category]=dict(n=len(group),frequency=dict(sorted(Counter(x["events"] for x in group).items())))
    save(ROOT/"overlap.json",summary)
    write(ROOT/"consensus.csv",votes)
    write(ROOT/"summary.csv",rows)
    write(ROOT/"vs_E.csv",pairs)
    write(ROOT/"common25.csv",events)
    plots(rows,data)
    print(summary)


if __name__=="__main__":
    report()
