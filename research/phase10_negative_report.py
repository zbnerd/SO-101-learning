"""Paired, fixed validation images only. No independent panel or Test access."""
import numpy as np
from phase09_gates_cpu import read,write,save
from phase09_pitch_plots import plt,save as plot,BLUE,TEAL,ORANGE
from phase10_negative_saved import ROOT,OUT,audit,MODES,load,digest
from phase10_repeat_report import summaries,verified,ALL,GROUPS,PAIRED,align,pair,interval,FIG


def count(records):
    return dict(panel=sum(int(s["hit"]) for s in records.values() if s["domain"]=="real"),
                hit=sum(int(s["hit"]) for s in records.values() if s["domain"]=="randomized"),
                alarms=sum(int(s["false_alarm"]) for s in records.values()))


def variants():
    new=audit()
    archive,_,old=summaries()
    data={}
    models={}
    receipts={}
    for seed in ALL:
        key=PAIRED[0]+("" if seed==803 else f"_s{seed}")
        data[seed,"positive"]=archive[key]
        cases=old[key]
        assert len(cases)==544
        models[seed,"positive"]=align(cases,{s["uid"]:s for s in cases},True)
    for mode in MODES:
        root=verified("negative-"+mode)
        proof=load(root/"mix_receipt.json")
        times=load(root/"timing.json")
        cfg=proof["config"]
        assert proof["verified"] and proof["version"]==2 and cfg["negative_mode"]==mode
        assert proof["commands"]==proof["optimizer_steps"]==0 and len(proof["models"])==3
        assert cfg["bank"]==load(OUT/"mix-bank/bank_info.json")["manifest"]
        assert cfg["review"]==load(OUT/"real-labels/quality.json")["review"]
        cases=read(root/"screen_pairs.csv")
        assert len(cases)==3*544
        for seed in ALL:
            key=f"negative_{mode}_s{seed}"
            receipt=proof["models"][key]
            assert cfg["progress"][key]==digest(ROOT/f"rpl_{key}/progress.json")
            assert receipt["ddp"] and receipt["t4_mentions"]>=2 and len(receipt["sha256"])==4
            assert sorted(s["step"] for s in receipt["slots"])==[120,125]
            assert all(s["rng_ranks"]==2 and s["optimizer_states"]>0 for s in receipt["slots"])
            assert times[key]["n"]==544
            receipts[key]=receipt
            data[seed,mode]=new[key]
            cohort=[s for s in cases if s["stage"]==key]
            models[seed,mode]=align(cohort,models[seed,"positive"],True)
    stats=[]
    for (seed,mode),m in sorted(models.items()):
        p=data[seed,mode]
        h,=p["history"]
        real,stock,dr=[h["metrics"][k] for k in ("real_proxy","stock","randomized")]
        c=count(m)
        assert (c["hit"],c["alarms"])==(dr["hits"],dr["false_alerts"])
        stats.append(dict(seed=seed,mode=mode,**c,proxy=real["hits"],stock=stock["hits"],stock_alarm=stock["false_alerts"],
                          mask_ap=dr["mask_ap"],train_loss=p["mean"],val_loss=h["validation_loss"],
                          gpu0_sps=p["rank_rates"][0],gpu1_sps=p["rank_rates"][1],fp32=sum(x["fp32"] for x in p["curve"])))
    return data,models,receipts,stats


def paired(models):
    table=[]
    for seed in ALL:
        for first,second in (("positive","random"),("positive","hard"),("random","hard")):
            left,right=[models[seed,k] for k in (first,second)]
            for group in ("real","all",*GROUPS):
                for metric in (("hit",) if group=="real" else ("hit","false_alarm")):
                    ids=[k for k,r in left.items() if (r["domain"]=="real")== (group=="real") and
                         (group in ("real","all") or r["group"]==group) and int(r["present"])==int(metric=="hit")]
                    a,b=({k:int(x[k][metric]) for k in ids} for x in (left,right))
                    assert len(ids)==(64 if group=="real" else 240 if group=="all" else 60)
                    lo,hi=interval(sum(b.values()),len(b))
                    table.append(dict(seed=seed,baseline=first,model=second,group=group,metric=metric,
                                      before=sum(a.values()),after=sum(b.values()),low95=lo,high95=hi,**pair(a,b)))
    return table


def probe(models,receipts):
    root=verified("negative-buffers")
    spec=load(root/"probe.json")
    cases=read(root/"probe.csv")
    assert len(cases)==3264 and spec["commands"]==spec["optimizer_steps"]==0
    rows=[]
    for mode in MODES:
        key=f"negative_{mode}_s805"
        logs=spec["logs"][key]
        assert all(receipts[key]["sha256"][name]==h for name,h in logs["sha256"].items())
        assert spec["config"]["progress"][key]==digest(ROOT/f"rpl_{key}/progress.json")
        final=models[805,mode]
        for w,b in ((120,120),(120,125),(125,120),(125,125)):
            tag=f"{key}_w{w}_b{b}"
            obs=final if w==b==125 else align([s for s in cases if s["stage"]==tag],final,True)
            rows.append(dict(mode=mode,weight_step=w,bn_step=b,**count(obs)))
    return rows


def report():
    data,models,receipts,stats=variants()
    write(ROOT/"scores.csv",stats)
    write(ROOT/"paired.csv",paired(models))
    write(ROOT/"buffers.csv",probe(models,receipts))
    save(ROOT/"summary.json",dict(bytes=sum(r["bytes"] for r in receipts.values()),
         steps=750,train_exposures=12000,validation_exposures=7050,physical_commands=0,
         mean_counts={m:{k:sum(r[k] for r in stats if r["mode"]==m)/3 for k in ("hit","alarms","panel","proxy","stock")}
                      for m in ("positive",*MODES)}))
    fig,ax=plt.subplots(1,3,figsize=(11,4),layout="constrained")
    colors=[BLUE,TEAL,ORANGE]
    names=["Positive only","Random negatives","Mined negatives"]
    for i,(metric,title) in enumerate((("hit","Hits / 240"),("alarms","False alarms / 240"),("panel","Real outlines / 64"))):
        for j,m in enumerate(("positive",*MODES)):
            values=[r[metric] for r in stats if r["mode"]==m]
            ax[i].plot(ALL,values,"o-",label=names[j],color=colors[j])
        ax[i].set(xticks=ALL,xlabel="Seed",title=title)
        ax[i].grid(axis="y",alpha=.25)
    fig.legend(*ax[0].get_legend_handles_labels(),loc="outside lower center",ncol=3)
    plot(fig,FIG/"negative_scores")
    fig,ax=plt.subplots(1,3,figsize=(11,4),layout="constrained",sharey=True)
    for i,seed in enumerate(ALL):
        for j,m in enumerate(("positive",*MODES)):
            y=np.array([x["loss"] for x in data[seed,m]["curve"]]).reshape(25,5).mean(1)
            ax[i].plot(range(5,126,5),y,color=colors[j],label=names[j])
        ax[i].set(title=f"Seed {seed}",xlabel="Step")
    ax[0].set_ylabel("Mean training loss over 5 steps")
    fig.legend(*ax[0].get_legend_handles_labels(),loc="outside lower center",ncol=3)
    plot(fig,FIG/"negative_loss")


if __name__=="__main__":
    report()
