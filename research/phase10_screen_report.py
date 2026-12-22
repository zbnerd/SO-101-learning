"""Reduced Validation results only. Keep teacher agreement and held-out outlines separate."""
import numpy as np
from phase09_gates_cpu import read,write,save
from phase09_pitch_plots import plt,save as plot,BLUE,TEAL,ORANGE,GRAY
from phase10_rpl_generalize import interval,pair
from phase10_rpl_notebook import OUT,FIG,digest,load
from phase10_screen_book import PAIRED
from phase10_screen_saved import audit

A=OUT/"actions-guard-v2"
M=OUT/"mix-screen-v2"
C=OUT/"mix-screen-audit"


def actions(hist):
    p=hist[-1]
    horizon=load(OUT/"actions-horizon/horizon.json")
    assert horizon["exports"]==load(OUT/"actions-guard-receipt-v2/full_receipt.json")["sha256"]
    assert horizon["signature"]==p["signature"] and not horizon["commands"] and not horizon["optimizer_steps"]
    ref=horizon["validation"]
    rows=[dict(model=name,all=r["all"]["first"],proxy=r["proxy"]["first"]) for name,r in ref.items()]
    assert all(r["all"]["n"]==p["val"] and r["proxy"]["n"]==p["val_candidates"] for r in ref.values())
    for i,model in enumerate(p["models"]):
        rows.append(dict(model=model,all=p["mae"][i],proxy=p["proxy_mae"][i],
                         loss=p["average"][i],val_loss=p["val_loss"][i]))
    for r in rows:
        for col in ("all","proxy"):
            r[col+"_reduction_pct"]=100*(1-r[col]/rows[0][col])
    write(A/"errors.csv",rows)
    panel=horizon["panel"]
    assert panel.keys()=={r["model"] for r in rows}
    assert all(v["n"]==1748 and len(v["horizons"])==(1 if k in ("bc","goal_bc") else 8)
               for k,v in panel.items())
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    pos=np.arange(len(rows))
    for i,col in enumerate(("all","proxy")):
        ax[0].barh(pos+(i-.5)*.36,[r[col] for r in rows],.36,color=[BLUE,TEAL][i],
                   label=["All windows","Transport proxy"][i])
    ax[0].set(yticks=pos,yticklabels=[r["model"] for r in rows],title="First command · full validation",
              xlabel="MAE in dataset units")
    ax[0].invert_yaxis()
    ax[0].legend(loc="lower right")
    for k,c in zip(("hold_q","last_command","act","diffusion"),(GRAY,BLUE,TEAL,ORANGE)):
        ax[1].plot(range(8),panel[k]["horizons"],marker=".",label=k,color=c)
    ax[1].set(title="Open-loop chunk · 1,748 sampled windows",xlabel="Offset from current frame",ylabel="MAE")
    ax[1].legend()
    plot(fig,FIG/"guard_mae")
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    train=[r for r in hist if r["train"] and not r["val"]]
    assert train[-1]["train"]==p["train"]
    for i,(ax,k) in enumerate(zip(axes.flat,p["models"])):
        ax.plot([r["train"]/1e6 for r in train],[r["average"][i] for r in train],color=BLUE)
        ax.set(title=k,xlabel="Train windows (million)",ylabel="Cumulative loss")
    plot(fig,FIG/"guard_train")
    return rows


def screen(records):
    proof=load(C/"mix_receipt.json")
    assert proof["models"].keys()==records.keys() and proof["verified"] and proof["version"]==2
    assert not proof["commands"] and not proof["optimizer_steps"]
    assert proof["config"]["paired"]==PAIRED and proof["config"]["progress"].keys()==records.keys()
    rows=[]
    for tag,p in records.items():
        slot=proof["models"][tag]
        assert slot["ddp"] and slot["t4_mentions"]>=2 and len(slot["sha256"])==4
        assert digest(M/("rpl_"+tag)/"progress.json")==proof["config"]["progress"][tag]
        _,parent,pct,dr=tag.split("_")
        h,=p["history"]
        row=dict(model=tag,init=parent,real_pct=int(pct),dr=int(dr),train_loss=p["mean"],
                 val_loss=h["validation_loss"],gpu0_sps=p["rank_rates"][0],gpu1_sps=p["rank_rates"][1],
                 retries=sum(x["fp32"] for x in p["curve"]))
        for k,m in h["metrics"].items():
            row.update({k+"_"+metric:m[metric] for metric in ("hits","false_alerts","mask_ap","mask_ap50")})
        rows.append(row)
    return rows


def matched(rows):
    base={r["uid"]:r for r in read(OUT/"full-shift/shift.csv") if r["stage"]=="E"}
    cases=read(C/"screen_pairs.csv")
    assert len(base)==1024 and len(cases)==26*64+len(PAIRED)*960
    assert set(r["stage"] for r in cases)==set(r["model"] for r in rows)
    results=[]
    for row in rows:
        tag=row["model"]
        scores=[s for s in cases if s["stage"]==tag]
        assert len(scores)==len({s["uid"] for s in scores})==(1024 if tag in PAIRED else 64)
        for s in scores:
            assert all(s[k]==base[s["uid"]][k] for k in ("present","mask_px","domain","group","shape"))
            assert int(s["hit"])==int(s["present"]=="1" and float(s["top_iou"])>=.5)
            assert int(s["false_alarm"])==int(s["present"]=="0" and int(s["detections"])>0)
        real=[s for s in scores if s["domain"]=="real"]
        assert len(real)==64
        row["panel_hits"]=sum(int(r["hit"]) for r in real)
        for d in (("real","stock","randomized") if tag in PAIRED else ("real",)):
            for metric in (("hit",) if d=="real" else ("hit","false_alarm")):
                right={s["uid"]:int(s[metric]) for s in scores
                       if s["domain"]==d and int(s["present"])==int(metric=="hit")}
                left={uid:int(base[uid][metric]) for uid in right}
                assert len(right)==(64 if d=="real" else 240)
                lo,hi=interval(sum(right.values()),len(right))
                results.append(dict(model=tag,domain=d,metric=metric,E=sum(left.values()),
                                    current=sum(right.values()),low95=lo,high95=hi,**pair(left,right)))

    return results


def by_location():
    ref={r["uid"]:r for r in read(OUT/"full-shift/shift.csv")
         if r["stage"]=="E" and r["domain"]=="randomized"}
    scores=read(C/"screen_pairs.csv")
    table=[]
    for group in ("narrow","cube","bin","both"):
        for metric,positive in (("hit","1"),("false_alarm","0")):
            left={uid:int(r[metric]) for uid,r in ref.items()
                  if r["group"]==group and r["present"]==positive}
            assert len(left)==60
            for tag in PAIRED:
                right={r["uid"]:int(r[metric]) for r in scores if r["stage"]==tag and r["uid"] in left}
                lo,hi=interval(sum(right.values()),len(left))
                table.append(dict(model=tag,group=group,metric=metric,E=sum(left.values()),
                                  current=sum(right.values()),low95=lo,high95=hi,**pair(left,right)))
    return table


def plots(rows,records):
    fig,axes=plt.subplots(2,2,figsize=(12,7.2),layout="constrained")
    for i,parent in enumerate(("common","full")):
        for dr,c in enumerate((GRAY,TEAL)):
            a=sorted([r for r in rows if r["init"]==parent and r["dr"]==dr],key=lambda r:r["real_pct"])
            for j,metric in enumerate(("randomized_hits","randomized_false_alerts")):
                ax=axes[j,i]
                ax.plot([r["real_pct"] for r in a],[r[metric] for r in a],marker="o",color=c,
                        label=("Stock training" if not dr else "Randomized training"))
                ax.set(title=("Common" if not i else "Full")+" · "+("hits" if not j else "false alarms"),
                       xlabel="Real share in 2,000 images (%)",ylabel="Images out of 240",
                       xticks=[0,10,25,50,75,90,100],ylim=(-8,250))
                ax.legend(loc="center right" if not j else "upper right")
    plot(fig,FIG/"mix_rates")
    fig,axes=plt.subplots(2,2,figsize=(12,7.4),layout="constrained")
    for r in rows:
        ax=axes[int(r["init"]=="full"),r["dr"]]
        curve=records[r["model"]]["curve"]
        ys=[np.mean([s["loss"] for s in curve[i:i+5]]) for i in range(0,125,5)]
        ax.plot(range(5,126,5),ys,label=str(r["real_pct"])+"%")
        ax.set(title=r["init"]+" · "+("randomized" if r["dr"] else "stock / real only"),
               xlabel="Train step",ylabel="Mean loss over 5 steps")
        ax.legend(ncol=2,fontsize=8)
    plot(fig,FIG/"mix_loss")


def report():
    for job in ("actions-guard-receipt-v2","actions-horizon","mix-screen-audit"):
        for name,expected in load(OUT/job/"run.json")["collected"].items():
            assert digest(OUT/job/name)==expected
    h,p=audit()
    errors=actions(h)
    rows=screen(p)
    comparisons=matched(rows)
    write(M/"paired_vs_E.csv",comparisons)
    write(M/"location_vs_E.csv",by_location())
    write(M/"summary.csv",rows)
    plots(rows,p)
    save(M/"summary.json",dict(seed=803,models=len(p),steps=sum(v["step"] for v in p.values()),
        validation_exposures=len(p)*1175,train_exposures=len(p)*2000,test=0,physical_trials=0,
        paired=PAIRED,comparisons=len(comparisons),actions=errors,screen=rows))


if __name__=="__main__":
    report()
