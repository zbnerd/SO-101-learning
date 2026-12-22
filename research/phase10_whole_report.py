"""Describe saved metrics. Compare paired validation scenes without retraining or resampling."""
from statistics import median
from phase09_gates_cpu import read,write,save
from phase09_pitch_plots import plt,save as plot,TEAL,ORANGE,BLUE,GRAY
from phase10_rpl_generalize import interval,pair
from phase10_rpl_notebook import FIG
from phase10_repeat_report import align,verified,GROUPS
from phase10_whole_saved import JOB,SAVED,OUT,check,digest,load

SCREEN="screen_common_025_1"


def compare():
    current=verified(JOB)
    receipt=load(current/"whole_receipt.json")
    saved=load(SAVED/"run.json")
    assert receipt["verified"] and receipt["commands"]==receipt["optimizer_steps"]==0
    assert receipt["config"]["metrics"]==saved["collected"]
    assert all(digest(SAVED/f)==h for f,h in saved["collected"].items())
    assert saved["source"]==load(OUT/"whole-resume/run.json")["source"] and saved["resumed_ranks"]==[0,1]
    assert [s["validation_step"] for s in receipt["slots"]]==[3800,3923]
    assert receipt["sha256"]["best.pt"]==receipt["sha256"]["final.pt"]
    first=verified("full-shift")
    screen=verified("mix-screen-audit")
    prior=load(first/"shift.json")
    small=load(screen/"mix_receipt.json")
    for key in ("bank","review"):
        assert prior["config"][key]==small["config"][key]==receipt["config"][key]
    ref=read(first/"shift.csv")
    subset=read(screen/"screen_pairs.csv")
    new=read(current/"whole.csv")
    base={r["uid"]:r for r in new}
    assert len(base)==len(new)==1024
    rows={k:align([r for r in ref if r["stage"]==k],base,True) for k in ("Full","E")}
    rows["Screen"]=align([r for r in subset if r["stage"]==SCREEN],base,True)
    rows["Whole"]=align(new,base,True)
    times={tag:prior["metrics"][tag]["seconds"] for tag in ("Full","E")}
    times["Screen"]=load(screen/"timing.json")[SCREEN]["seconds"]
    result=load(current/"whole.json")
    times["Whole"]=result["seconds"]
    for domain,counts in result["domains"].items():
        items=[r for r in new if r["domain"]==domain]
        assert len(items)==counts["n"]
        assert sum(int(r["hit"]) for r in items)==counts["top1_hits"]
        assert sum(int(r["false_alarm"]) for r in items)==counts["false_alerts"]
    return rows,times


def scores(rows):
    stats=[]
    pairs=[]
    for d in ("real","stock","randomized"):
        for g in (("all",) if d=="real" else ("all",*GROUPS)):
            uids=[u for u,r in rows["Whole"].items() if r["domain"]==d and r["present"]=="1"
                  and (g=="all" or r["group"]==g)]
            assert len(uids)==(64 if d=="real" else 240 if g=="all" else 60)
            for metric in (("hit",) if d=="real" else ("hit","false_alarm","both_correct")):
                counts={}
                for tag,items in rows.items():
                    def value(uid):
                        if metric=="hit":
                            return int(items[uid]["hit"])
                        other=items[uid[:-1]+"0"]
                        assert uid.endswith("-1") and other["present"]=="0"
                        assert all(other[k]==items[uid][k] for k in ("domain","group","shape"))
                        alert=int(other["false_alarm"])
                        return alert if metric=="false_alarm" else int(items[uid]["hit"])*(1-alert)
                    counts[tag]={u:value(u) for u in uids}
                    n=len(uids)
                    total=sum(counts[tag].values())
                    lo,hi=interval(total,n)
                    stats.append(dict(domain=d,group=g,metric=metric,model=tag,n=n,count=total,
                                      rate=total/n,low95=lo,high95=hi))
                for tag in ("Full","E","Screen"):
                    pairs.append(dict(domain=d,group=g,metric=metric,baseline=tag,
                                      **pair(counts[tag],counts["Whole"])))
    return stats,pairs


def geometry(rows):
    twins=read(OUT/"full-twins/twins.csv")
    assert digest(OUT/"full-twins/twins.csv")==load(OUT/"full-twins/run.json")["collected"]["twins.csv"]
    assert len(twins)==len({r["uid"] for r in twins})==480
    report=[]
    for domain in ("stock","randomized"):
        for tag in ("Full","Whole"):
            areas,empty,truth=[],[],[]
            for r in twins:
                if r["domain"]!=domain:
                    continue
                uid=r["uid"]
                pos,neg=rows[tag][uid],rows[tag][uid[:-1]+"0"]
                assert r["mask_px"]==pos["mask_px"] and pos["domain"]==domain==neg["domain"]
                if tag=="Full":
                    assert abs(float(r["iou"])-float(pos["top_iou"]))<1e-6
                if int(pos["detections"]):
                    areas.append(int(r["pred_px"] if tag=="Full" else pos["pred_px"]))
                    truth.append(int(pos["mask_px"]))
                if int(neg["detections"]):
                    empty.append(int(r["absent_px"] if tag=="Full" else neg["pred_px"]))
            report.append(dict(model=tag,domain=domain,detected=len(areas),alarms=len(empty),
                               median_pred=median(areas) if areas else None,median_truth=median(truth) if truth else None,
                               median_absent=median(empty) if empty else None,
                               over_twice=sum(a>2*t for a,t in zip(areas,truth,strict=True))))
    return report


def curve(history):
    backup=load(OUT/"whole-backup-check/backup.json")["slots"][-1]
    steps=[backup["step"]]
    means=[backup["mean_loss"]]
    window=[]
    previous=sum(backup["rank_samples"])
    for item in history:
        if item["val_step"]:
            break
        current=item["images"]
        window.append((item["mean"]*current-means[-1]*previous)/(current-previous))
        previous=current
        steps.append(item["step"])
        means.append(item["mean"])
    assert steps[1]==45600 and steps[-1]==74160 and len(window)==147
    fig,(a,b)=plt.subplots(1,2,figsize=(11,3.65),layout="constrained")
    a.plot(steps[1:],window,lw=1,color=GRAY,alpha=.82,label="Since last save")
    a.plot(steps,means,color=BLUE,lw=2,label="Cumulative")
    a.set(title="Training after recovery",xlabel="Training step",ylabel="Loss")
    a.legend()
    v=[r for r in history if r["val_step"]]
    b.plot([x["validation"]["images"] for x in v],[x["validation"]["loss"] for x in v],color=TEAL)
    b.set(title="One validation pass at step 74,160",xlabel="Frames evaluated",ylabel="Cumulative validation loss")
    for ax in (a,b):
        ax.grid(axis="y",alpha=.2)
        ax.ticklabel_format(style="plain",axis="x")
    plot(fig,FIG/"whole_curve")


def graph(stats):
    table={(x["domain"],x["group"],x["model"],x["metric"]):x for x in stats}
    labels=["Real outlines","Stock","Randomized"]
    models=["Full","E","Screen","Whole"]
    colors=[GRAY,BLUE,ORANGE,TEAL]
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.4),layout="constrained",width_ratios=(1.3,1))
    for ax,metric,title in ((a,"hit","Bin hits (%)"),(b,"false_alarm","False alarms without a bin (%)")):
        start=int(ax==b)
        domains=["real","stock","randomized"][start:]
        for i,model in enumerate(models):
            for j,d in enumerate(domains):
                r=table[d,"all",model,metric]
                x=j+(i-1.5)*.212
                y=100*r["rate"]
                ax.bar(x,y,width=.19,color=colors[i],label=model if j==0 else None)
                ax.text(x,y+1.8,f'{r["count"]}',ha="center",size=9)
        ax.set(xticks=range(len(domains)),xticklabels=labels[start:],ylim=(0,114),title=title)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.25)
    fig.legend(*a.get_legend_handles_labels(),loc="outside lower center",ncol=4)
    fig.suptitle("Counts above bars   |   Real: 64 positive images   •   Simulation: 240 pairs per condition")
    plot(fig,FIG/"whole_scores")


def diagnose(rows):
    root=verified("whole-errors")
    proof=load(root/"diagnostic.json")
    bind=load(OUT/JOB/"whole_receipt.json")
    assert proof["config"]["weights"]==bind["sha256"]["final.pt"]
    assert proof["commands"]==proof["optimizer_steps"]==0
    records=read(root/"diagnostic.csv")
    indexed={r["uid"]:r for r in records}
    assert len(indexed)==len(records)==proof["rows"]==36 and sorted(indexed)==proof["config"]["uids"]
    failures=[]
    for uid,item in indexed.items():
        r=rows["Whole"][uid]
        assert r["domain"]==item["domain"] and r["present"]==item["present"]
        if int(r["detections"]):
            assert abs(float(r["confidence"])-float(item["top_score"]))<1e-5 and r["pred_px"]==item["top_px"]
        else:
            assert float(item["top_score"])<.25
        if (r["present"]=="1" and r["hit"]=="0") or r["false_alarm"]=="1":
            alternate=rows["Whole"][uid[:-3]+("1" if uid[-3]=="0" else "0")+uid[-2:]]
            failures.append(dict(**item,shape=r["shape"],other_style_hit=alternate["hit"],
                                 other_style_alarm=alternate["false_alarm"]))
    assert len(failures)==9
    return failures


def size_counts(rows):
    stats=[]
    for domain in ("stock","randomized"):
        for small in (True,False):
            items=[r for r in rows["Whole"].values() if r["domain"]==domain and int(r["present"])
                   and (int(r["mask_px"])<=500)==small]
            stats.append(dict(domain=domain,area_px="<=500" if small else ">500",n=len(items),
                              hit=sum(int(r["hit"]) for r in items),post_hoc=True))
    return stats


def report():
    p,history,events=check()
    rows,times=compare()
    stats,pairs=scores(rows)
    write(SAVED/"comparison.csv",stats)
    write(SAVED/"paired.csv",pairs)
    write(SAVED/"areas.csv",geometry(rows))
    write(SAVED/"errors.csv",diagnose(rows))
    write(SAVED/"size.csv",size_counts(rows))
    metrics=dict(training_steps=p["step"],rank_samples=p["rank_samples"],real=p["real"],sim_draws=p["simulation"],
                 weak_hits=round(p["validation"]["images"]*p["validation"]["hit50"]),
                 resumed_fp32_steps=[x["step"] for x in events],retries=p["fp32_retries"],records=len(history),
                 cpu_batch_ms_per_image={t:1000*x/1024 for t,x in times.items()},
                 summary=[r for r in stats if r["group"]=="all"])
    save(SAVED/"summary.json",metrics)
    curve(history)
    graph(stats)


if __name__=="__main__":
    report()
