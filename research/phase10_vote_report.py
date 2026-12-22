"""Check a frozen static RGB panel and reproduce the selection without access to truth."""
from collections import Counter
from phase09_gates_cpu import read,write,save
from phase09_pitch_plots import plt,save as plot,BLUE,TEAL,ORANGE,GRAY
from phase10_repeat_report import OUT,FIG,verified,align,consensus,GROUPS,ALL,PAIRED,load,digest
from phase10_negative_book import weights
from phase10_mix_vote import vote
import numpy as np


def verify_panel():
    root=verified("mix-panel")
    meta=load(root/"panel_info.json")
    allocation=load(OUT/"mix-panel.json")
    assert meta["allocation"]==digest(OUT/"mix-panel.json") and meta["manifest"]==digest(root/"panel.csv")
    assert allocation["seeds"]==list(ALL) and allocation["condition"]==PAIRED[0]
    assert (allocation["confidence"],allocation["iou"],allocation["control"])==(.25,.5,"E")
    scenes={x["seed"]:x for x in allocation["jobs"]["mix-panel"]}
    assert len(scenes)==120 and len({r["scene"] for r in scenes.values()})==120
    for p in OUT.glob("*.json"):
        if p.name=="mix-panel.json":
            continue
        for rows in load(p).get("jobs",{}).values():
            for key in ("seed","scene"):
                assert not {x[key] for x in scenes.values()}&{x[key] for x in rows}
    panel=read(root/"panel.csv")
    assert len(panel)==len({r["uid"] for r in panel})==len({r["rgb_hash"] for r in panel})==240
    parts=Counter((r["group"],r["shape"],r["present"]) for r in panel)
    assert len(parts)==16 and set(parts.values())=={15}
    for r in panel:
        s=scenes[int(r["seed"])]
        assert (s["scene"],s["group"])==(r["scene"],r["group"])
        assert r["uid"]==r["seed"]+"-1-"+r["present"] and int(r["present"])==int(int(r["pixels"])>0)
        assert r["dr"]==r["valid"]=="1" and r["commands"]=="0"
    return {r["uid"]:r for r in panel}


def verify_scores():
    panel=verify_panel()
    root=verified("mix-vote")
    info=load(root/"vote.json")
    cfg=info["config"]
    assert cfg["freeze"]==digest(OUT/"mix-panel.json") and cfg["panel"]==digest(OUT/"mix-panel/panel.csv")
    assert not info["commands"] and not info["optimizer_steps"]
    control=load(OUT/"full-shift/shift.json")["config"]["sha256"]["E"]
    assert cfg["weights"]==dict(E=control,**weights())
    scores=read(root/"vote.csv")
    tags=list(weights())
    assert len(scores)==960 and {r["stage"] for r in scores}==set(tags+["E"])
    base={uid:dict(domain="confirmation",mask_px=r["pixels"],**{k:r[k] for k in ("present","shape","group")})
          for uid,r in panel.items()}
    models={tag:align([r for r in scores if r["stage"]==tag],base,True) for tag in ["E",*tags]}
    for uid in panel:
        i=vote([float(models[k][uid]["confidence"]) for k in tags])
        assert {m[uid]["selected"] for m in models.values()}=={"" if i is None else tags[i]}
    stats={seed:models[k] for seed,k in zip(ALL,tags,strict=True)}
    rows=consensus(stats,models["E"],domain="confirmation")
    assert len(rows)==10 and all(x["n"]==(120 if x["group"]=="all" else 30) for x in rows)
    counts={k:{metric:sum(int(r[metric]) for r in m.values()) for metric in ("hit","false_alarm")}
            for k,m in models.items()}
    return rows,counts


def report():
    rows,counts=verify_scores()
    root=OUT/"mix-vote"
    write(root/"comparison.csv",rows)
    save(root/"singles.json",counts)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,key in zip(axes,("hit","false_alarm")):
        group=[x for x in rows if x["metric"]==key and x["group"]!="all"]
        x=np.arange(len(group))
        for i,(name,label,color) in enumerate((("E","Pilot E",GRAY),("current","2 of 3",TEAL if key=="hit" else ORANGE))):
            bars=ax.bar(x+.37*(i-.5),[g[name] for g in group],.37,label=label,color=color)
            ax.bar_label(bars,padding=2)
        ax.set(xticks=x,xticklabels=GROUPS,ylim=(0,36 if key=="hit" else max(4,2+max(g["current"] for g in group))),
               title=("Top mask hits" if key=="hit" else "False alarms")+" per 30 scenes")
        ax.legend(ncol=2,loc="upper center",frameon=False)
    plot(fig,FIG/"repeat_confirm")
    print(counts)
    print(rows[:2])


if __name__=="__main__":
    report()
