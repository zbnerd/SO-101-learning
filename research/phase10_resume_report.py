"""Reduced metrics only. Keep the v2 interrupted run separate from any continuation."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from phase09_adapt_archive import source
from phase09_gates_cpu import write
from phase09_pitch_plots import plt,save as plot,BLUE,TEAL,ORANGE
from phase10_full_saved import config,identity
from phase10_rpl_notebook import OUT,FIG,load,save,digest

BASE=OUT/"full-real-v2"


def source_receipt(work):
    raw=work/"full-real2out"
    expected=load(OUT/"full-real/run.json")
    meta,cells=source(work/"full-real2src")
    assert meta["id"]==expected["id"] and meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    assert meta["machine_shape"]=="NvidiaTeslaT4"
    assert sha256(json.dumps(cells).encode()).hexdigest()==expected["source"]
    assert sorted(k.split("/")[1] for k in meta["kernel_sources"])==sorted(k.split("/")[1] for k in expected["inputs"])
    assert meta["model_sources"]==expected["models"]
    files=(raw/"files.txt").read_text().splitlines()
    assert len(files)==len(set(files))==586
    assert all(f"pseudo-{i:03d}.{ext}" in files for i in range(289) for ext in ("json","npz"))
    names=["history.jsonl","progress.json","inventory.json"]
    assert {*names,"train.log","label.log","resume-0.pt","resume-1.pt"}<=set(files)
    collected={k:digest(raw/"rpl_full_real"/k) for k in names}
    assert all(digest(BASE/k)==v for k,v in collected.items())
    save(BASE/"run.json",dict(expected,version=2,source_equal_to_v1=True,completed=False,
            count=len(files),inventory=digest(raw/"files.txt"),collected=collected))


def report():
    cfg=config("full-real")
    p=load(BASE/"progress.json")
    inventory=load(BASE/"inventory.json")
    receipt=load(OUT/"resume-audit/audit.json")
    hist=[json.loads(r) for r in (BASE/"history.jsonl").read_text().splitlines()]
    blocks=inventory["blocks"]
    sig=identity([identity(cfg),identity([b["digest"] for b in blocks])])
    assert sig==p["signature"]==receipt["signature"] and receipt["verified"]
    assert p==hist[-1] and not p["completed"] and p["val_step"]==0
    assert [s["step"] for s in hist]==list(range(0,16201,200))
    for r in hist:
        assert r["images"]==r["step"]*16 and r["rank_samples"]==[r["step"]*8]*2
        assert r["signature"]==sig and not r["completed"]
    assert inventory["test"]==0 and inventory["used"]==[p["train"],p["val_n"]]
    census=load(OUT/"census/census.json")["counts"]
    counts=[]
    for v in census:
        key=v["split"]+"_"+v["view"]
        group=Counter()
        for i,b in enumerate(blocks):
            assert b["block"]==i and b["signature"]==identity(cfg)
            group.update(b["counts"][key])
        assert sum(group.values())==v["unique"]
        held=sum(x["reserved"] for x in blocks) if key=="validation_overhead" else 0
        use=group["pseudo"]-held
        counts.append(dict(view=key,unique=v["unique"],**group,withheld=held,eligible=use))
    assert [r["eligible"] for r in counts]==[p["train"],0,p["val_n"],0]
    write(BASE/"counts.csv",counts)
    rows=[]
    for r in hist[1:]:
        rows.append(dict(step=r["step"],samples=r["images"],episodes=r["episodes"],loss=r["loss"],
                         running_mean=r["mean"],lr=r["lr"],sps=r["speed"],
                         **dict(zip(("box","mask","cls","dfl"),r["parts"],strict=True))))
    write(BASE/"curve.csv",rows)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    ax=axes[0]
    for key,label,color in (("loss","Last batch",BLUE),("running_mean","Cumulative mean",ORANGE)):
        ax.plot([r["step"] for r in rows],[r[key] for r in rows],color=color,label=label)
    ax.legend()
    ax.set(title="Full-Real v2 · saved checkpoints only",xlabel="Optimizer step",ylabel="Training loss")
    ax=axes[1]
    labels=["Unique Train RGB","Eligible masks","Saved training"]
    data=[census[0]["unique"],p["train"],p["images"]]
    bars=ax.barh(labels,data,color=[BLUE,TEAL,ORANGE])
    ax.invert_yaxis()
    ax.set(xlim=(0,max(data)*1.3),title="Overhead · coverage",xlabel="Images")
    ax.bar_label(bars,labels=[f"{x:,}" for x in data],padding=4)
    plot(fig,FIG/"full_partial")
    print("saved",len(rows),p["images"],"remaining",p["remaining"],"rate estimate (h)",p["remaining"]/p["speed"]/3600)
    print("coverage",p["train"]/census[0]["unique"],p["train"]/census[0]["valid"])
    print("means",rows[0]["running_mean"],rows[-1]["running_mean"])


if __name__=="__main__":
    if len(sys.argv)>1:
        source_receipt(Path(sys.argv[1]))
    report()
