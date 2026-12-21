"""Audit a saved GPU Output from small metrics and an inventory only. Never loads weights."""
import ast
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from phase09_adapt_archive import source
from phase10_full_book import full,actions,OUT,load


def identity(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def config(job):
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        if job=="full-continue":
            from phase10_resume_book import continuation
            continuation(folder)
        elif job=="actions-guard":
            actions(folder,guard=True)
        else:
            {"full-real":full,"actions-real":actions}[job](folder)
        meta,cells=source(folder)
    receipt=load(OUT/job/"run.json")
    if (sha256(json.dumps(cells).encode()).hexdigest()!=receipt["source"]
            or not meta["is_private"] or not meta["enable_gpu"] or meta["enable_internet"]
            or meta["id"]!=receipt["id"] or meta["kernel_sources"]!=receipt["inputs"]):
        raise ValueError("Published source or input mismatch")
    line,=[c.splitlines()[0] for c in cells if c.startswith("config=")]
    return ast.literal_eval(line.split("=",1)[1])


def verify(job,root):
    cfg=config(job)
    vision=job in ("full-real","full-continue")
    folder="rpl_full_real" if vision else "rpl_actions_real"
    files={s.removeprefix(folder+"/") for s in (root/"files.txt").read_text().splitlines()}
    # CLI CSV lists basenames, while other formats include the nested labels directory.
    files={"labels/"+s if s.startswith("pseudo-") else s for s in files}
    if job=="full-continue":
        if "recovery.json" not in files or load(root/"recovery.json")!=cfg:
            raise ValueError("Recovery manifest or training code differs")
        cfg=cfg["original"]
    if not {"progress.json","history.jsonl","resume-0.pt","resume-1.pt"}<=files:
        raise ValueError("Incomplete remote file list")
    p=load(root/"progress.json")
    hist=[json.loads(x) for x in (root/"history.jsonl").read_text().splitlines() if x.strip()]
    if not hist or not p["completed"] or p!=hist[-1] or p["path"] not in files:
        raise ValueError("Missing completion marker or inconsistent saved history")
    signature=identity(cfg)
    if vision:
        inv=load(root/"inventory.json")
        blocks=inv["blocks"]
        if (inv["test"] or len(blocks)!=289 or inv["images"]!=sum(cfg["counts"])
                or sum(b["images"] for b in blocks)!=inv["images"]
                or not {"inventory.json","best.pt","final.pt"}<=files):
            raise ValueError("Invalid vision inventory")
        for i,b in enumerate(blocks):
            if (b["signature"]!=signature or b["block"]!=i or b["retained"]!=sum(b["eligible"])
                    or sum(sum(x.values()) for x in b["counts"].values())!=b["images"]
                    or not all(f"labels/pseudo-{i:03d}.{ext}" in files for ext in ("npz","json"))):
                raise ValueError(f"Missing or inconsistent block {i}")
        signature=identity([signature,identity([b["digest"] for b in blocks])])
        counts=[sum(b["eligible"][i] for b in blocks) for i in range(2)]
        episodes=inv["episodes"][0]
        if (counts!=inv["used"] or counts!=[p["images"],p["validation"]["images"]]
                or counts!=[p["train"],p["val_n"]] or p["remaining"]):
            raise ValueError("Incomplete label coverage")
        cursor=[p["step"],p["val_step"]]
        schedule=[p["steps"],p["val_steps"]]
    else:
        models=["bc","goal_bc","act","diffusion"]
        counts=[r["windows"] for r in cfg["command_bank"]["counts"]]
        episodes=cfg["command_bank"]["counts"][0]["episodes"]
        if (p["models"]!=models or not all(k+"-final.pt" in files for k in models)
                or counts!=[p["train"],p["val"]] or p["images"]!=sum(counts)):
            raise ValueError("Incomplete action coverage")
        cursor=p["cursors"]
        schedule=p["steps"]
    if (any(r["signature"]!=signature for r in hist) or p["episodes"]!=episodes
            or cursor!=schedule or schedule!=[(n+cfg["batch"]-1)//cfg["batch"] for n in counts]
            or p["rank_samples"]!=[(counts[0]+1)//2,counts[0]//2]):
        raise ValueError("Schedule, model or rank totals do not match")
    return dict(job=job,counts=counts,episodes=episodes,checkpoints=len(hist),signature=signature,
                verified="metrics and file list only")


def curves(job,root,prefix):
    """Separate cumulative Train loss from Validation coverage at the fixed last model."""
    from phase09_pitch_plots import plt,save
    import csv
    receipt=verify(job,root)
    vision=job in ("full-real","full-continue")
    hist=[json.loads(x) for x in (root/"history.jsonl").read_text().splitlines() if x.strip()]
    keys=["bin"] if vision else hist[-1]["models"]
    fig,axes=plt.subplots(len(keys),2,figsize=(11,3*len(keys)),squeeze=False,layout="constrained")
    table=[]
    for i,k in enumerate(keys):
        points={}
        for row in hist:
            train,val=([row["images"],row["validation"]["images"]] if vision else
                       [row["train"],row["val"]])
            if train:
                if val:
                    metric="weak_hit50" if vision else "command_mae"
                    points[metric,val]=row["validation"]["hit50"] if vision else row["mae"][i]
                else:
                    points["train_mean",train]=row["mean"] if vision else row["average"][i]
        for j,metric in enumerate(("train_mean","weak_hit50" if vision else "command_mae")):
            series=sorted((n,v) for (m,n),v in points.items() if m==metric)
            if not series:
                raise ValueError("Missing metric history")
            axes[i,j].plot(*zip(*series),marker=".",lw=1)
            axes[i,j].set(title=k+" · "+metric,xlabel="Validation observations" if j else "Train observations")
            table.extend(dict(model=k,metric=metric,count=n,value=v) for n,v in series)
    prefix.parent.mkdir(exist_ok=True,parents=True)
    with prefix.with_suffix(".csv").open("x",newline="") as f:
        w=csv.DictWriter(f,table[0],lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    save(fig,prefix)
    return receipt


def receipt_draft(job,root,version,folder):
    from phase10_full_book import create,digest
    if not isinstance(version,int) or version<=1:
        raise ValueError("Need saved GPU output")
    info=verify(job,root)
    program=config(job)
    training=program["original"] if job=="full-continue" else program
    cfg=dict(job=job,version=version,signature=info["signature"],config=identity(training),
             recovery=program["sources"] if job=="full-continue" else None,
             progress=digest(root/"progress.json"))
    create(folder,job+"-receipt-v"+str(version),cfg,["phase10_rpl_receipt","phase10_full_receipt"],
           [f"geekdele/so101-rpl-{job}/{version}"],title="저장본 검증 · 재개 상태 및 추론용 가중치 비교")


def review_draft(root,version,folder,job="full-real"):
    """Only for a saved version after the first verified user run. CPU, private."""
    from phase10_full_book import BASE,INPUTS,settings,create
    if not isinstance(version,int) or version<=1:
        raise ValueError("Need a saved version with Output")
    checked=verify(job,root)
    cfg=dict(settings(),teacher_job=identity(config("full-real")),seed=803,per_group=48,
             run=checked["signature"])
    create(folder,"full-review",cfg,BASE+["phase10_full_teacher","phase10_full_review"],
           INPUTS+[f"geekdele/so101-rpl-{job}/{version}"],
           title="실물 Train 시연 · 블라인드 검수용 표본과 검수 양식")


if __name__=="__main__":
    job,folder=sys.argv[1:3]
    out=curves(job,Path(folder),Path(sys.argv[3])) if len(sys.argv)>3 else verify(job,Path(folder))
    print(json.dumps(out))
