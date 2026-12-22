"""Compare v2 metrics against immutable GPU source signatures, episodes and DDP totals."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import ast
import json
import math
import sys
from phase09_adapt_archive import source
from phase10_full_protocol import RATIOS
from phase10_full_saved import verify,identity
from phase10_rpl_notebook import OUT,digest,load,save


def collect(work,job):
    reference=load(OUT/job/"run.json")
    meta,cells=source(work/(job+"-v2"))
    assert meta["id"]==reference["id"] and meta["is_private"] and meta["enable_gpu"]
    assert not meta["enable_internet"] and not meta["enable_tpu"] and meta["machine_shape"]=="NvidiaTeslaT4"
    assert meta["model_sources"]==reference["models"]
    assert sorted(x.split("/")[1] for x in meta["kernel_sources"])==sorted(x.split("/")[1] for x in reference["inputs"])
    assert sha256(json.dumps(cells).encode()).hexdigest()==reference["source"]
    names=[r["name"] for r in load(work/(job+"-files.json"))]
    dest=OUT/(job+"-v2")
    if job=="actions-guard":
        assert names==(dest/"files.txt").read_text().splitlines() and len(names)==len(set(names))==10
        files=["progress.json","history.jsonl","files.txt"]
        for f in files:
            assert digest(work/"actions-guard-out/rpl_actions_real"/f)==digest(dest/f)
        verify(job,dest)
    else:
        count={"mix-repeat":16,"mix-screen":26,"mix-negative":6}[job]
        assert Counter(names)==Counter(["__notebook_source__.ipynb"]+
            ["best.pt","final.pt","resume-0.pt","resume-1.pt","progress.json","train.log"]*count)
        pattern="rpl_negative_*" if job=="mix-negative" else "rpl_screen_*"
        files=[p.relative_to(dest).as_posix() for p in sorted(dest.glob(pattern+"/progress.json"))]
        assert len(files)==count and all(digest(work/(job+"-out")/p)==digest(dest/p) for p in files)
        (dest/"files.txt").write_text("\n".join(names)+"\n")
        files.append("files.txt")
    save(dest/"run.json",dict(reference,version=2,source_equal_to_v1=True,count=len(names),
                              image=meta["docker_image"],collected={k:digest(dest/k) for k in files}))


def configs():
    from tempfile import TemporaryDirectory
    from phase10_finish_book import screen
    with TemporaryDirectory() as tmp:
        screen(Path(tmp),True)
        _,cells=source(Path(tmp))
    assert sha256(json.dumps(cells).encode()).hexdigest()==load(OUT/"mix-screen/run.json")["source"]
    line,=[c.splitlines()[0] for c in cells if c.startswith("config=")]
    cfg=ast.literal_eval(line.split("=",1)[1])
    i=0
    for init in ("common","full"):
        for pct in RATIOS:
            for dr in range(1 if pct==100 else 2):
                tag=f"screen_{init}_{pct:03d}_{dr}"
                yield dict(cfg,kind=tag,ratio=pct,dr=dr,init=init,offset=125*i,all_steps=3250,
                           sequence=f"{i+1}/26 · 이후 {25-i}개 · {tag}")
                i+=1


def check(p,cfg):
    tag=cfg["kind"]
    assert p["signature"]==identity(cfg) and p["completed"] and p["epoch"]==1 and p["cursor"]==0
    assert p["total"]==p["step"]==125 and p["world_size"]==2 and p["rank_samples"]==[1000,1000]
    assert len(p["rank_rates"])==2 and all(v>0 for v in p["rank_rates"])
    assert Path(p["saved"]).parent.name=="rpl_"+tag
    assert [x["step"] for x in p["curve"]]==list(range(1,126))
    assert all(len(x["components"])==4 and x["lr"]==cfg["lr"] for x in p["curve"])
    h,=p["history"]
    assert h["step"]==125 and h["epoch"]==1 and h["mean_train_loss"]==p["mean"]
    assert math.isclose(sum(x["loss"] for x in p["curve"]),h["sum"])
    assert set(h["metrics"])=={"real_proxy","stock","randomized"}
    for k,m in h["metrics"].items():
        assert (m["instances"],m["absent"])==((215,0) if k=="real_proxy" else (240,240))
        assert 0<=m["hits"]<=m["instances"] and 0<=m["false_alerts"]<=m["absent"]
    json.dumps(p,allow_nan=False)


def audit():
    for job in ("actions-guard-v2","mix-screen-v2"):
        root=OUT/job
        for k,h in load(root/"run.json")["collected"].items():
            assert digest(root/k)==h
    a=OUT/"actions-guard-v2"
    verify("actions-guard",a)
    hist=[json.loads(x) for x in (a/"history.jsonl").read_text().splitlines()]
    proof=load(OUT/"actions-guard-receipt-v2/full_receipt.json")
    assert proof["verified"] and not proof["optimizer_steps"] and proof["version"]==2
    assert {s["name"]:s["cursor"] for s in proof["slots"]}=={h["path"]:h["cursors"] for h in hist[-2:]}
    assert hist[-1]["val_candidates"]==load(OUT/"command-bank/commands.json")["counts"][1]["weak"]
    cursors=[tuple(h["cursors"]) for h in hist]
    assert cursors==sorted(set(cursors)) and cursors[0]==(0,0)
    for h in hist:
        t,v=h["cursors"]
        assert h["train"]==min(t*128,hist[-1]["train"]) and h["val"]==min(v*128,hist[-1]["val"])
        assert not v or t==hist[-1]["steps"][0]
        assert h["rank_samples"]==[(h["train"]+1)//2,h["train"]//2]
    metrics={}
    for cfg in configs():
        tag=cfg["kind"]
        p=load(OUT/"mix-screen-v2"/("rpl_"+tag)/"progress.json")
        check(p,cfg)
        metrics[tag]=p
    assert len(metrics)==26
    return hist,metrics


if __name__=="__main__":
    if len(sys.argv)>1:
        for job in ("actions-guard","mix-screen"):
            collect(Path(sys.argv[1]),job)
    h,m=audit()
    print(len(h),len(m),sum(p["step"] for p in m.values()))
