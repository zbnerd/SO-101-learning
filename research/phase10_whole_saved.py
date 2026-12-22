"""Bind manual Whole Resume v2 to its frozen source and build a private, read-only evaluation."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from phase09_adapt_archive import source
from phase10_rpl_live import create,IO,VISION_INPUTS,YOLO,SETUP,digest,load,save,OUT

SAVED=OUT/"whole-resume-v2"
JOB="whole-verify"
LOGS=("progress.json","history.jsonl","precision.jsonl")
PARENT="geekdele/so101-rpl-whole-resume/2"


def collect(folder):
    meta,cells=source(folder/"v2src")
    original=load(OUT/"whole-resume/run.json")
    assert meta["id"]+"/2"==PARENT and meta["machine_shape"]=="NvidiaTeslaT4"
    assert meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    assert sha256(json.dumps(cells).encode()).hexdigest()==original["source"]
    for a,b in (("dataset_sources","datasets"),("kernel_sources","inputs")):
        assert sorted(x.split("/")[1] for x in meta[a])==sorted(x.split("/")[1] for x in original[b])
    assert original["models"]==meta["model_sources"]
    files=sorted(r["name"] for r in csv.DictReader((folder/"remote.csv").open()))
    assert files==sorted([*LOGS,"__notebook_source__.ipynb","train.log","backup.json",
                          "resume-0.pt","resume-1.pt","final.pt","best.pt"])
    root=folder/"v2out/rpl_whole_mix"
    assert digest(root/"backup.json")==digest(OUT/"whole-backup-check/backup.json")
    log=(root/"train.log").read_text()
    starts=[i for i in range(2) if f"Resume {i} /kaggle/working/rpl_whole_mix/resume-0.pt 45400 0" in log]
    assert starts==[0,1] and log.count("Tesla T4")==2
    check(root)
    SAVED.mkdir(exist_ok=True)
    for name in LOGS:
        if (SAVED/name).exists() and digest(SAVED/name)!=digest(root/name):
            raise ValueError("Refusing to replace "+name)
        shutil.copyfile(root/name,SAVED/name)
    save(SAVED/"run.json",dict(id=meta["id"],version=2,source=original["source"],private=True,gpu=True,
         resumed_ranks=starts,step=45400,t4_mentions=2,files=files,train_log=digest(root/"train.log"),
         collected={k:digest(root/k) for k in LOGS}))


def check(root=SAVED):
    p=load(root/"progress.json")
    old=load(OUT/"whole-backup-check/backup.json")
    history,events=[[json.loads(line) for line in (root/k).read_text().splitlines()] for k in LOGS[1:]]
    assert history[-1]==p and p["completed"] and p["remaining"]==0 and p["epoch"]==1
    assert p["real"]==1186545 and p["simulation"]==3559635 and p["targets"]==p["episodes"]==2084
    assert p["train"]==p["images"]==4746180 and p["validation"]["images"]==p["val_n"]==125507
    assert p["step"]==p["saved"]==p["steps"]==74160 and p["val_step"]==p["val_steps"]==3923
    assert p["rank_samples"]==[2373092,2373088]
    retries=[e["step"] for e in events]
    assert all(e["action"]=="retry_same_batch_fp32" for e in events)
    assert old["slots"][-1]["retries"]+len(retries)==p["fp32_retries"]
    steps=sorted({*range(45600,74160,200),*retries,74160})
    expected=[(s,0) for s in steps]+[(74160,v) for v in [*range(200,3923,200),3923]]
    assert [(r["step"],r["val_step"]) for r in history]==expected
    for r in history:
        assert r["signature"]==old["signature"] and r["step"]==r["saved"]
        assert r["images"]==sum(r["rank_samples"])==4*r["real"]==min(64*r["step"],4746180)
        assert r["simulation"]==3*r["real"] and r["validation"]["images"]==min(32*r["val_step"],125507)
        assert r["remaining"]==4871687-r["images"]-r["validation"]["images"]
    return p,history,events


def build(folder):
    p,_,_=check()
    run=load(SAVED/"run.json")
    assert all(digest(SAVED/k)==run["collected"][k] for k in LOGS)
    cfg=dict(version=2,metrics=run["collected"],signature=p["signature"],
             review=load(OUT/"real-labels/quality.json")["review"],bank=load(OUT/"mix-bank/bank_info.json")["manifest"])
    inputs=VISION_INPUTS+[PARENT,"geekdele/so101-rpl-real-labels/1","geekdele/so101-rpl-mix-bank/1"]
    create(folder,JOB,cfg,IO+["phase10_rpl_field","phase10_full_shift","phase10_rpl_receipt","phase10_whole_eval"],
           inputs,YOLO,setup=SETUP,title="Whole Resume v2 · 저장 검증과 동일 장면 통 유무 및 위치 대조")


def diagnostic(folder):
    result=OUT/JOB
    proof=load(result/"whole_receipt.json")
    assert proof["verified"] and digest(result/"whole.csv")==load(result/"run.json")["collected"]["whole.csv"]
    with (result/"whole.csv").open() as f:
        rows=list(csv.DictReader(f))
    seeds={x["uid"].split("-")[0] for x in rows if x["domain"]!="real"
           and (x["false_alarm"]=="1" or (x["present"]=="1" and x["hit"]=="0"))}
    uids=sorted(x["uid"] for x in rows if x["uid"].split("-")[0] in seeds)
    assert len(uids)==4*len(seeds)==36
    cfg=dict(uids=uids,review=proof["config"]["review"],bank=proof["config"]["bank"],
             weights=proof["sha256"]["final.pt"])
    create(folder,"whole-errors",cfg,IO+["phase10_rpl_field","phase10_full_shift","phase10_rpl_receipt",
           "phase10_whole_diagnose"],load(result/"run.json")["inputs"],YOLO,setup=SETUP,
           title="Whole Resume · 미검출 및 오경보 9개 배치의 저신뢰 후보 진단")


if __name__=="__main__":
    base=Path(sys.argv[1])
    if (base/"v2src").exists():
        collect(base)
    build(base/JOB)
    if "--errors" in sys.argv:
        diagnostic(base/"whole-errors")
