"""Kaggle CPU only. Paired frozen destination models on validation RGB. No robot commands."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import phase10_rpl_field as field
from phase10_rpl_bin import hashfile,model


def validation(index):
    rows=list(csv.DictReader(index.open()))
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="validation"]
    assert len(train)==4000 and len(val)==960 and len({r["uid"] for r in val})==960
    for key in ("seed","rgb_hash","scene"):
        assert not {r[key] for r in train}.intersection(r[key] for r in val)
    assert len({r["scene"] for r in val})==240
    assert len(Counter(r["seed"] for r in val))==240
    paired=defaultdict(set)
    balance=Counter()
    shards=defaultdict(list)
    for r in val:
        condition=(int(r["dr"]),int(r["present"]))
        paired[r["scene"],r["seed"],r["group"],r["shape"]].add(condition)
        balance[r["group"],r["shape"],condition]+=1
        shards[r["shard"]].append(r)
    assert len(balance)==32 and set(balance.values())=={30}
    assert all(v=={(0,0),(0,1),(1,0),(1,1)} for v in paired.values())
    return shards


def cases(cfg):
    archive,=field.ROOT.rglob("review.npz")
    assert hashfile(archive)==cfg["review"]
    with np.load(archive,allow_pickle=False) as z:
        images=z["rgb"]
        assert len(images)==len(set(z["meta"][:,0]))==64
    result=[]
    for j,(rgb,points) in enumerate(zip(images,field.OUTLINES,strict=True)):
        mask=np.zeros((96,128),np.uint8)
        cv2.fillPoly(mask,[np.array(points,np.int32)],1)
        result.append((f"panel-{j+1}","real","proxy","tray",True,rgb,mask.astype(bool)))
    index,=field.ROOT.rglob("bank.csv")
    assert hashfile(index)==cfg["bank"]
    for shard,rows in validation(index).items():
        arrays=[]
        for kind in ("sensor","teacher"):
            p=index.parent/"mix_bank"/f"{shard}-{kind}.npz"
            assert {r[kind] for r in rows}=={hashfile(p)}
            with np.load(p,allow_pickle=False) as z:
                arrays.append(z["data"])
        for r in rows:
            rgb,mask=[x[int(r["offset"])] for x in arrays]
            present=bool(int(r["present"]))
            assert rgb.shape==(96,128,3) and mask.shape==(96,128) and mask.dtype==bool
            assert int(mask.sum())==int(r["pixels"]) and present==bool(mask.any())
            result.append((r["uid"],"randomized" if int(r["dr"]) else "stock",
                           r["group"],r["shape"],present,rgb,mask))
    return result


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    torch.set_num_threads(2)
    torch.manual_seed(803)
    items=cases(cfg)
    rows=[]
    metrics={}
    for tag,expected in cfg["sha256"].items():
        folder="rpl_full_real" if tag=="Full" else "rpl_bin_"+tag
        path,=field.ROOT.rglob(folder+"/final.pt")
        assert hashfile(path)==expected
        ck=torch.load(path,map_location="cpu",weights_only=True)
        if tag=="Full":
            assert ck["step"]==74160 and ck["epoch"]==1 and ck["config"]["review"]==cfg["review"]
        else:
            assert ck["config"]["stage"]==tag and ck["epoch"]==6
        net=model().eval()
        net.load_state_dict(ck["net"],strict=True)
        start=perf_counter()
        scores=field.evaluate(net,items,tag)
        assert len(scores)==1024
        metrics[tag]=dict(seconds=perf_counter()-start,domains={
            domain:field.summarize([x for x in scores if x["domain"]==domain])
            for domain in ("real","stock","randomized")})
        rows.extend(scores)
        print(tag,metrics[tag],flush=True)
    with (field.OUT/"shift.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info=dict(metrics=metrics,config=cfg,optimizer_steps=0,commands=0,torch=str(torch.__version__))
    (field.OUT/"shift.json").write_text(json.dumps(info,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
