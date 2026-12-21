"""Kaggle CPU read-only smoke of actual RGB, checkpointed masks and stream batches."""
from pathlib import Path
import time
import json
import numpy as np
import torch
from phase10_full_label import LAB,inputs,positions,frames,label_block,restore,slot
from phase10_full_batches import plan,loader
from phase10_full_cache import pinned,USABLE
from phase10_full_teacher import load_teachers
import phase10_rpl_bin as api


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    torch.set_num_threads(2)
    start=time.monotonic()
    t,flags,held=inputs(cfg)
    nets=load_teachers(cfg,"cpu")
    with np.load(pinned("review.npz",cfg["review"])) as z:
        meta=z["meta"]
    LAB.mkdir(parents=True,exist_ok=True)
    probe=np.zeros_like(flags)
    for ep,pos,_,_ in meta:
        j=int(t["starts"][ep]+pos)
        probe[j-3:j+4]=flags[j-3:j+4]
    parts=[]
    retained=seen=0
    for k,job in enumerate(t["jobs"]):
        base,ix,v,ep,group=positions(t,k,probe)
        if len(ix) and retained<16:
            assert (group==1).all() and np.isin(ep,held).all()
            data=frames(t,k,probe)
            record=label_block(cfg,k,t,held,data,nets,torch.device("cpu"))
            assert restore(cfg,k,[])==record and record["retained"]==0
            with np.load(slot(k),allow_pickle=False) as z:
                loc=np.flatnonzero(z["reason"]==8)
                assert not z["trainable"].any()
                assert np.all(z["view"][loc]==0)
            retained+=len(loc)
            seen+=len(ix)
        else:
            loc=np.empty(0,int)
        parts.append(np.column_stack((np.full(len(loc),k),loc,ix[loc],ep[loc])).astype(np.int32))
    assert retained>=2
    table=plan(parts,16,0,803)
    counts=[]
    with torch.no_grad():
        net=api.model().eval()
        for rank in (0,1):
            count=0
            for b in loader(t["jobs"],table,rank,0,803):
                count+=len(b["img"])
                loss,terms,_=api.forward(net,b)
                assert torch.isfinite(loss) and len(terms)==4
            counts.append(count)
    assert sum(counts)==retained
    info=dict(probes=seen,rank_io=counts,validation_only=True,training_labels=0,
              optimizer_steps=0,elapsed=time.monotonic()-start,verified=True,sources=cfg["sources"])
    Path("/kaggle/working/verified.json").write_text(json.dumps(info,indent=2))
    print(info,flush=True)


if __name__=="__main__":
    main()
