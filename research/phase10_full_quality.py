"""CPU-only comparison on pre-existing proxy Validation episodes. No fitted thresholds."""
import csv
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from phase10_full_cache import catalog,tiles,pinned
from phase10_full_teacher import load_teachers,propose,verdict
from phase10_rpl_field import OUTLINES
from phase10_rpl_bin import sample,collate,forward,model

OUT=Path("/kaggle/working")


def main():
    start=time.monotonic()
    torch.set_num_threads(3)
    cfg=json.loads(Path("rpl.json").read_text())
    t=catalog(cfg)
    nets=load_teachers(cfg,"cpu")
    with np.load(pinned("review.npz",cfg["review"]),allow_pickle=False) as z:
        meta=z["meta"]
        originals=z["rgb"]
    assert len(meta)==len(OUTLINES)==64
    data={}
    for k,job in enumerate(t["jobs"]):
        _,a,z,n,_=job
        offset=t["starts"][a]
        plan={}
        for j,(ep,pos,v,task) in enumerate(meta):
            if not a<=ep<z:
                continue
            assert t["group"][ep]==1 and v==0
            for d in (-1,0,1):
                assert 0<=pos+d<t["sizes"][ep]
                plan[t["starts"][ep]+pos+d-offset]=(j,d)
        if not plan:
            continue
        need=np.zeros(n,bool)
        need[list(plan)]=True
        for i,x in tiles(job,need):
            for u in np.flatnonzero(need[i:i+len(x)]):
                j,d=plan[i+u]
                if d==0:
                    assert np.array_equal(x[u,0],originals[j])
                for v in (0,1):
                    if t["views"][meta[j,0],v] and x[u,v].any():
                        data[(j,d,v)]=x[u,v].copy()
    keys=sorted(data)
    rgb=torch.from_numpy(np.stack([data[key] for key in keys]))
    outputs=[propose(nets,rgb[i:i+12]) for i in range(0,len(rgb),12)]
    mask,aux=[np.concatenate(val) for val in zip(*outputs)]
    j,delta,view=np.array(keys).T
    frame=t["starts"][meta[j,0]]+meta[j,1]+delta
    reason,track=verdict(mask,aux,frame,meta[j,0],t["tid"][frame],view,np.ones(len(keys),bool))
    central=np.flatnonzero((view==0)&(delta==0))
    assert len(central)==64
    rows=[]
    for i in central:
        target=np.zeros((96,128),np.uint8)
        cv2.fillPoly(target,[np.asarray(OUTLINES[j[i]],np.int32)],1)
        iou=float((target&mask[i]).sum()/(target|mask[i]).sum())
        a,b,agree,other=map(float,aux[i])
        rows.append(dict(panel=int(j[i]+1),confidence=a,second=b,agreement=agree,proxy_iou=iou,
                         single=int(a>=.80),dual=int(min(a,b,agree)>=.80 and not other),
                         tracked=int(reason[i]==8)))
    counts={}
    for mode in ("single","dual","tracked"):
        kept=[r for r in rows if r[mode]]
        counts[mode]=dict(retained=len(kept),hit50=sum(r["proxy_iou"]>=.50 for r in kept),
                          hit75=sum(r["proxy_iou"]>=.75 for r in kept))
    # Check one mixed-time set of shapes with the same loss, no updates.
    items=[sample(rgb[i].numpy(),mask[i]) for i in central if reason[i]==8][:5]
    assert len(items)>=2
    with torch.no_grad():
        loss,parts,_=forward(model().eval(),collate(items))
        assert torch.isfinite(loss) and len(parts)==4
    info=dict(counts=counts,panels=len(rows),wrist_probes=int((view==1).sum()),
              wrist_tracks=int((track&(view==1)).sum()),seconds=time.monotonic()-start,
              teachers=cfg["teachers"],optimizer_steps=0,test=0)
    with (OUT/"panels.csv").open("w") as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"quality.json").write_text(json.dumps(info,indent=2))
    print(info,flush=True)


if __name__=="__main__":
    main()
