"""Offline top RGB-D comparator. Truth is opened after inference only."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import csv
import json
import numpy as np
from phase09_gates_probe import bins,h,policy
from phase09_instances import Camera

def infer(sensor,model):
    z=sensor["depth"]
    c=sensor["calibration"]
    cam=Camera(c[:3],c[3:12].reshape(3,3),c[12],z.shape)
    blank=sensor["blank"]
    a=perf_counter()
    objs=policy.observe((None,z,None,blank,cam),model)
    b=perf_counter()
    dest,status=bins.destination(({"top":(z,cam)},{"top":blank}))
    return objs,dest,status,(b-a)*1000,(perf_counter()-b)*1000


def score(out,labels):
    objs,dest,status,ms,bin_ms=out
    masks=labels["masks"]
    rows=[]
    for j,key in enumerate(("block","round_bin","square_bin")):
        gt=masks[j]
        guesses=[o for o in objs if o.class_name==key]
        ious=[(o.mask & gt).sum()/max(1,(o.mask|gt).sum()) for o in guesses]
        overlap=max(ious,default=0)
        error=None
        if overlap>=.5:
            best=guesses[np.argmax(ious)]
            error=np.linalg.norm(best.position-labels["pose"][int(j!=0),:3])*1000
        rows.append(dict(label=key,present=int(bool(gt.any())),predicted=len(guesses),
                         tp=int(overlap>=.5),iou=overlap,xyz_mm=error))
    return rows


def main():
    index,=[p for p in Path("/kaggle/input").rglob("masks.csv")
            if sha256(p.read_bytes()).hexdigest()==json.loads(Path("mask_index.json").read_text())["index"]]
    model=policy.load()
    rows=[]
    for r in csv.DictReader(index.open()):
        if r["split"]!="validation":
            continue
        def read(name):
            p=index.parent/"rpl_masks"/name/(r["uid"]+".npz")
            assert sha256(p.read_bytes()).hexdigest()==r[name]
            with np.load(p,allow_pickle=False) as z:
                return dict(z)
        result=infer(read("sensor"),model)
        objs,dest,state,ms,bin_ms=result
        for item in score(result,read("teacher")):
            rows.append(dict(uid=r["uid"],group=r["group"],offset=r["offset"],shape=r["shape"],
                status=state,destination=dest.name if dest else "",class_ms=ms,bin_ms=bin_ms,
                issued=0,**item))
    assert len(rows)==432
    with (h.OUT/"depth.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (h.OUT/"depth.json").write_text(json.dumps(dict(views=144,depth=policy.DEPTH_SHA,
        cutoff=model[2],dispatched=False,index=sha256(index.read_bytes()).hexdigest())))


if __name__=="__main__":
    main()
