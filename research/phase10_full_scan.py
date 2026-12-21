"""Census of all non-test images, first occurrence per split and action window availability."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from phase10_full_cache import SPLITS,VIEWS,INVALID,BLACK,DUPLICATE,USABLE,HELD,catalog,tiles,masks,sha

OUT=Path("/kaggle/working")


def scan(t,k):
    ep,group,valid=masks(t,k)
    usable=(group[:,None]!=2)&valid
    flags=np.where(group[:,None]==2,HELD,INVALID).astype(np.uint8).repeat(2,axis=1)
    codes=np.zeros(valid.shape,"V16")
    for offset,images in tiles(t["jobs"][k],usable.any(axis=1)):
        for j,v in zip(*np.where(usable[offset:offset+len(images)])):
            rgb=images[j,v]
            if rgb.any():
                codes[offset+j,v]=hashlib.sha256(rgb).digest()[:16]
                flags[offset+j,v]=USABLE
            else:
                flags[offset+j,v]=BLACK
    assert np.array_equal(usable,(flags==USABLE)|(flags==BLACK))
    return flags,codes


def windows(t):
    # No inference of grasp phase from gripper position.
    stats=[]
    for split in range(2):
        episodes=np.flatnonzero(t["group"]==split)
        eligible=0
        changes=0
        count=0
        tasks=set()
        for e in episodes:
            s,b=map(int,t["starts"][e:e+2])
            stamp=t["stamp"][s:b]
            assert np.max(np.abs(stamp.astype(float)-np.arange(b-s)/30))<.5/30
            tasks.update(t["tid"][s:b].tolist())
            diff=np.flatnonzero(np.diff(t["tid"][s:b]))+1
            changes+=len(diff)
            count+=int(np.maximum(0,np.diff(np.r_[0,diff,b-s])-7).sum())
            eligible+=int(b-s>=8)
        stats.append(dict(split=SPLITS[split],tasks=len(tasks),within_episode_task_changes=changes,
                         episodes_ge8=eligible,action_windows8=count,transport_labels=None))
    return stats


def main():
    start=time.monotonic()
    cfg=json.loads(Path("rpl.json").read_text())
    t=catalog(cfg)
    stats=windows(t)
    results=[]
    with ThreadPoolExecutor(3) as pool:
        for k,x in enumerate(pool.map(lambda i:scan(t,i),range(len(t["jobs"])))):
            results.append(x)
            if k%5==0 or k==288:
                print("RGB",k+1,"/289",round(time.monotonic()-start,2),"s",flush=True)
    flags,codes=[np.concatenate(a) for a in zip(*results)]
    del results
    ep=np.repeat(t["ep"],t["sizes"])
    group=t["group"][ep]
    assert np.all(flags[group==2]==HELD)
    # A held-out duplicate never displaces a training item. Exclude it from validation.
    order=np.concatenate([np.flatnonzero(((group[:,None]==g)&(flags==USABLE)).ravel()) for g in (0,1)])
    _,keep=np.unique(codes.ravel()[order],return_index=True)
    flags.ravel()[order]=DUPLICATE
    flags.ravel()[order[keep]]=USABLE
    records=[]
    counts=[]
    for split in range(2):
        select=group==split
        for v in (0,1):
            f=flags[select,v]
            counts.append(dict(split=SPLITS[split],view=VIEWS[v],valid=int((f!=INVALID).sum()),
                invalid=int((f==INVALID).sum()),black=int((f==BLACK).sum()),duplicate=int((f==DUPLICATE).sum()),
                unique=int((f==USABLE).sum()),episodes=int(np.unique(ep[select][f==USABLE]).size)))
    for k,(_,a,z,n,_) in enumerate(t["jobs"]):
        s,b=t["starts"][[a,z]]
        part=flags[s:b]
        records.append(dict(block=k,frames=n,test=int((group[s:b]==2).sum()),
                            examined=int(np.isin(part,[BLACK,DUPLICATE,USABLE]).sum()),
                            unique=int((part==USABLE).sum()),duplicate=int((part==DUPLICATE).sum()),
                            black=int((part==BLACK).sum())))
    assert sum(r["examined"] for r in records)==4440167
    with (OUT/"blocks.csv").open("w") as f:
        writer=csv.DictWriter(f,records[0])
        writer.writeheader()
        writer.writerows(records)
    index=OUT/"full_flags.npy"
    np.save(index,flags,allow_pickle=False)
    summary=dict(counts=counts,windows=stats,split=cfg["split"],cache=cfg["cache"],test_examples=0,
                 frames=len(flags),sha256=sha(index),seconds=time.monotonic()-start,blocks=len(records),
                 flag_bytes=index.stat().st_size,completed=True)
    (OUT/"census.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
