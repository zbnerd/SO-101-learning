"""Read every eligible RGB once for inference. Write packed masks, never RGB. One job per rank."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from phase10_full_cache import VIEWS,SPLITS,USABLE,catalog,masks,pinned,tiles,sha
from phase10_full_teacher import REASONS,PSEUDO,load_teachers,propose,verdict,packed
from phase10_rpl_train import atomic,dump

OUT=Path("/kaggle/working/rpl_full_real")
LAB=OUT/"labels"


def identity(cfg):
    return sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()


def inputs(cfg):
    t=catalog(cfg)
    flags=np.load(pinned("full_flags.npy",cfg["flags"]),allow_pickle=False)
    assert flags.shape==(2465943,2) and flags.dtype==np.uint8
    groups=t["group"][np.repeat(t["ep"],t["sizes"])]
    assert np.array_equal(flags==4,np.broadcast_to((groups==2)[:,None],flags.shape))
    assert [(flags[groups==s]==USABLE).sum() for s in range(2)]==cfg["counts"]
    with np.load(pinned("review.npz",cfg["review"]),allow_pickle=False) as z:
        held=np.unique(z["meta"][:,0])
    assert len(held)==64 and (t["group"][held]==1).all()
    return t,flags,held


def positions(t,k,flags):
    job=t["jobs"][k]
    base=int(t["starts"][job[1]])
    ep,group,valid=masks(t,k)
    use=flags[base:base+job[3]]==USABLE
    if (use&~valid).any() or use[group==2].any():
        raise ValueError("Invalid frame selected")
    offset,view=np.where(use)
    return base,offset,view,ep[offset],group[offset]


def frames(t,k,flags):
    job=t["jobs"][k]
    base,ix,view,ep,group=positions(t,k,flags)
    rgb=torch.empty((len(ix),96,128,3),dtype=torch.uint8)
    dest=rgb.numpy()
    need=np.zeros(job[3],bool)
    need[ix]=True
    for a,tile in tiles(job,need):
        l,r=np.searchsorted(ix,[a,a+len(tile)])
        dest[l:r]=tile[ix[l:r]-a,view[l:r]]
    assert dest.any(axis=(1,2,3)).all()
    return rgb,ix+base,view,ep,group


def slot(k):
    return LAB/f"pseudo-{k:03d}.npz"


def summary(reason,group,view,ep):
    return {f"{SPLITS[s]}_{VIEWS[v]}":dict(zip(REASONS,np.bincount(
        reason[(group==s)&(view==v)],minlength=len(REASONS)).tolist())) for s in range(2) for v in range(2)}


def label_block(cfg,k,t,held,values,nets,device):
    rgb,index,v,ep,group=values
    mask=np.empty((len(index),96,128),bool)
    aux=np.empty((len(index),4),np.float32)
    batch=cfg["infer_batch"]
    loader=torch.utils.data.DataLoader(rgb,batch_size=batch,num_workers=0,pin_memory=device.type=="cuda")
    for j,x in enumerate(loader):
        span=slice(j*batch,j*batch+len(x))
        mask[span],aux[span]=propose(nets,x.to(device,non_blocking=True))
    tid=t["tid"][index]
    mentioned=np.isin(tid,[int(k) for k,x in t["vocab"].items() if "plastic bin" in x.lower()])
    reason,track=verdict(mask,aux,index,ep,tid,v,mentioned)
    eligible=(reason==PSEUDO)&~np.isin(ep,held)
    assert not np.any(eligible&((group==2)|(v!=0)))
    # Keep rejected proposals with provenance. Prioritize high-score disagreements per view and episode.
    risk=np.maximum(aux[:,0],aux[:,1])*(1-aux[:,2]+.25*(~track))
    review=[]
    for e in np.unique(ep[group==0]):
        for channel in (0,1):
            ids=np.flatnonzero((ep==e)&(v==channel)&~eligible)
            if len(ids):
                review.append(ids[risk[ids].argmax()])
    path=slot(k)
    if shutil.disk_usage(LAB).free<300_000_000:
        raise RuntimeError("Save partial output before the next block")
    atomic(path,lambda f:np.savez_compressed(f,index=index.astype(np.int32),view=v.astype(np.uint8),
            ep=ep.astype(np.int32),split=group,reason=reason,trainable=eligible,track=track,
            quality=aux.astype(np.float16),mask=packed(mask),review=np.array(review,np.int32)))
    meta=dict(signature=identity(cfg),block=k,digest=sha(path),size=path.stat().st_size,images=len(index),
              episodes=len(np.unique(ep)),retained=int(eligible.sum()),reserved=int(((reason==PSEUDO)&~eligible).sum()),
              eligible=[int((eligible&(group==s)).sum()) for s in (0,1)],review=len(review),
              counts=summary(reason,group,v,ep))
    dump(path.with_suffix(".json"),meta)
    return meta


def restore(cfg,k,mounts):
    path=slot(k)
    for source in [path]+[p/path.name for p in mounts]:
        info=source.with_suffix(".json")
        if not info.is_file():
            continue
        row=json.loads(info.read_text())
        if row["signature"]!=identity(cfg) or row["block"]!=k:
            raise ValueError("Different run mounted")
        if source.is_file() and source.stat().st_size==row["size"] and sha(source)==row["digest"]:
            if source!=path:
                atomic(path,lambda f:copy_file(source,f))
                dump(path.with_suffix(".json"),row)
            return row
    return None


def copy_file(src,f):
    with src.open("rb") as g:
        shutil.copyfileobj(g,f)


def run(cfg,rank,device):
    LAB.mkdir(exist_ok=True,parents=True)
    mounts=list(Path("/kaggle/input").rglob("rpl_full_real/labels"))
    status=Path(f"label-{rank}.json")
    t,flags,held=inputs(cfg)
    pending=[]
    existing=[]
    for k in range(rank,289,2):
        row=restore(cfg,k,mounts)
        if row is None:
            pending.append(k)
        else:
            existing.append(row)
    first=total=sum(x["images"] for x in existing)
    accepted=sum(x["retained"] for x in existing)
    episodes=sum(x["episodes"] for x in existing)
    start=time.monotonic()
    def live(blocks):
        dump(status,dict(images=total,episodes=episodes,accepted=accepted,blocks=blocks,
                         speed=(total-first)/max(.01,time.monotonic()-start)))
    live(len(existing))
    if not pending:
        return
    nets=load_teachers(cfg,device)
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(frames,t,pending[0],flags)
        for i,k in enumerate(pending):
            values=future.result()
            if i+1<len(pending):
                future=pool.submit(frames,t,pending[i+1],flags)
            row=label_block(cfg,k,t,held,values,nets,device)
            del values
            total+=row["images"]
            accepted+=row["retained"]
            episodes+=row["episodes"]
            live(len(existing)+i+1)
            if time.time()>=float(os.environ["RPL_UNTIL"]):
                break


if __name__=="__main__":
    rank=int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    run(json.loads(Path("rpl.json").read_text()),rank,torch.device("cuda",rank))
