"""One-pass plans for two ranks, with grouped tile reads and exact, restartable tail sizes."""
from collections import OrderedDict
import json
import hashlib
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from phase10_full_cache import tiles,sha
from phase10_full_label import slot,identity,positions,OUT
from phase10_full_teacher import PSEUDO
from phase10_rpl_bin import collate,sample
from phase10_rpl_train import dump


def spans(n,batch):
    if n<2 or batch<4 or batch%2:
        raise ValueError("Need two nonempty shards")
    starts=list(range(0,n,batch))
    if n-starts[-1]==1:
        starts[-1]-=1
    return list(zip(starts,starts[1:]+[n]))


def plan(records,batch,rank,seed):
    # Pseudo indices are kept in the original episode; no padding or dropping the last example.
    if rank not in (0,1):
        raise ValueError("Invalid rank")
    order=np.arange(len(records))
    if seed is not None:
        gen=np.random.default_rng(seed)
        gen.shuffle(order)
    parts=[]
    for block in order:
        rows=records[block]
        if not len(rows):
            continue
        if seed is not None:
            # Shuffle tiles, then local IDs, keeping adjacent lookups in one compressed tile.
            keys=rows[:,2]//64
            weights=gen.permutation(int(keys.max())+1)[keys]
            rows=rows[np.argsort(weights+gen.random(len(rows)))]
        parts.append(rows)
    if not parts:
        raise ValueError("No eligible images")
    whole=np.concatenate(parts)
    windows=spans(len(whole),batch)
    seen=set()
    episodes=[]
    for a,b in windows:
        seen.update(whole[a:b,3].tolist())
        episodes.append(len(seen))
    return whole,windows,episodes


def index(cfg,t,flags,held,rank):
    records=[[],[]]
    blocks=[]
    for k,job in enumerate(t["jobs"]):
        path=slot(k)
        row=json.loads(path.with_suffix(".json").read_text())
        assert row["block"]==k and row["signature"]==identity(cfg) and row["digest"]==sha(path)
        base,ix,v,ep,g=positions(t,k,flags)
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z["index"],base+ix) and np.array_equal(z["view"],v)
            assert np.array_equal(z["ep"],ep) and np.array_equal(z["split"],g) and (g<2).all()
            use=z["trainable"]
            assert np.array_equal(use,(z["reason"]==PSEUDO)&~np.isin(ep,held))
            assert not (v[use]!=0).any()
            for s in (0,1):
                loc=np.flatnonzero(use&(g==s))
                assert len(loc)==row["eligible"][s]
                records[s].append(np.column_stack((np.full(len(loc),k),loc,ix[loc],ep[loc])).astype(np.int32))
        blocks.append(row)
    inventory=dict(blocks=blocks,images=sum(r["images"] for r in blocks),
                   used=[sum(map(len,group)) for group in records],
                   episodes=[len(np.unique(np.concatenate(group)[:,3])) for group in records],
                   bytes=sum(r["size"] for r in blocks),test=0)
    assert inventory["images"]==sum(cfg["counts"])
    if not rank:
        dump(OUT/"inventory.json",inventory)
    return records,identity([r["digest"] for r in blocks])


class Packed:
    """Buffer only the current compressed block per reader, keeping random seeks off the mount."""
    def __init__(self,path,digest):
        self.path=path
        self.data=path.read_bytes()
        if hashlib.sha256(self.data).hexdigest()!=digest:
            raise ValueError("RGB payload changed")

    def stat(self):
        return self.path.stat()

    def open(self,mode):
        self.pos=0
        return nullcontext(self)

    def read(self,n):
        self.pos+=n
        return self.data[self.pos-n:self.pos]

    def tell(self):
        return self.pos

    def seek(self,pos):
        self.pos=pos


class Batches(Dataset):
    def __init__(self,jobs,rows,bounds,rank):
        self.jobs=jobs
        self.rows=rows
        self.bounds=bounds
        self.rank=rank
        self.block=-1
        self.cache=OrderedDict()

    def __len__(self):
        return len(self.bounds)

    def __getitem__(self,step):
        a,b=self.bounds[step]
        result=[]
        for k,p,i,ep in self.rows[a+self.rank:b:2]:
            k,p,i=map(int,(k,p,i))
            if self.block!=k:
                self.cache.clear()
                with np.load(slot(k),allow_pickle=False) as arr:
                    self.bits=arr["mask"]
                path,a,z,n,h=self.jobs[k]
                self.job=(Packed(path,h),a,z,n,h)
                self.block=k
            key=i//64
            if key not in self.cache:
                need=np.zeros(self.jobs[k][3],bool)
                need[i]=True
                start,decoded=next(tiles(self.job,need))
                assert start==64*key
                self.cache[key]=decoded
                if len(self.cache)>2:
                    self.cache.popitem(last=False)
            rgb=self.cache[key][i%64,0]
            mask=np.unpackbits(self.bits[p]).reshape(96,128).astype(bool)
            result.append(sample(rgb,mask))
        return collate(result)


def loader(jobs,table,rank,cursor,seed):
    rows,bounds,_=table
    dataset=Batches(jobs,rows,bounds,rank)
    return DataLoader(dataset,batch_size=None,sampler=range(cursor,len(dataset)),
                      num_workers=1,prefetch_factor=3,pin_memory=True,
                      generator=torch.Generator().manual_seed(seed),multiprocessing_context="spawn")
