"""A single pass over eligible real RGB. For each image draw three Train-only simulation views."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import phase10_full_label as label
from phase10_full_cache import catalog,pinned,sha
from phase10_full_batches import Batches,plan
from phase10_mix_data import paired_renderings,load_bank,sample,collate


def setup(cfg):
    t=catalog(cfg)
    index=pinned("inventory.json",cfg["inventory"])
    blocks=json.loads(index.read_text())["blocks"]
    lab=index.parent/"labels"
    assert len(blocks)==len(t["jobs"])==289
    data=[[],[]]
    for k,b in enumerate(blocks):
        path=lab/f"pseudo-{k:03d}.npz"
        assert b["block"]==k and b["digest"]==sha(path)
        with np.load(path,allow_pickle=False) as z:
            group,ep,ok=z["split"],z["ep"],z["trainable"]
            assert np.array_equal(t["group"][ep],group) and (group<2).all()
            assert (z["view"][ok]==0).all() and (z["reason"][ok]==8).all()
            index=z["index"]
            a,end=t["jobs"][k][1:3]
            assert ((a<=ep)&(ep<end)).all()
            assert ((t["starts"][ep]<=index)&(index<t["starts"][ep+1])).all()
            assert len(np.unique(index[ok]))==int(ok.sum())
            for split in range(2):
                use=np.flatnonzero(ok&(group==split))
                assert len(use)==b["eligible"][split]
                loc=index[use]-t["starts"][a]
                data[split].append(np.column_stack((np.full(len(use),k),use,loc,ep[use])).astype(np.int32))
    tables=[plan(data[0],cfg["batch"]//4,0,cfg["seed"]),plan(data[1],cfg["val_batch"],0,None)]
    assert [len(t[0]) for t in tables]==[1186545,125507]
    assert [t[2][-1] for t in tables]==[2084,215]
    bank=pinned("bank.csv",cfg["bank"])
    return t["jobs"],tables,lab,bank


def draws(a,b,rank):
    return [3*j+i for j in range(a+rank,b,2) for i in range(3)]


class Stream(Batches):
    def __init__(self,jobs,table,rank,labels,bank,seed):
        super().__init__(jobs,table[0],table[1],rank)
        self.labels=labels
        self.bank=bank
        self.seed=seed
        self.cycle=-1

    def view(self,i):
        cycle,offset=divmod(i,2000)
        if self.cycle!=cycle:
            if self.cycle==-1:
                keys=[r[2] for r in paired_renderings(self.bank)]
                assert len(set(keys))==2000
                store=load_bank(self.bank,set(keys))
                self.sim=[(store[k][0].numpy(),store[k][3][0].numpy().astype(np.uint8)) for k in keys]
            self.order=np.random.default_rng([self.seed,cycle]).permutation(2000)
            self.cycle=cycle
        img,mask=self.sim[self.order[offset]]
        # No extra geometry is claimed. Apply the same sampled crop transform to both channels.
        angle,scale,dx,dy,gain,bias=np.random.default_rng([self.seed,i,17]).uniform(
            [-6,.92,-5,-4,.90,-8],[6,1.08,5,4,1.10,8])
        mat=cv2.getRotationMatrix2D((63.5,47.5),angle,scale)
        mat[:,2]+=(dx,dy)
        y=cv2.warpAffine(mask,mat,(128,96),flags=cv2.INTER_NEAREST)
        if not y.any():
            x,y=img,mask
        else:
            x=cv2.warpAffine(img,mat,(128,96),borderMode=cv2.BORDER_CONSTANT)
        x=cv2.addWeighted(x,gain,x,0.,bias)
        return sample(x,y.astype(bool))

    def __getitem__(self,step):
        # The inherited decoder resolves its read-only mask directory inside each spawned worker.
        cv2.setNumThreads(1)
        label.LAB=self.labels
        real=super().__getitem__(step)
        if self.bank is None:
            return real
        a,b=self.bounds[step]
        extra=collate([self.view(i) for i in draws(a,b,self.rank)])
        n=len(real["img"])
        assert len(extra["img"])==3*n
        extra["batch_idx"]+=n
        return {k:torch.cat((real[k],extra[k])) for k in real}


def batches(jobs,table,rank,labels,bank,seed,start):
    source=Stream(jobs,table,rank,labels,bank,seed)
    return DataLoader(source,batch_size=None,sampler=range(start,len(source)),num_workers=1,
                      multiprocessing_context="spawn",prefetch_factor=3,pin_memory=True,
                      generator=torch.Generator().manual_seed(seed))
