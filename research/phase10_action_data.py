"""End-to-end command targets with causal inputs. No grasp or transport success labels."""
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from phase10_full_commands import features
from phase10_full_cache import catalog,pinned,tiles,SPLITS,BLACK,DUPLICATE,USABLE
from phase10_full_batches import Packed,plan


def read(cfg):
    t=catalog(cfg)
    bank=cfg["command_bank"]
    flags=np.load(pinned("full_flags.npy",cfg["flags"]),allow_pickle=False)
    views=np.isin(flags,[DUPLICATE,USABLE])
    with np.load(pinned("train_normalization.npz",bank["stats_sha256"]),allow_pickle=False) as z:
        stats={k:z[k].astype(np.float32) for k in z.files}
    tables=[]
    starts=np.array([t["starts"][a] for _,a,_,_,_ in t["jobs"]])
    for s in range(2):
        entry=bank["counts"][s]
        assert entry["split"]==SPLITS[s]
        with np.load(pinned(SPLITS[s]+"_commands.npz",entry["sha256"]),allow_pickle=False) as z:
            ids=z["anchors"]
            weak=z["candidate"]
        ep=np.searchsorted(t["starts"],ids,side="right")-1
        assert (t["group"][ep]==s).all() and (np.diff(ids)>0).all() and len(ids)==entry["windows"]
        assert (ids>=t["starts"][ep]+8).all() and (ids+7<t["starts"][ep+1]).all()
        block=np.searchsorted(starts,ids,side="right")-1
        assert (block>=0).all() and (block<289).all()
        loc=np.column_stack((block,ids,ids-starts[block],ep,weak)).astype(np.int32)
        parts=np.split(loc,np.searchsorted(block,np.arange(1,289)))
        tables.append(plan(parts,cfg["batch"],0,None if s else cfg["seed"]))
    return t,views,stats,tables


class Sequences(Dataset):
    def __init__(self,t,views,stats,table,rank):
        self.jobs=t["jobs"]
        self.t={k:t[k] for k in ("q","a","starts","tid")}
        self.views=views
        self.stats=stats
        self.rows,self.bounds,_=table
        self.rank=rank
        self.current=-1

    def __len__(self):
        return len(self.bounds)

    def __getitem__(self,step):
        a,b=self.bounds[step]
        r=self.rows[a+self.rank:b:2]
        ids=r[:,1]
        views=self.views[ids]
        x,y=features(self.t,ids)
        rgb=np.zeros((len(r),2,96,128,3),np.uint8)
        for k in np.unique(r[:,0]):
            k=int(k)
            if k!=self.current:
                path,u,v,n,h=self.jobs[k]
                self.job=(Packed(path,h),u,v,n,h)
                self.current=k
                self.last=(-1,None)
            ix=np.flatnonzero(r[:,0]==k)
            loc=r[ix,2]
            for tile in np.unique(loc//64):
                start=tile*64
                if self.last[0]!=start:
                    need=np.zeros(self.job[3],bool)
                    need[start]=True
                    self.last=next(tiles(self.job,need))
                use=ix[loc//64==tile]
                rgb[use]=self.last[1][r[use,2]-start]
        rgb[~views]=0
        assert np.array_equal(rgb.any(axis=(2,3,4)),views)
        s=self.stats
        # 'candidate' is an evaluation stratum. The policy never sees this future label.
        return dict(rgb=rgb,x=(x-s["mean"])/s["sd"],tasks=self.t["tid"][ids].astype(np.int64),
                    y=y/s["action_sd"],views=views,candidate=r[:,4].astype(bool))


def batches(t,views,stats,table,rank,cursor,seed):
    stream=Sequences(t,views,stats,table,rank)
    return DataLoader(stream,batch_size=None,sampler=range(cursor,len(stream)),num_workers=1,
                      multiprocessing_context="spawn",pin_memory=True,prefetch_factor=2,
                      generator=torch.Generator().manual_seed(seed))


def move(batch,device):
    b={k:v.to(device,non_blocking=True) for k,v in batch.items()}
    rgb=b.pop("rgb").permute(0,1,4,2,3).float()
    return ((rgb/255.-.5)/.25,b["x"],b["tasks"],b["views"],b["y"]),b["candidate"]
