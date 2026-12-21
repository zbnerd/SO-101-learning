"""Offline conditional waypoint proposals. No simulator, approval or actuator interface."""
from pathlib import Path
from hashlib import sha256
import math
import numpy as np
import torch
from torch import nn
from phase09_real_models import RealPolicy, T

ROOT=Path("/kaggle/input")
MODES=("bc_scratch","bc_frozen","act_scratch","act_frozen","diffusion_scratch","diffusion_frozen")
CFG={}


def configure(cfg):
    if cfg["kind"] not in MODES:
        raise ValueError(cfg["kind"])
    CFG.clear()
    CFG.update(cfg)


def pinned(name,expected):
    p,=ROOT.rglob(name)
    if sha256(p.read_bytes()).hexdigest()!=expected:
        raise ValueError(name)
    return p


class Route(nn.Module):
    def __init__(self,kind,transfer):
        super().__init__()
        source=RealPolicy(kind,1)
        self.kind=kind
        self.frozen=transfer
        key="vision" if kind=="act" else "encoder"
        self.image=getattr(source,key)
        if transfer:
            p=pinned(f"real4367_{kind}_bin.pt",CFG["exports"][kind])
            sd=torch.load(p,map_location="cpu",weights_only=True)["state_dict"]
            self.image.load_state_dict({k[len(key)+1:]:v for k,v in sd.items() if k.startswith(key+".")},strict=True)
            self.image.requires_grad_(False)
        self.sensor=nn.Sequential(nn.Linear(64+12*16,128),nn.SiLU(),nn.Linear(128,64))
        self.fuse=nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.LayerNorm(128))
        self.duration=nn.Linear(128,1)
        if kind=="bc":
            self.head=nn.Linear(128,48)
        elif kind=="act":
            self.query=source.queries
            self.decoder=source.decoder
            self.head=source.out
            self.pos=nn.Parameter(torch.randn(1,12,64)*.02)
        else:
            # Keep the native 32-step cosine schedule and the residual noise blocks.
            self.time,self.input,self.blocks,self.out=source.time,source.input,source.blocks,source.out
            self.register_buffer("ab",source.ab)

    def forward(self,b):
        x=self.image((b["rgb"].float()/255.-.5)/.25)
        if self.kind=="act":
            x=x.flatten(2).transpose(1,2)+self.pos
            pooled=x.mean(1)
        else:
            pooled=x
        s=self.sensor(b["state"])
        h=self.fuse(torch.cat((s,pooled),1))
        d=self.duration(h).sigmoid().flatten()
        if self.kind=="bc":
            pred=self.head(h).reshape(-1,1,8,6)
        elif self.kind=="act":
            memory=torch.cat((h.reshape(-1,2,64),x),dim=1)
            pred=self.head(self.decoder(self.query.expand(len(x),-1,-1),memory))[:,None]
        elif self.training:
            t=torch.randint(1,T+1,(len(x),),device=x.device)
            a=self.ab[t,None,None]
            eps=torch.randn_like(b["target"])
            z=a.sqrt()*b["target"]+(1-a).sqrt()*eps
            return RealPolicy._noise(self,h,z,t),d,eps
        else:
            # Reproducible common noise for comparing initializations and epochs.
            gen=torch.Generator(device=x.device).manual_seed(803)
            z=torch.randn(4,8,6,generator=gen,device=x.device).repeat(len(x),1,1)
            context=h.repeat_interleave(4,0)
            for i in range(T,0,-4):
                t=torch.full((len(z),),i,dtype=torch.long,device=x.device)
                a,prev=self.ab[i],self.ab[i-4]
                eps=RealPolicy._noise(self,context,z,t)
                clean=(z-(1-a).sqrt()*eps)/a.sqrt()
                z=prev.sqrt()*clean+(1-prev).sqrt()*eps
            pred=z.reshape(len(x),4,8,6)
        return pred,d,None


def model():
    kind,init=CFG["kind"].split("_")
    return Route(kind,init=="frozen")


def data(index):
    p=pinned("routes.npz",index)
    with np.load(p,allow_pickle=False) as z:
        return tuple([dict(zip(("rgb","state","target","duration"),row))
                      for row in zip(*(torch.from_numpy(z[s+"_"+k]) for k in ("rgb","state","target","duration")),strict=True)]
                     for s in ("train","validation"))


def collate(rows):
    return {k:torch.stack([x[k] for x in rows]) for k in rows[0]}


def forward(net,b):
    pred,d,eps=net(b)
    if eps is not None:
        main=(pred.float()-eps).square().mean()
    else:
        main=(pred.float()-b["target"][:,None]).abs().mean()
    clock=(d.float()-b["duration"]).abs().mean()
    return main+.1*clock,torch.stack((main,clock)),(pred,d)


def score(b,result):
    pred,d=result
    err=(pred-b["target"][:,None]).square().mean((2,3))
    diversity=pred.std(dim=1,unbiased=False).mean((1,2))
    return torch.stack((err.mean(1),err.min(1).values,diversity,30*(d-b["duration"]).abs()),1).tolist()


def report(rows):
    mean,best,div,seconds=np.mean(rows,axis=0).tolist()
    return dict(rmse_rad=math.sqrt(mean),oracle_best_of_k_rmse_rad=math.sqrt(best),
                proposal_sd_rad=div,duration_mae_s=seconds)
