"""Candidate action windows in real joint units. No physics labels and no hardware interface."""
import json
from pathlib import Path
import numpy as np
import torch
from phase09_real_models import RealPolicy
from phase10_full_cache import catalog,pinned,sha,SPLITS

OUT=Path("/kaggle/working")


def features(t,anchors):
    ids=np.asarray(anchors,dtype=np.int64)
    lo=ids[:,None]-np.arange(9)
    hi=ids[:,None]+np.arange(8)
    ep=np.searchsorted(t["starts"],ids,side="right")-1
    if np.any(lo[:,-1]<t["starts"][ep]) or np.any(hi[:,-1]>=t["starts"][ep+1]):
        raise ValueError("Window crosses episode")
    task=t["tid"][ids,None]
    if np.any(t["tid"][lo]!=task) or np.any(t["tid"][hi]!=task):
        raise ValueError("Window crosses task")
    q=t["q"][ids]
    x=np.column_stack([q,(q[:,None]-t["q"][lo[:,1:]]).reshape(len(ids),48)])
    return x,t["a"][hi]-q[:,None]


def candidates(q,cmd,low,high):
    # Proposal only. Detect closing from an open state and wait for a reopening command.
    active=None
    ready=False
    for i,jaw in enumerate(cmd[:,5]):
        if jaw>=high:
            if active is not None and i-active>=8 and np.any(np.ptp(q[active:i,:5],axis=0)>0):
                yield active,i
            ready=True
            active=None
        elif ready and jaw<=low:
            active=i
            ready=False


def stage(t,group,limits):
    all_rows=[]
    spans=0
    for e in np.flatnonzero(t["group"]==group):
        s,z=t["starts"][e:e+2]
        b=np.r_[s,s+np.flatnonzero(np.diff(t["tid"][s:z]))+1,z]
        for a,h in zip(b[:-1],b[1:]):
            n=h-a-15
            if n<1:
                continue
            inside=np.zeros(n,bool)
            for u,v in candidates(t["q"][a:h],t["a"][a:h],*limits):
                first=max(u,8)-8
                stop=v-7-8
                if stop>first:
                    inside[first:stop]=True
                    spans+=1
            all_rows.append((np.arange(a+8,h-7),inside))
    ids,weak=(np.concatenate(x) for x in zip(*all_rows))
    assert np.all(np.diff(ids)>0)
    return ids,weak,spans


def normalization(t,ids):
    first=second=0.
    for i in range(0,len(ids),8192):
        anchors=ids[i:i+8192]
        x,y=features(t,anchors)
        vals=np.column_stack([x,t["a"][anchors],y[:,0]]).astype(float)
        first+=vals.sum(0)
        second+=(vals**2).sum(0)
    mu=first/len(ids)
    sd=np.sqrt(np.maximum(second/len(ids)-mu**2,1.e-12))
    return dict(mean=mu[:54],sd=sd[:54],action_sd=sd[54:60],
                diff_mean=mu[60:]/sd[54:60],diff_sd=sd[60:]/sd[54:60])


def initialize(kind,count,what,ck=None):
    model=RealPolicy(kind,count)
    if what=="full":
        model.load_state_dict(ck["model"],strict=True)
    elif what=="vision":
        name="vision" if kind=="act" else "encoder"
        part=getattr(model,name)
        part.load_state_dict({k.split(".",1)[1]:v for k,v in ck["model"].items()
                              if k.startswith(name+".")},strict=True)
        part.requires_grad_(False)
    elif what!="scratch":
        raise ValueError(what)
    return model


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    t=catalog(cfg)
    train=np.repeat(t["group"]==0,t["sizes"])
    low,high=np.quantile(t["a"][train,5],[.25,.75])
    assert high>low
    summary=[]
    for split in (0,1):
        ids,weak,spans=stage(t,split,(low,high))
        if split==0:
            stats=normalization(t,ids)
            np.savez(OUT/"train_normalization.npz",**stats)
        ep=np.searchsorted(t["starts"],ids,side="right")-1
        assert np.all(t["group"][ep]==split)
        name=SPLITS[split]
        path=OUT/(name+"_commands.npz")
        np.savez_compressed(path,anchors=ids.astype(np.int32),candidate=weak)
        summary.append(dict(split=name,windows=len(ids),episodes=len(np.unique(ep)),weak=int(weak.sum()),
                   candidate_spans=int(spans),weak_episodes=len(np.unique(ep[weak])),
                   weak_tasks=len(np.unique(t["tid"][ids[weak]])),sha256=sha(path),bytes=path.stat().st_size))
    torch.manual_seed(803)
    cards=[]
    for kind,h in cfg["checkpoints"].items():
        ck=torch.load(pinned("real4367_"+kind+"_resume.pt",h),map_location="cpu",weights_only=True)
        assert ck["step"]==9793
        for mode in ("scratch","vision","full"):
            model=initialize(kind,len(t["vocab"]),mode,ck)
            cards.append(dict(kind=kind,mode=mode,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                              clean_split=mode=="scratch",compatible=True))
    meta=dict(counts=summary,train_quantiles=[float(low),float(high)],cards=cards,
              stats_sha256=sha(OUT/"train_normalization.npz"),test_windows=0,success_truth=None,
              optimizer_steps=0,units="dataset-native",split=cfg["split"])
    (OUT/"commands.json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


if __name__=="__main__":
    main()
