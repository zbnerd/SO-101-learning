"""Episode-disjoint, nested simulation splits. Actual command endpoints in radians."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path("/kaggle/input")
OUT=Path("/kaggle/working")
SIZES=(50,100,500,1000,5000)
SEED=43


def pick(rows,n):
    """Deterministic round robin. A smaller training set is always a prefix."""
    valid=sorted((x for x in rows if int(x["accepted"])),key=lambda x:int(x["seed"]))
    keys=[int(x["seed"]) for x in valid]
    if len(keys)!=len(set(keys)) or len(valid)<n:
        raise ValueError("duplicate episodes or insufficient strict successes")
    groups=[[r for r in valid if r["shape"]==k] for k in ("round_bin","square_bin")]
    rng=np.random.default_rng(SEED)
    for group in groups:
        rng.shuffle(group)
    if sum(map(len,groups))!=len(valid):
        raise ValueError("unknown bin type")
    order=[]
    for i in range(max(map(len,groups))):
        for group in groups:
            if i<len(group):
                order.append(group[i])
    return order[:n]


def episode(q):
    i=np.arange(len(q))[:,None]
    prior=q[np.maximum(i-np.arange(1,9),0)]
    return np.concatenate([q,(q[:,None]-prior).reshape(len(q),48)],axis=1)


def files(name):
    path,=ROOT.rglob("expert_"+name+".csv")
    with path.open() as f:
        return [dict(r,path=path.with_name(r["file"])) for r in csv.DictReader(f) if int(r["accepted"])]


def read(n,device,probe=False):
    import torch
    import phase09_models as models
    if probe:
        rows=files("probe")
        train=pick(rows,len(rows))[:n]
        val=pick(rows,len(rows))[n:]
    else:
        train=pick(files("train_a")+files("train_b"),n)
        val=sorted(files("validation"),key=lambda r:int(r["seed"]))
    rows=train+val
    assert train and val and len({x["seed"] for x in rows})==len(rows)
    assert len({x["poses"] for x in rows})==len(rows)
    assert all(int(r["home"]) and int(r["physical"]) and int(r["strict"]) for r in rows)
    desc={k:[int(r["seed"]) for r in group] for k,group in [("train",train),("validation",val)]}
    desc["files"]={r["file"]:r["sha256"] for r in rows}
    desc["split_sha256"]=hashlib.sha256(json.dumps(desc,sort_keys=True).encode()).hexdigest()
    lens=[int(x["frames"]) for x in rows]
    rgb=torch.empty((sum(lens),2,96,128,3),device=device,dtype=torch.uint8)
    q,a,x,left=[],[],[],[]
    offset=0
    for length,row in zip(lens,rows,strict=True):
        assert models.vf.digest(row["path"])==row["sha256"]
        with np.load(row["path"],allow_pickle=False) as f:
            assert f["q"].shape==f["action"].shape==(length,6)
            assert np.array_equal(f["action"],f["subcommands"][:,-1])
            assert np.allclose(f["timestamp"],np.arange(length)*.0333334,atol=1e-8,rtol=0)
            q.append(f["q"])
            x.append(episode(q[-1]))
            a.append(f["action"])
            left.append(np.arange(length-1,-1,-1))
            rgb[offset:offset+length].copy_(torch.from_numpy(f["rgb"]))
            offset+=length
    count=sum(lens[:n])
    q,a,x,left=map(np.concatenate,(q,a,x,left))
    assert np.isfinite(x).all() and np.isfinite(a).all()
    # Accumulate pixel moments without a full float copy of the camera stream.
    total=torch.zeros((2,3),device=device,dtype=torch.float64)
    squares=total.clone()
    for batch in rgb[:count].split(128):
        y=batch.float()/255
        total+=y.sum((0,2,3),dtype=torch.float64)
        squares+=y.square().sum((0,2,3),dtype=torch.float64)
    pixels=count*96*128
    mu=total/pixels
    sigma=(squares/pixels-mu.square()).sqrt()
    scale=a[:count].std(0)
    assert (scale>0).all() and (sigma>0).all()
    residual=(a[:count]-q[:count])/scale
    def f32(v):
        return torch.as_tensor(v,dtype=torch.float32,device=device)
    stats=dict(mean=f32(x[:count].mean(0)),sd=f32(x[:count].std(0).clip(1.e-8)),
               rgb_mean=f32(mu).reshape(1,2,3,1,1),rgb_sd=f32(sigma).reshape(1,2,3,1,1),
               action_sd=f32(scale),diff_mean=f32(residual.mean(0)),diff_sd=f32(residual.std(0)))
    assert (stats["diff_sd"]>0).all()
    # Keep Validation draws independent of the number of preceding Train frames.
    noise=torch.cat([torch.randn(k,8,6,generator=torch.Generator().manual_seed(seed))
                     for k,seed in ((count,models.NOISE+1),(len(q)-count,models.NOISE))])
    data=dict(x=(f32(x)-stats["mean"])/stats["sd"],q=f32(q),a=f32(a),rgb=rgb,stats=stats,
              left=torch.as_tensor(left,device=device),offset=torch.arange(8,device=device),
              ab=models.dp.schedule(device),noise=noise.to(device),train=torch.arange(count,device=device),
              val=torch.arange(count,len(q),device=device))
    desc.update(train_frames=count,validation_frames=len(q)-count,units="rad",channels=["top","wrist"])
    return data,desc


def check():
    """Forward/gradient and boundary checks. No optimizer or weight update."""
    import torch
    import phase09_models as models
    torch.set_num_threads(2)
    d,desc=read(3,"cpu",probe=True)
    ends=torch.where(d["left"]==0)[0]
    idx=torch.cat([ends,ends[:-1]+1])
    y,valid=models.targets(d,idx)
    assert valid[:len(ends)].sum()==len(ends) and (y[~valid]==0).all()
    scores={}
    for kind in models.CONFIG["video"]:
        net=models.make("video",kind)
        loss=models.losses(net,kind,d,idx)
        assert torch.isfinite(loss).all()
        loss.mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        out=models.predict(net.eval(),kind,d,idx,d["stats"])
        assert out.shape==(len(idx),6) and torch.isfinite(out).all()
        scores[kind]=dict(shape=list(out.shape),finite=True)
    (OUT/"scale_check.json").write_text(json.dumps(dict(split=desc,checks=scores),indent=2))


if __name__=="__main__":
    check()
