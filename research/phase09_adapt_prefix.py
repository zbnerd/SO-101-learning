"""9r-e. Read the 9n corpus once, then fit statistics on each Train prefix only."""
import hashlib
import json

import torch

from phase09_adapt import read, scale, policy
from phase09_adapt_design import SIZES


def subsets(device):
    d,desc = scale.read(max(SIZES),device)
    _,_,reference = read("bc_100")
    assert desc==reference
    rows = scale.pick(scale.files("train_a")+scale.files("train_b"),max(SIZES))
    ends = (d["left"]==0).nonzero().flatten()
    assert len(ends)==len(rows)+len(desc["validation"])
    # Rebuild raw histories without referring even to the 100-demo standardization.
    first = torch.cat([torch.zeros_like(ends[:1]),ends[:-1]+1])
    start = torch.repeat_interleave(first,ends-first+1)
    q,a = d["q"],d["a"]
    index = torch.arange(len(q),device=device)[:,None]-torch.arange(1,9,device=device)
    raw = torch.cat([q,(q[:,None]-q[index.maximum(start[:,None])]).flatten(1)],dim=1)
    sx = torch.zeros(2,3,device=device,dtype=torch.float64)
    sxx = sx.clone()
    previous = 0
    for n in SIZES:
        stop = int(ends[n-1])+1
        assert sum(int(r["frames"]) for r in rows[:n])==stop
        assert all(desc["train"][i]==int(r["seed"]) for i,r in enumerate(rows[:n]))
        for images in d["rgb"][previous:stop].split(64):
            f = images.float()/255
            sx += f.sum((0,2,3),dtype=torch.float64)
            sxx += f.square().sum((0,2,3),dtype=torch.float64)
        previous = stop
        pixels = stop*96*128
        mu = sx/pixels
        sd = (sxx/pixels-mu.square()).sqrt()
        sigma = a[:stop].std(0,correction=0)
        y = (a[:stop]-q[:stop])/sigma
        x = raw[:stop]
        stats = dict(mean=x.mean(0),sd=x.std(0,correction=0).clamp_min(1e-8),
                     rgb_mean=mu.float().reshape(1,2,3,1,1),rgb_sd=sd.float().reshape(1,2,3,1,1),
                     action_sd=sigma,diff_mean=y.mean(0),diff_sd=y.std(0,correction=0))
        assert all(torch.isfinite(v).all() for v in stats.values())
        prefix = dict(train=desc["train"][:n],validation=desc["validation"],source=desc["split_sha256"])
        prefix["split_sha256"] = hashlib.sha256(json.dumps(prefix,sort_keys=True).encode()).hexdigest()
        prefix["train_frames"] = stop
        # Remaining Train episodes stay inaccessible to the optimizer and every statistic.
        yield n,dict(d,train=d["train"][:stop],x=(raw-stats["mean"])/stats["sd"],stats=stats),prefix
