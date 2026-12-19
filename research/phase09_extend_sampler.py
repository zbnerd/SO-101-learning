"""Kaggle CPU. Paired Validation-only sampler and causal chunk comparisons, no actuation."""
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from phase09_adapt import h, models, policy, scale, read
from phase09_adapt_roll import restore


def heldout():
    _,_,meta = read("bc_100")
    rows = sorted(scale.files("validation"),key=lambda r:int(r["seed"]))
    assert [int(r["seed"]) for r in rows] == meta["validation"]
    q,a,hist,position,episodes = [],[],[],[],[]
    # Stage one episode at a time on ephemeral disk. Never copy a whole RGB corpus to a GPU.
    shape = (sum(int(r["frames"]) for r in rows),2,96,128,3)
    if shutil.disk_usage("/kaggle/temp").free < np.prod(shape)+512*2**20:
        raise OSError("insufficient cache space")
    images = np.memmap("/kaggle/temp/extend_rgb.u8",mode="w+",dtype=np.uint8,shape=shape)
    offset = 0
    for r in rows:
        path = r["path"]
        assert policy.digest(path) == r["sha256"] == meta["files"][path.name]
        with np.load(path,allow_pickle=False) as f:
            assert np.array_equal(f["action"],f["subcommands"][:,-1])
            q.append(f["q"])
            a.append(f["action"])
            hist.append(scale.episode(q[-1]))
            end = offset + len(q[-1])
            images[offset:end] = f["rgb"]
            offset = end
            position.append(np.arange(len(q[-1])))
            episodes.append(np.full(len(q[-1]),int(r["seed"])))
    q,a,x = [torch.tensor(np.concatenate(values),dtype=torch.float32) for values in (q,a,hist)]
    images.flush()
    assert offset == len(q) == 11053 and x.shape == (11053,54)
    noise = torch.randn(len(q),8,6,generator=torch.Generator().manual_seed(models.NOISE))
    return dict(q=q,a=a,x=x,rgb=torch.from_numpy(images),noise=noise,
                pos=torch.from_numpy(np.concatenate(position)),ep=torch.from_numpy(np.concatenate(episodes)))


def ddpm(net, x, images, y, rng):
    """32 ancestral steps, posterior variance, no action clipping."""
    context = net.condition(x,images)
    assert len(net.ab) == 33
    for i in range(32,0,-1):
        a,prev = net.ab[i],net.ab[i-1]
        alpha = a/prev
        eps = net.noise(context,y,torch.full((len(x),),i,dtype=torch.long))
        y = (y - (1-alpha)*eps/(1-a).sqrt())/alpha.sqrt()
        if i>1:
            sigma = ((1-alpha)*(1-prev)/(1-a)).sqrt()
            y = y + sigma*torch.randn(y.shape,generator=rng)
    return y


def forecast(net, stats, d, ix, steps, rng):
    x = (d["x"][ix]-stats["mean"])/stats["sd"]
    img = d["rgb"][ix].permute(0,1,4,2,3).float()/255
    img = (img-stats["rgb_mean"])/stats["rgb_sd"]
    z = d["noise"][ix]
    pred = ddpm(net,x,img,z,rng) if steps==32 else net.sample(x,img,z,steps)
    return d["q"][ix,None]+(pred*stats["diff_sd"]+stats["diff_mean"])*stats["action_sd"]


def measurements(d, idx, pred):
    assert torch.isfinite(pred).all() and (d["pos"][idx]>0).all()
    target = d["a"][idx]
    err = torch.rad2deg(pred-target)
    prior = d["a"][idx-1,5]
    close = target[:,5]-prior <= -.001
    estimate = pred[:,5]-prior <= -.001
    tp,fp,tn,fn = [(x&y).sum().item() for x,y in
                   ((close,estimate),(~close,estimate),(~close,~estimate),(close,~estimate))]
    return dict(n=len(idx),rmse_deg=err.square().mean().sqrt().item(),
                jaw_deg=err[:,5].square().mean().sqrt().item(),tp=tp,fp=fp,tn=tn,fn=fn,
                false_close=fp/max(1,fp+tn),close_f1=2*tp/max(1,2*tp+fp+fn))


@torch.inference_mode()
def run():
    tic = perf_counter()
    torch.set_num_threads(3)
    d = heldout()
    # Same target times across 1/2/4/8-step application and overlapping estimates.
    # Phase within an 8-frame block cycles instead of always landing at offset zero.
    chunks = torch.arange(0,len(d["a"])-7,16)
    idx = chunks + torch.arange(len(chunks))%8
    idx = idx[d["pos"][idx]>=7]
    assert len(torch.unique(d["ep"][idx])) == 13
    past = idx[:,None]-torch.arange(8)
    assert (d["ep"][past] == d["ep"][idx,None]).all()
    plan = json.loads(Path("extend_plan.json").read_text())
    rows, times = [], []
    for card,values in plan["reuse"].items():
        p, = policy.INPUT.rglob(card)
        for name,digest in values.items():
            net,stats,training = restore("diffusion",p.with_name(name+".pt"),digest,plan["splits"]["17"])["diffusion"]
            assert training["name"] == name
            for steps in (8,4,16,32):
                rng = torch.Generator().manual_seed(models.NOISE+210)
                label = ("DDPM" if steps==32 else "DDIM")+str(steps)
                ids = past.flatten() if steps==8 else idx
                batches = [forecast(net,stats,d,block,steps,rng) for block in ids.split(48)]
                y = torch.cat(batches)
                if steps==8:
                    y = y.view(len(idx),8,8,6)
                    # Each estimate uses a different past/current camera and predicts this same target.
                    current = y[:,torch.arange(8),torch.arange(8)]
                    versions = {"first":current[:,0]}
                    for length in (2,4,8):
                        offset = d["pos"][idx] % length
                        versions[f"chunk{length}"] = current[torch.arange(len(idx)),offset]
                        versions[f"ensemble{length}"] = current[:,:length].mean(1)
                else:
                    versions = {"first":y[:,0]}
                for role,pred in versions.items():
                    rows.append(dict(model=name,sampler=label,application=role,
                                     **measurements(d,idx,pred)))
                latency = []
                for i,one in enumerate(idx[:54].split(1)):
                    start = perf_counter()
                    forecast(net,stats,d,one,steps,rng)
                    if i>=6:
                        latency.append(1000*(perf_counter()-start))
                times.append(dict(model=name,sampler=label,observations=len(latency),
                                  median_ms=np.median(latency),mean_ms=np.mean(latency),
                                  p95_ms=np.percentile(latency,95),maximum_ms=max(latency)))
                print(name,label,rows[-1],times[-1],flush=True)
                h.write("sampler_scores.csv",rows)
                h.write("sampler_latency.csv",times)
    report = dict(seconds=perf_counter()-tic,torch=str(torch.__version__),noise_seed=models.NOISE,
                  post_seed=models.NOISE+210,threads=torch.get_num_threads(),weights=plan["reuse"],
                  cache_bytes=d["rgb"].numel(),validation_episodes=13,points=len(idx),rows=len(rows),stride=16,phase_cycle=8)
    (h.OUT/"sampler.json").write_text(json.dumps(report,indent=2))
    assert len(rows)==40 and len(times)==16


if __name__ == "__main__":
    run()
