"""Phase 5d. Compare fixed-epoch learning curves on the existing paired 5 Hz cache."""

from pathlib import Path
from time import perf_counter
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import phase05_visual_features as vf

OUT = Path("/kaggle/working/visual_stability")
SEEDS = (43, 44, 45)
EPOCHS = 12
# Each change is measured against dual, with the same seed and batch order.
CONDITIONS = {"dual": ("both", vf.LR, 0.0), "wrist": ("wrist", vf.LR, 0.0),
              "lower_lr": ("both", 0.0003, 0.0), "dropout": ("both", vf.LR, 0.2)}


@torch.no_grad()
def snapshot(model, x, y, train, masks, scale):
    """Re-evaluate Train and Validation at identical weights. Preserve episode dependence."""
    model.eval()
    rows = torch.arange(dist.get_rank(), len(y), 2, device=x.device)
    pred = torch.cat([model(x[r]) for r in rows.split(vf.BATCH)])
    err = ((pred - y[rows]) * scale).double()
    # Both ranks have all images. Each evaluates its unique half, including all validation episodes.
    sums = torch.stack([torch.stack((err[m[rows]].square().sum(), err[m[rows]].abs().sum()))
                        for m in [train, ~train, *masks]])
    dist.all_reduce(sums)
    totals = sums.cpu().numpy()
    if not np.isfinite(totals).all():
        raise ValueError("Nonfinite snapshot")
    sizes = np.array([int(m.sum()) for m in [train, ~train, *masks]])
    rmse = np.sqrt(totals[:,0] / sizes)
    return {"train_rmse":float(rmse[0]),"val_rmse":float(rmse[1]),
            "val_mae":float(totals[1,1]/sizes[1]),"episode_rmse":rmse[2:].tolist(),
            "macro_rmse":float(rmse[2:].mean())}


def fit(key,seed,x,y,train,masks,stats,baseline):
    rank = dist.get_rank()
    views,lr,drop = CONDITIONS[key]
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = vf.VisualProbe("cnn",views)
    if drop:
        model.head = nn.Sequential(*list(model.head.children())[:-1],nn.Dropout(drop),model.head[-1])
    model.to(x.device)
    ddp = DDP(model,device_ids=[rank],broadcast_buffers=False)
    torch.manual_seed(seed+rank)
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=vf.DECAY)
    rows = train.nonzero().flatten()
    g = torch.Generator(device=x.device).manual_seed(seed)
    best, curve, updates = float("inf"), [], 0
    dist.barrier()
    t = perf_counter()
    for epoch in range(1,EPOCHS+1):
        ddp.train()
        order=rows[torch.randperm(len(rows),generator=g,device=x.device)]
        for batch in order.tensor_split(math.ceil(len(rows)/vf.BATCH)):
            ids=batch[rank::2]
            opt.zero_grad(set_to_none=True)
            sse=(ddp(x[ids])-y[ids]).square().sum()
            (sse*2/len(batch)).backward()
            opt.step()
            updates+=1
        val=snapshot(model,x,y,train,masks,stats["target_std"])
        curve.append({"epoch":epoch,**val})
        if val["val_rmse"] < best:
            best, best_epoch=val["val_rmse"],epoch
            weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if rank==0:
            print(key,seed,epoch,"train",round(val["train_rmse"],4),"val",round(val["val_rmse"],4),flush=True)
    duration=perf_counter()-t
    model.load_state_dict(weights)
    vector=nn.utils.parameters_to_vector(model.parameters()).detach()
    ref=vector.clone()
    dist.broadcast(ref,src=0)
    w={"device":torch.cuda.current_device(),"gpu":torch.cuda.get_device_name(),
       "updates":updates,"same_weights":torch.equal(vector,ref),"fit_seconds":duration,
       "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
       "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20}
    workers=[None,None]
    dist.all_gather_object(workers,w)
    assert all(r["same_weights"] and r["updates"]==updates>0 for r in workers)
    if rank!=0:
        return
    series=np.array([[c[k] for k in ("train_rmse","val_rmse","macro_rmse")] for c in curve])
    # Fixed windows chosen before running, independent of the minimum or stopping point.
    early,late=series[3:6].mean(axis=0),series[9:12].mean(axis=0)
    torch.save({"state_dict":weights,"views":views,"dropout":drop,"seed":seed,"epoch":best_epoch,
                "stats":stats,"split_sha256":vf.SPLIT,"cache_sha256":baseline["cache_sha256"],
                "source_sha256":vf.digest(Path(__file__))},OUT/f"{key}_{seed}.pt")
    return {"curve":curve,"best_epoch":best_epoch,"workers":workers,
            "ms_p50_p95":vf.latency(model,x,(~train).nonzero().flatten()),
            "train_change":float(late[0]-early[0]),"val_change":float(late[1]-early[1]),
            "macro_change":float(late[2]-early[2]),"late_val":float(late[1]),
            "median_abs_val_step_4_12":float(np.median(np.abs(np.diff(series[3:,1]))))}


def main():
    rank=int(os.environ["LOCAL_RANK"])
    assert torch.cuda.device_count()==2 and int(os.environ["WORLD_SIZE"])==2
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        x,y,train,ep,stats,baseline=vf.data(torch.device("cuda",rank))
        assert baseline["cache_sha256"]=="2d25a5518687287fe89d06a5e4c5d26ae7101a01361b4d32c7ef7a5bfb6a410b"
        masks=[ep==i for i in ep[~train].unique(sorted=True)]
        sizes=[int(m.sum()) for m in masks]
        assert sizes==[66,82,85,197,70]
        if rank==0:
            OUT.mkdir(exist_ok=True,parents=True)
            runs={}
            result={"source_sha256":vf.digest(Path(__file__)),"encoder_sha256":vf.digest(Path(vf.__file__)),
                    "split_sha256":vf.SPLIT,"cache_sha256":baseline["cache_sha256"],"counts":sizes,
                    "seeds":SEEDS,"epochs":EPOCHS,"batch":vf.BATCH,"weight_decay":vf.DECAY,
                    "conditions":CONDITIONS,"torch":str(torch.__version__),"cuda":torch.version.cuda,
                    "numpy":np.__version__,"runs":runs}
        for seed in SEEDS:
            for key in CONDITIONS:
                trial=fit(key,seed,x,y,train,masks,stats,baseline)
                if rank==0:
                    runs[f"{key}_{seed}"]=trial
                    (OUT/"progress.json").write_text(json.dumps(result,indent=2,allow_nan=False))
                dist.barrier()
        if rank==0:
            fig,axes=plt.subplots(2,4,figsize=(17,8),layout="constrained")
            for col,key in enumerate(CONDITIONS):
                curves=[runs[f"{key}_{seed}"]["curve"] for seed in SEEDS]
                for field,color in (("train_rmse","C0"),("val_rmse","C1")):
                    arr=np.array([[epoch[field] for epoch in curve] for curve in curves])
                    steps=np.arange(1,EPOCHS+1)
                    axes[0,col].plot(steps,arr.mean(0),label=field,color=color)
                    axes[0,col].fill_between(steps,arr.min(0),arr.max(0),color=color,alpha=.17)
                by_ep=np.array([[e["episode_rmse"] for e in curve] for curve in curves]).mean(0)
                for i,n in enumerate(sizes):
                    axes[1,col].plot(steps,by_ep[:,i],label=f"E{i+1} (n={n})")
                axes[0,col].set_title(key+" (mean, min-max)")
                for ax in axes[:,col]:
                    ax.legend(fontsize=8)
                    ax.set(xlabel="Epoch",ylabel="Gripper RMSE")
            fig.savefig(OUT/"stability.png",dpi=140)
            plt.close(fig)
            (OUT/"stability.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
