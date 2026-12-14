"""Phase 5c. Small image encoders for a gripper observation probe on Kaggle T4 x2."""

from hashlib import file_digest
import json
import math
import os
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, distributed as dist
from torch.nn.parallel import DistributedDataParallel

OUT = Path("/kaggle/working/visual_features")
SEED, BATCH, EPOCHS, PATIENCE = 42, 128, 20, 4
LR, DECAY = 0.001, 0.0001
SPLIT = "f2fb0ee9e5976490b52785e07d68c44977c948f1268cfab483ebae6a1f8b0dfd"
VIEWS = {"overhead": [0], "wrist": [1], "both": [0, 1]}
CONFIGS = [("cnn", v) for v in VIEWS] + [("resnet", "both"), ("vit", "both")]


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


class ConvBlock(nn.Module):
    def __init__(self, c, residual):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(c,c,3,padding=1,bias=False), nn.GroupNorm(4,c), nn.SiLU(),
                                    nn.Conv2d(c,c,3,padding=1,bias=False), nn.GroupNorm(4,c))
        self.residual = residual

    def forward(self, x):
        branch = self.layers(x)
        return nn.functional.silu(branch+x if self.residual else branch)


class PatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(3,64,16,stride=16)
        self.pos = nn.Parameter(torch.randn(1,48,64)*0.02)
        self.blocks = nn.Sequential(*[nn.TransformerEncoderLayer(
            64,4,128,dropout=0.0,activation="gelu",batch_first=True,norm_first=True) for _ in range(2)])
        self.norm = nn.LayerNorm(64)

    def forward(self, x):
        tokens = self.patches(x).flatten(2).transpose(1,2)
        return self.norm(self.blocks(tokens+self.pos)).mean(1)


class VisualProbe(nn.Module):
    def __init__(self, family, views):
        super().__init__()
        self.register_buffer("views", torch.tensor(VIEWS[views]))
        if family == "vit":
            self.encoder = PatchEncoder()
        else:
            layers = []
            for inc,outc in ((3,16),(16,32),(32,64)):
                layers.extend([nn.Conv2d(inc,outc,3,stride=2,padding=1,bias=False),
                               nn.GroupNorm(4,outc),nn.SiLU(),ConvBlock(outc,family=="resnet")])
            self.encoder = nn.Sequential(*layers,nn.AdaptiveAvgPool2d((3,4)),nn.Flatten(),nn.Linear(768,64))
        self.head = nn.Sequential(nn.Linear(len(VIEWS[views])*64,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self, images):
        x = images.index_select(1,self.views)
        embeddings = self.encoder(x.flatten(0,1))
        return self.head(embeddings.reshape(len(x),-1)).squeeze(-1)


def data(device):
    report_path, = Path("/kaggle/input").rglob("visual_baselines.json")
    baseline = json.loads(report_path.read_text())
    cache = report_path.with_name("paired_5hz.npz")
    assert baseline["split_sha256"] == SPLIT and digest(cache)==baseline["cache_sha256"]
    with np.load(cache, allow_pickle=False) as p:
        x = torch.from_numpy(p["images"]).to(device).permute(0,1,4,2,3).float()/255
        y = torch.tensor(p["gripper"],device=device,dtype=torch.float32)
        train = torch.tensor(p["train"],device=device,dtype=torch.bool)
        ep = torch.tensor(p["episode"],device=device,dtype=torch.long)
    assert x.shape==(len(y),2,3,96,128) and len(y)==len(ep)
    assert train.sum().item()==baseline["train"] and (~train).sum().item()==baseline["validation"]
    assert not torch.isin(ep[train],ep[~train]).any()
    sd, mu = torch.std_mean(x[train],dim=(0,3,4),correction=0,keepdim=True)
    sy, my = torch.std_mean(y[train],correction=0)
    if torch.any(sd<=0) or sy<=0:
        raise ValueError("Constant training channel or target")
    stats = {"rgb_mean":mu.flatten().tolist(),"rgb_std":sd.flatten().tolist(),
             "target_mean":my.item(),"target_std":sy.item()}
    return (x-mu)/sd, (y-my)/sy, train, ep, stats, baseline


@torch.no_grad()
def measure(net,x,y,rows,ep,scale):
    net.eval()
    errors = torch.cat([net(x[r])-y[r] for r in rows.split(BATCH)])*scale
    if not torch.isfinite(errors).all():
        raise ValueError("Nonfinite predictions")
    groups=ep[rows]
    per_ep = torch.stack([errors[groups==e].square().mean().sqrt() for e in groups.unique()])
    return {"rmse":errors.square().mean().sqrt().item(),"mae":errors.abs().mean().item(),
            "mean_episode_rmse":per_ep.mean().item()}


@torch.no_grad()
def latency(net,x,rows):
    net.eval()
    times=[]
    for i in range(230):
        inp=x[rows[i%len(rows)].view(1)]
        torch.cuda.synchronize()
        t0=perf_counter()
        net(inp)
        torch.cuda.synchronize()
        times.append((perf_counter()-t0)*1000)
    return np.percentile(times[30:],[50,95]).tolist()


def train_one(family,view,x,y,train,ep,stats,baseline):
    rank = dist.get_rank()
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    model = VisualProbe(family,view).to(x.device)
    ddp = DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False)
    opt = torch.optim.AdamW(ddp.parameters(),lr=LR,weight_decay=DECAY)
    rows = train.nonzero().flatten()
    val = (~train).nonzero().flatten()
    scale = stats["target_std"]
    generator = torch.Generator(device=x.device).manual_seed(SEED)
    best, curve, updates = float("inf"), [], 0
    dist.barrier()
    t0=perf_counter()
    for epoch in range(1,EPOCHS+1):
        ddp.train()
        shuffled=rows[torch.randperm(len(rows),generator=generator,device=x.device)]
        total=torch.zeros((),device=x.device)
        for batch in shuffled.tensor_split(math.ceil(len(rows)/BATCH)):
            idx=batch[rank::2]
            assert len(idx)>0
            opt.zero_grad(set_to_none=True)
            sse = (ddp(x[idx])-y[idx]).square().sum()
            (sse*(2/len(batch))).backward()
            opt.step()
            total+=sse.detach()
            updates+=1
        dist.all_reduce(total)
        # Rank 0 evaluates the full fixed Validation set, then shares its score.
        score=torch.zeros((),device=x.device)
        if rank==0:
            metrics=measure(model,x,y,val,ep,scale)
            score.fill_(metrics["rmse"])
            item={"epoch":epoch,"train_online_rmse":float((total/len(rows)).sqrt().item()*scale),
                  "validation":metrics}
            curve.append(item)
            print(family,view,item,flush=True)
        dist.broadcast(score,src=0)
        if score.item()<best:
            best=score.item()
            best_epoch=epoch
            weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch>=PATIENCE:
            break
    torch.cuda.synchronize()
    duration=perf_counter()-t0
    model.load_state_dict(weights)
    vector=nn.utils.parameters_to_vector(model.parameters()).detach()
    ref=vector.clone()
    dist.broadcast(ref,src=0)
    worker={"device":torch.cuda.current_device(),"gpu":torch.cuda.get_device_name(),
            "updates":updates,"identical":torch.equal(ref,vector),"fit_seconds":duration,
            "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
            "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20}
    workers=[None,None]
    dist.all_gather_object(workers,worker)
    assert all(w["identical"] and w["updates"]==updates>0 for w in workers)
    if rank==0:
        train_metrics=measure(model,x,y,rows,ep,scale)
        result={"family":family,"views":view,"parameters":vector.numel(),"workers":workers,
                "best_epoch":best_epoch,"curve":curve,"train":train_metrics,"validation":curve[best_epoch-1]["validation"],
                "ms_p50_p95":latency(model,x,val)}
        torch.save({"state_dict":weights,"family":family,"views":view,"stats":stats,"epoch":best_epoch,
                    "split_sha256":SPLIT,"cache_sha256":baseline["cache_sha256"],
                    "source_sha256":digest(Path(__file__))},OUT/f"{family}_{view}.pt")
        return result


def main():
    rank=int(os.environ["LOCAL_RANK"])
    if torch.cuda.device_count()!=2 or int(os.environ["WORLD_SIZE"])!=2:
        raise RuntimeError("Select GPU T4 x2 in the Kaggle Draft")
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        print("Worker",rank,torch.cuda.get_device_name(),flush=True)
        start=perf_counter()
        x,y,train,ep,stats,baseline=data(torch.device("cuda",rank))
        if rank==0:
            OUT.mkdir(parents=True,exist_ok=True)
            results={}
            report={"source_sha256":digest(Path(__file__)),"split_sha256":SPLIT,
                    "baseline":baseline,"stats":stats,"candidates":results,"torch":str(torch.__version__),
                    "cuda":torch.version.cuda,"numpy":np.__version__,"seed":SEED,"batch":BATCH,"lr":LR,
                    "weight_decay":DECAY,"epochs":EPOCHS,"patience":PATIENCE}
        for family,view in CONFIGS:
            value=train_one(family,view,x,y,train,ep,stats,baseline)
            if rank==0:
                results[f"{family}_{view}"]=value
                (OUT/"visual_progress.json").write_text(json.dumps(report,indent=2,allow_nan=False))
            dist.barrier()
        if rank==0:
            report["best_neural_validation"]=min(results,key=lambda k:results[k]["validation"]["rmse"])
            report["seconds_before_plot"]=perf_counter()-start
            fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
            for ax,(key,result) in zip(axes.flat,results.items()):
                curve=result["curve"]
                steps=[c["epoch"] for c in curve]
                ax.plot(steps,[c["train_online_rmse"] for c in curve],label="Train")
                ax.plot(steps,[c["validation"]["rmse"] for c in curve],label="Validation")
                ax.axhline(baseline["metrics"][result["views"]]["validation"]["rmse"],ls=":",label="Ridge")
                ax.set(title=key,xlabel="Epoch",ylabel="Gripper RMSE")
                ax.legend()
            axes.flat[-1].axis("off")
            fig.savefig(OUT/"visual_learning.png",dpi=140)
            plt.close(fig)
            (OUT/"visual_features.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
            print("Validation only",report["best_neural_validation"],flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
