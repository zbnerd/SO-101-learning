"""Kaggle Draft. Compare seven BC regressors at identical anchors, on two T4s."""
import json
import math
import os
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

import phase06_bc_models as bc
from phase06_bc_models import api, vf

OUT = Path("/kaggle/working/bc_gpu")
CHECK = "63b5bfe69c3e6ce77a8daf381fe00c1252dcc167a1efb3df0599e42051d36ede"
SEEDS = (43,44,45)
BATCH, EPOCHS, PATIENCE = 128, 20, 4
LR, DECAY = 1e-3, 1e-4


def inputs(device):
    check, = api.ROOT.rglob("bc_check.json")
    assert api.digest(check) == CHECK
    audit = json.loads(check.read_text())
    assert audit["source_sha256"] == api.digest(Path(bc.__file__))
    assert audit["encoder_sha256"] == api.digest(Path(vf.__file__))
    x,y,tr,ep,rgb,stats = bc.load_data(device)
    assert len(tr) == 4317 and int(tr.sum()) == 3827
    sd,mu = stats["rgb_sd"].to(device), stats["rgb_mean"].to(device)
    images = (rgb-mu)/sd
    net = bc.backbone(device)
    start = perf_counter()
    # Each sample belongs to exactly one rank, including the last odd sample.
    z = torch.zeros(len(x),2,256,device=device)
    for idx in torch.arange(device.index,len(x),2,device=device).split(64):
        z[idx] = bc.frozen_features(net,rgb[idx])
    dist.all_reduce(z)
    assert torch.isfinite(z).all()
    elapsed = perf_counter()-start
    return dict(x=x,y=y,tr=tr,ep=ep,rgb=rgb,stats=stats,images=images,net=net,
                embeddings=z,feature_seconds=elapsed,sd=sd,mu=mu,audit=audit)


def forward(model, x, visual, idx):
    return model(x[idx],None if visual is None else visual[idx])


@torch.no_grad()
def snapshot(model, data, visual):
    model.eval()
    x,y,tr,ep = (data[k] for k in ("x","y","tr","ep"))
    # Disjoint rows on each rank and fixed weights for both Train and Validation.
    diff = torch.zeros_like(y)
    for idx in torch.arange(dist.get_rank(),len(y),2,device=x.device).split(BATCH):
        diff[idx] = forward(model,x,visual,idx)-y[idx]
    dist.all_reduce(diff)
    assert torch.isfinite(diff).all()
    err = diff.double()
    val = err[~tr]
    groups = ep[~tr]
    per_ep = torch.stack([val[groups==i].square().mean().sqrt() for i in groups.unique(sorted=True)])
    joint = val.square().mean(0).sqrt().cpu()*data["stats"]["action_sd"]
    return dict(train_rmse=err[tr].square().mean().sqrt().item(),
                val_rmse=val.square().mean().sqrt().item(), val_mae=val.abs().mean().item(),
                macro_rmse=per_ep.mean().item(), episode_rmse=per_ep.tolist(),
                arm_rmse=val[:,:5].square().mean().sqrt().item(),
                gripper_rmse=val[:,5].square().mean().sqrt().item(), joint_raw_rmse=joint.tolist())


@torch.no_grad()
def latency(name, model, data):
    model.eval()
    times = []
    kind = bc.CONFIGS[name][1]
    for idx in (~data["tr"]).nonzero().flatten()[:230].cpu().tolist():
        x = data["x"][idx:idx+1]
        pair = data["rgb"][idx:idx+1]
        torch.cuda.synchronize()
        start = perf_counter()
        if kind == "yolo":
            vis = bc.frozen_features(data["net"],pair)
        elif kind is not None:
            vis = (pair-data["mu"])/data["sd"]
        else:
            vis = None
        model(x,vis)
        torch.cuda.synchronize()
        times.append((perf_counter()-start)*1000)
    return np.percentile(times[30:],[50,95]).tolist()


def fit(name,seed,data):
    rank = dist.get_rank()
    x,y,tr = data["x"],data["y"],data["tr"]
    visual = bc.select_input(name,data["images"],data["embeddings"])
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = bc.Policy(name).to(x.device)
    nparams = sum(p.numel() for p in model.parameters())
    assert nparams == data["audit"]["models"][name]["parameters"]
    ddp = DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False)
    opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=DECAY)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    rows = tr.nonzero().flatten()
    best, trace, updates = float("inf"), [], 0
    dist.barrier()
    start = perf_counter()
    for epoch in range(1,EPOCHS+1):
        ddp.train()
        order = rows[torch.randperm(len(rows),generator=generator,device=x.device)]
        for batch in order.tensor_split(math.ceil(len(rows)/BATCH)):
            idx = batch[rank::2]
            opt.zero_grad(set_to_none=True)
            diff = forward(ddp,x,visual,idx)-y[idx]
            # DDP averages two gradients. Use the actual global batch, including odd sizes.
            (diff.square().sum()*(2/(6*len(batch)))).backward()
            nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0,error_if_nonfinite=True)
            opt.step()
            updates += 1
        m = snapshot(model,data,visual)
        trace.append(dict(epoch=epoch,**m))
        if rank == 0:
            print(f"{name} {seed} epoch={epoch} train={m['train_rmse']:.6f} val={m['val_rmse']:.6f}",flush=True)
        if m["val_rmse"] < best:
            best, selected = m["val_rmse"],epoch
            weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-selected >= PATIENCE:
            break
    seconds = perf_counter()-start
    model.load_state_dict(weights,strict=True)
    v = nn.utils.parameters_to_vector(model.parameters()).detach()
    other = v.clone()
    dist.broadcast(other,src=0)
    worker = dict(device=torch.cuda.current_device(),gpu=torch.cuda.get_device_name(),
                  updates=updates,fit_seconds=seconds,same_weights=torch.equal(v,other),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    workers = [None,None]
    dist.all_gather_object(workers,worker)
    assert all(w["same_weights"] and w["updates"]==len(trace)*30 for w in workers)
    if rank == 0:
        torch.save(dict(state_dict=weights,name=name,seed=seed,epoch=selected,stats=data["stats"],
                        check_sha256=CHECK,baseline_sha256=bc.BASELINE,split_sha256=vf.SPLIT),
                   OUT/f"{name}_{seed}.pt")
        return dict(parameters=nparams,best_epoch=selected,curve=trace,workers=workers,
                    ms_p50_p95=latency(name,model,data))


def summarize(report):
    runs = report["runs"]
    fig, axes = plt.subplots(2,4,figsize=(16,8),layout="constrained")
    means = {}
    for ax,name in zip(axes.flat,bc.CONFIGS):
        best = []
        for i,seed in enumerate(SEEDS):
            rec = runs[f"{name}_{seed}"]
            trace = rec["curve"]
            best.append(trace[rec["best_epoch"]-1])
            for key,color in (("train_rmse","C0"),("val_rmse","C1")):
                ax.plot([row["epoch"] for row in trace],[row[key] for row in trace],
                        color=color,alpha=.75,label=key if i==0 else None)
        means[name] = {k:float(np.mean([row[k] for row in best]))
                       for k in ("val_rmse","val_mae","macro_rmse","arm_rmse","gripper_rmse")}
        ax.set(title=name,xlabel="Epoch",ylabel="Action RMSE")
        ax.legend(fontsize=8)
    ax = axes.flat[-1]
    ax.barh(list(means),[v["val_rmse"] for v in means.values()])
    ax.axvline(report["ridge_h8_val"],color="black",ls="--",label="Ridge H8")
    ax.set_title("Validation RMSE | seed mean")
    ax.legend(fontsize=8)
    fig.savefig(OUT/"bc_learning.png",dpi=145)
    plt.close(fig)
    report["seed_means"] = means
    report["neural_candidate"] = min(means,key=lambda k:means[k]["val_rmse"])
    print("Validation only",means,flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == torch.cuda.device_count() == 2
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        start = perf_counter()
        data = inputs(torch.device("cuda",rank))
        print("Worker",rank,torch.cuda.get_device_name(),"rows",len(data["x"]),flush=True)
        if rank == 0:
            OUT.mkdir(parents=True,exist_ok=True)
            path, = api.ROOT.rglob("bc_baselines.json")
            base = json.loads(path.read_text())
            report = dict(source_sha256=api.digest(Path(__file__)),check_sha256=CHECK,
                          baseline_sha256=bc.BASELINE, split_sha256=vf.SPLIT,frames=base["frames"],
                          ridge_h8_val=base["scores"]["ridge_h8"]["validation"]["rmse"],
                          configs=bc.CONFIGS,seeds=SEEDS,batch=BATCH,epochs=EPOCHS,patience=PATIENCE,
                          lr=LR,weight_decay=DECAY,clip_norm=1.0,torch=str(torch.__version__),
                          cuda=torch.version.cuda,numpy=np.__version__,feature_seconds=data["feature_seconds"],
                          ultralytics=api.VERSION,runs={})
        for seed in SEEDS:
            for name in bc.CONFIGS:
                trial = fit(name,seed,data)
                if rank == 0:
                    report["runs"][f"{name}_{seed}"] = trial
                    (OUT/"progress.json").write_text(json.dumps(report,allow_nan=False))
                dist.barrier()
        if rank == 0:
            report["seconds_before_plot"] = perf_counter()-start
            summarize(report)
            (OUT/"bc_gpu.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
