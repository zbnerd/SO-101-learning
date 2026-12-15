"""Kaggle web Draft only. Small ACT and ablations with two T4s, no Test split."""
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

import phase07_act as act
from phase07_act import chunks, vf

OUT = Path("/kaggle/working/act_gpu")
CHECK = "227eed43a5f187cf69dc7dd43425464ff1062b3718fcc6163a4d4fef55a7c28c"
SEEDS = (43,44,45)
BATCH, EPOCHS, PATIENCE = 128, 14, 4
LR, WD = 0.0005, 0.0001


@torch.no_grad()
def snapshot(net,d):
    # Inference sees no future labels. Reassemble both ranks before temporal averaging.
    net.eval()
    pred = torch.zeros_like(d["target"][:,:net.k]).contiguous()
    for idx in torch.arange(dist.get_rank(),len(pred),2,device=pred.device).split(BATCH):
        pred[idx] = net(d["x"][idx], d["images"][idx] if net.views else None)[0]
    dist.all_reduce(pred)
    assert torch.isfinite(pred).all()
    p = pred.cpu().numpy().astype(np.float64)
    tr = d["train_cpu"]
    def scores(mask,ensemble):
        return chunks.measure(p[mask],d["truth"][mask],d["mask"][mask],d["origin"][mask],
                              d["ep"][mask],d["frame"][mask],ensemble)
    result = dict(train_rmse=scores(tr,False)["rmse"],validation=scores(~tr,False))
    if net.k>1:
        result["ensemble"] = scores(~tr,True)
    return result


@torch.no_grad()
def benchmark(net,d):
    net.eval()
    times = []
    for i in np.flatnonzero(~d["train_cpu"])[:130]:
        x = d["x"][i:i+1]
        im = d["images"][i:i+1] if net.views else None
        torch.cuda.synchronize()
        t = perf_counter()
        net(x,im)
        torch.cuda.synchronize()
        times.append(1000*(perf_counter()-t))
    return np.percentile(times[30:],[50,95]).tolist()


def fit(name,seed,d):
    device,rank = d["x"].device,dist.get_rank()
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = act.ACT(name).to(device)
    assert sum(p.numel() for p in net.parameters())==d["audit"]["models"][name]["parameters"]
    ddp = DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False)
    opt = torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=WD)
    gen = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed+rank)
    rows = d["train"].nonzero().flatten()
    best,trace,updates = float("inf"),[],0
    dist.barrier()
    start = perf_counter()
    for epoch in range(1,EPOCHS+1):
        ddp.train()
        order = rows[torch.randperm(len(rows),device=device,generator=gen)]
        sums = torch.zeros(2,dtype=torch.float64,device=device)
        for batch in order.tensor_split(math.ceil(len(rows)/BATCH)):
            idx = batch[rank::2]
            y,mask = d["target"][idx],d["valid"][idx]
            im = d["images"][idx] if net.views else None
            opt.zero_grad(set_to_none=True)
            pred,kl = ddp(d["x"][idx],im,y,mask)
            loss,l1 = act.objective(pred,kl,y,mask)
            (loss.sum()*(2/len(batch))).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            updates += 1
            sums += torch.stack((l1.detach().sum(),kl.detach().sum()))
        dist.all_reduce(sums)
        recon,kl_avg = (sums/len(rows)).tolist()
        scores = snapshot(net,d)
        value = scores["validation"]["rmse"]
        trace.append(dict(epoch=epoch,online_l1=recon,online_kl=kl_avg,**scores))
        if value < best:
            best,best_epoch = value,epoch
            params = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if rank==0:
            print(f"{name} {seed} epoch={epoch} train={scores['train_rmse']:.6f} val={value:.6f} KL={kl_avg:.5g}",flush=True)
        if epoch-best_epoch>=PATIENCE:
            break
    elapsed = perf_counter()-start
    net.load_state_dict(params)
    vector = nn.utils.parameters_to_vector(net.parameters()).detach()
    ref = vector.clone()
    dist.broadcast(ref,src=0)
    w = dict(device=torch.cuda.current_device(),gpu=torch.cuda.get_device_name(),updates=updates,
             fit_seconds=elapsed,same_weights=torch.equal(ref,vector),
             peak_mib=torch.cuda.max_memory_allocated()/2**20)
    workers = [None,None]
    dist.all_gather_object(workers,w)
    assert all(v["same_weights"] and v["updates"]==30*len(trace) for v in workers)
    if rank==0:
        torch.save(dict(state_dict=params,config=name,seed=seed,epoch=best_epoch,stats=d["stats"],
                        check_sha256=CHECK,split_sha256=vf.SPLIT),OUT/f"{name}_{seed}.pt")
        return dict(best_epoch=best_epoch,curve=trace,workers=workers,ms_p50_p95=benchmark(net,d))


def plot(report):
    means = {}
    fig,axes = plt.subplots(3,3,figsize=(14,10),layout="constrained")
    for ax,name in zip(axes.flat,act.CONFIGS):
        picks = []
        for i,seed in enumerate(SEEDS):
            run = report["runs"][f"{name}_{seed}"]
            trace = run["curve"]
            picks.append(trace[run["best_epoch"]-1])
            x = [p["epoch"] for p in trace]
            ax.plot(x,[p["train_rmse"] for p in trace],color="C0",alpha=.7,label="Train" if i==0 else None)
            ax.plot(x,[p["validation"]["rmse"] for p in trace],color="C1",alpha=.7,label="Validation" if i==0 else None)
        for key in ("validation","ensemble"):
            if key in picks[0]:
                label = name if key=="validation" else name+"_avg"
                means[label] = float(np.mean([p[key]["rmse"] for p in picks]))
        ax.set(title=name,xlabel="Epoch",ylabel="6-step RMSE")
        ax.legend(fontsize=7)
    ax = axes.flat[-1]
    ax.barh(list(means),list(means.values()))
    ax.axvline(report["ridge_val"],ls="--",color="black",label="Ridge")
    ax.set_title("Validation | seed mean")
    ax.legend()
    fig.savefig(OUT/"act_learning.png",dpi=140)
    plt.close(fig)
    report["val_means"] = means
    report["candidate"] = min(means,key=means.get)
    print("Validation only",means,flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"])==torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        start = perf_counter()
        path, = chunks.INPUT.rglob("act_check.json")
        assert vf.digest(path)==CHECK
        check = json.loads(path.read_text())
        assert check["source_sha256"]==vf.digest(Path(act.__file__))
        assert check["bc_sha256"]==vf.digest(Path(act.bc.__file__)) and check["encoder_sha256"]==vf.digest(Path(vf.__file__))
        d = act.data(torch.device("cuda",rank))
        d.update(audit=check,truth=d["target"].cpu().numpy().astype(np.float64),
                 mask=d["valid"].cpu().numpy(),train_cpu=d["train"].cpu().numpy())
        print(rank,torch.cuda.get_device_name(),"Train",int(d["train"].sum()),flush=True)
        if rank==0:
            OUT.mkdir(exist_ok=True,parents=True)
            report = dict(source_sha256=vf.digest(Path(__file__)),check_sha256=CHECK,
                          chunks_sha256=act.CHUNKS,split_sha256=vf.SPLIT,counts=d["report"]["counts"],
                          ridge_val=d["report"]["scores"]["validation"]["ridge_k8"]["rmse"],
                          configs=act.CONFIGS,seeds=SEEDS,epochs=EPOCHS,patience=PATIENCE,batch=BATCH,
                          lr=LR,weight_decay=WD,beta=act.BETA,torch=str(torch.__version__),
                          cuda=torch.version.cuda,numpy=np.__version__,runs={})
        for seed in SEEDS:
            for name in act.CONFIGS:
                run = fit(name,seed,d)
                if rank==0:
                    report["runs"][f"{name}_{seed}"] = run
                    (OUT/"act_progress.json").write_text(json.dumps(report,allow_nan=False))
                dist.barrier()
        if rank==0:
            report["seconds_before_plot"] = perf_counter()-start
            plot(report)
            (OUT/"act_gpu.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
