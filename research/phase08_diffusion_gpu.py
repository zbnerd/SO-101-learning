"""Kaggle web Draft only. Diffusion Policy validation, 2 x T4, no Test access."""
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

import phase08_diffusion as dp
from phase08_diffusion import vf

OUT = Path("/kaggle/working/diffusion_gpu")
CHECK = "3d12436585e9bd297ab037067d8e24d2bf6d3bf7ff88b81f99e8e2bcc8b2cbb3"
SEEDS, DRAWS = (43,44,45), (803,804,805)
BATCH, EPOCHS, PATIENCE = 128,14,4
LR, WD = 5e-4,1e-4
PRIMARY_STEPS = 8


@torch.no_grad()
def generate(net,d,train,steps,draw):
    # Separate observation order from DDP partitioning. Both workers see the same noise bank.
    net.eval()
    rows = (d["train"] if train else ~d["train"]).nonzero().flatten()
    pred = d["x"].new_zeros(len(rows),net.k,6)
    subset = torch.arange(dist.get_rank(),len(rows),2,device=rows.device)
    for slot in subset.split(BATCH):
        idx = rows[slot]
        im = d["images"][idx] if net.visual else None
        y = net.sample(d["x"][idx],im,d["noise"][draw,idx],steps)
        pred[slot] = y*d["sd"]+d["mu"]
    dist.all_reduce(pred)
    assert torch.isfinite(pred).all()
    return pred.cpu().double().numpy()


@torch.no_grad()
def validate(net,d,steps):
    preds = [generate(net,d,False,steps,i) for i in range(len(DRAWS))]
    metrics = [dp.measure(p,d) for p in preds]
    report = {k:np.mean([v[k] for v in metrics],axis=0).tolist() for k in metrics[0]}
    report["draw_rmse"] = [v["rmse"] for v in metrics]
    valid = d["mask"][~d["train_cpu"],:6]
    report["sample_spread"] = float(np.sqrt(np.var(np.stack(preds)[:,:,:6],axis=0)[valid].mean()))
    if net.k>=12:
        report["horizon12_rmse"] = [dp.measure(p,d,horizon=12)["rmse"] for p in preds]
    return report


@torch.no_grad()
def latency(net,d,steps):
    net.eval()
    elapsed = []
    for i in np.flatnonzero(~d["train_cpu"])[:130]:
        x = d["x"][i:i+1]
        im = d["images"][i:i+1] if net.visual else None
        torch.cuda.synchronize()
        start = perf_counter()
        z = torch.randn(1,net.k,6,device=x.device)
        y = net.sample(x,im,z,steps)*d["sd"]+d["mu"]
        torch.cuda.synchronize()
        elapsed.append(1000*(perf_counter()-start))
    assert torch.isfinite(y).all()
    return np.percentile(elapsed[30:],[50,95]).tolist()


def fit(name,seed,d):
    rank,device = dist.get_rank(),d["x"].device
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = dp.Diffusion(name).to(device)
    assert sum(p.numel() for p in net.parameters())==d["check"]["models"][name]["parameters"]
    d["visual"] = net.visual
    ddp = DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False)
    optimizer = torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=WD)
    rows = d["train"].nonzero().flatten()
    order_gen = torch.Generator(device=device).manual_seed(seed)
    noise_gen = torch.Generator(device=device).manual_seed(1000+seed+rank)
    trace,best,updates = [],float("inf"),0
    dist.barrier()
    start = perf_counter()
    for epoch in range(1,EPOCHS+1):
        ddp.train()
        order = rows[torch.randperm(len(rows),device=device,generator=order_gen)]
        total = torch.zeros((),dtype=torch.float64,device=device)
        for batch in order.tensor_split(math.ceil(len(rows)/BATCH)):
            idx = batch[rank::2]
            t = torch.randint(1,dp.T+1,(len(idx),),device=device,generator=noise_gen)
            # Match the first eight positions across the two prediction horizons.
            eps = torch.randn(len(idx),16,6,device=device,generator=noise_gen)[:,:net.k]
            optimizer.zero_grad(set_to_none=True)
            loss = dp.losses(ddp,d,idx,net.k,t,eps)
            (loss.sum()*(2/len(batch))).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().sum()
            updates += 1
        dist.all_reduce(total)
        tr = dp.measure(generate(net,d,True,PRIMARY_STEPS,0),d,True)
        val = validate(net,d,PRIMARY_STEPS)
        value = val["rmse"]
        trace.append(dict(epoch=epoch,noise_mse=total.item()/len(rows),
                          train_rmse=tr["rmse"],validation=val))
        if value<best:
            best,best_epoch = value,epoch
            params = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if rank==0:
            print(f"{name} {seed} epoch={epoch} noise={trace[-1]['noise_mse']:.6f} "
                  f"train={tr['rmse']:.6f} val={value:.6f}",flush=True)
        if epoch-best_epoch>=PATIENCE:
            break
    seconds = perf_counter()-start
    net.load_state_dict(params,strict=True)
    v = nn.utils.parameters_to_vector(net.parameters()).detach()
    ref = v.clone()
    dist.broadcast(ref,src=0)
    info = dict(device=torch.cuda.current_device(),gpu=torch.cuda.get_device_name(),updates=updates,
                same_weights=torch.equal(v,ref),fit_seconds=seconds,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    workers = [None,None]
    dist.all_gather_object(workers,info)
    assert {w["device"] for w in workers}=={0,1}
    assert all(w["same_weights"] and w["updates"]==30*len(trace) for w in workers)
    # The step-count ablation uses the same weights and same three initial noises.
    study = {str(s):validate(net,d,s) for s in dp.STEPS}
    assert abs(study[str(PRIMARY_STEPS)]["rmse"]-best)<1e-5
    if rank==0:
        torch.save(dict(config=name,seed=seed,epoch=best_epoch,state_dict=params,stats=d["stats"],
                        split_sha256=vf.SPLIT,check_sha256=CHECK,steps=PRIMARY_STEPS),
                   OUT/f"{name}_{seed}.pt")
        times = {str(s):latency(net,d,s) for s in dp.STEPS}
        return dict(best_epoch=best_epoch,curve=trace,workers=workers,
                    step_study=study,ms_p50_p95=times)


def finish(report):
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout="constrained")
    means = {}
    for i,name in enumerate(dp.CONFIGS):
        ax = axes.flat[i]
        runs = [report["runs"][f"{name}_{seed}"] for seed in SEEDS]
        for j,r in enumerate(runs):
            x = [p["epoch"] for p in r["curve"]]
            for color,label,y in (("C0","Train draw 803",[p["train_rmse"] for p in r["curve"]]),
                                  ("C1","Val draw 803",[p["validation"]["draw_rmse"][0] for p in r["curve"]]),
                                  ("C2","Val 3 draws",[p["validation"]["rmse"] for p in r["curve"]])):
                ax.plot(x,y,color=color,alpha=.7,label=label if j==0 else None)
            axes.flat[4].plot(x,[p["noise_mse"] for p in r["curve"]],color=f"C{i}",alpha=.75,
                              label=name if j==0 else None)
        ax.set(title=name,xlabel="Epoch",ylabel="6-command RMSE")
        ax.legend(fontsize=7)
        means[name] = float(np.mean([r["curve"][r["best_epoch"]-1]["validation"]["rmse"] for r in runs]))
        t = [np.mean([r["ms_p50_p95"][str(s)][1] for r in runs]) for s in dp.STEPS]
        e = [np.mean([r["step_study"][str(s)]["rmse"] for r in runs]) for s in dp.STEPS]
        axes.flat[5].plot(t,e,"o-",label=name)
    axes.flat[4].set(title="Training noise MSE",xlabel="Epoch")
    axes.flat[5].set(title="DDIM steps 4, 8, 16",xlabel="GPU p95 per chunk (ms)",ylabel="Validation RMSE")
    axes.flat[5].axhline(report["act_val"],ls="--",color="black",label="ACT (no CVAE)")
    for ax in axes.flat[4:]:
        ax.legend(fontsize=8)
    fig.savefig(OUT/"diffusion_learning.png",dpi=145)
    plt.close(fig)
    report["val_means"] = means
    report["candidate"] = min(means,key=means.get)
    (OUT/"diffusion_gpu.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Validation only",means,flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"])==torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        start = perf_counter()
        path, = dp.chunks.INPUT.rglob("diffusion_check.json")
        assert vf.digest(path)==CHECK
        check = json.loads(path.read_text())
        for module,key in [(dp,"source"),(dp.act,"act"),(dp.act.bc,"bc"),(vf,"encoder")]:
            assert vf.digest(Path(module.__file__))==check[key+"_sha256"]
        device = torch.device("cuda",rank)
        d = dp.data(device)
        for key,value in [("mean",d["mu"]),("sd",d["sd"])]:
            torch.testing.assert_close(torch.tensor(check[key]),value.cpu(),rtol=1e-5,atol=1e-6)
        noise = torch.stack([torch.randn(len(d["x"]),16,6,generator=torch.Generator().manual_seed(s))
                             for s in DRAWS]).to(device)
        d.update(noise=noise,ab=dp.schedule(device),check=check)
        print("Worker",rank,torch.cuda.get_device_name(),"Train",int(d["train"].sum()),flush=True)
        if rank==0:
            OUT.mkdir(parents=True,exist_ok=True)
            report = dict(source_sha256=vf.digest(Path(__file__)),check_sha256=CHECK,split_sha256=vf.SPLIT,
                          chunks_sha256=dp.act.CHUNKS,act_run_sha256=dp.ACT_RUN,act_val=d["act_val"],
                          ridge_val=d["report"]["scores"]["validation"]["ridge_k8"]["rmse"],
                          counts=d["report"]["counts"],configs=dp.CONFIGS,training_steps=dp.T,
                          primary_steps=PRIMARY_STEPS,steps=dp.STEPS,seeds=SEEDS,draws=DRAWS,lr=LR,
                          batch=BATCH,epochs=EPOCHS,patience=PATIENCE,weight_decay=WD,clip=1.0,
                          torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,runs={})
        for seed in SEEDS:
            for name in dp.CONFIGS:
                result = fit(name,seed,d)
                if rank==0:
                    report["runs"][f"{name}_{seed}"] = result
                    (OUT/"diffusion_progress.json").write_text(json.dumps(report,allow_nan=False)+"\n")
                dist.barrier()
        if rank==0:
            report["seconds_before_plot"] = perf_counter()-start
            finish(report)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
