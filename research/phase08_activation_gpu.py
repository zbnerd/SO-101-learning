"""Phase 8c, T4 x2 web Draft. Reuse SiLU and train the other three activations only."""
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

import phase08_activation as ac
from phase08_activation import base, dp, vf

OUT = Path("/kaggle/working/activation_gpu")
CHECK = "77eb9c21cf1d0593961a9d1bd86e79127b9cc04b2c33f69257ac289a8d76b549"
NEW = ("relu","gelu","mish")


def train(kind,seed,d,initial):
    # Mirror the frozen 8b fit procedure. Identical independent generators for order and noise.
    assert kind in NEW
    rank,device = dist.get_rank(),d["x"].device
    torch.cuda.reset_peak_memory_stats()
    net = ac.make(kind,seed)
    assert ac.fingerprint(net)==initial
    net = net.to(device)
    ddp = DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False)
    optimizer = torch.optim.AdamW(net.parameters(),lr=base.LR,weight_decay=base.WD)
    rows = d["train"].nonzero().flatten()
    order_gen = torch.Generator(device=device).manual_seed(seed)
    noise_gen = torch.Generator(device=device).manual_seed(1000+seed+rank)
    curve,best,updates = [],float("inf"),0
    dist.barrier()
    start = perf_counter()
    for epoch in range(1,base.EPOCHS+1):
        ddp.train()
        order = rows[torch.randperm(len(rows),device=device,generator=order_gen)]
        total = torch.zeros((),dtype=torch.float64,device=device)
        for batch in order.tensor_split(math.ceil(len(rows)/base.BATCH)):
            idx = batch[rank::2]
            t = torch.randint(1,dp.T+1,(len(idx),),device=device,generator=noise_gen)
            eps = torch.randn(len(idx),16,6,device=device,generator=noise_gen)[:,:net.k]
            optimizer.zero_grad(set_to_none=True)
            loss = dp.losses(ddp,d,idx,net.k,t,eps)
            (loss.sum()*(2/len(batch))).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().sum()
            updates += 1
        dist.all_reduce(total)
        tr = dp.measure(base.generate(net,d,True,base.PRIMARY_STEPS,0),d,True)
        val = base.validate(net,d,base.PRIMARY_STEPS)
        value = val["rmse"]
        curve.append(dict(epoch=epoch,noise_mse=total.item()/len(rows),train_rmse=tr["rmse"],validation=val))
        if value<best:
            best,best_epoch = value,epoch
            params = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if rank==0:
            print(f"{kind} {seed} epoch={epoch} train={tr['rmse']:.6f} val={value:.6f}",flush=True)
        if epoch-best_epoch>=base.PATIENCE:
            break
    elapsed = perf_counter()-start
    net.load_state_dict(params,strict=True)
    v = nn.utils.parameters_to_vector(net.parameters()).detach()
    ref = v.clone()
    dist.broadcast(ref,src=0)
    info = dict(device=torch.cuda.current_device(),gpu=torch.cuda.get_device_name(),updates=updates,
                same_weights=torch.equal(v,ref),fit_seconds=elapsed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    workers = [None,None]
    dist.all_gather_object(workers,info)
    assert {w["device"] for w in workers}=={0,1}
    assert all(w["same_weights"] and w["updates"]==30*len(curve) for w in workers)
    if rank==0:
        torch.save(dict(config=ac.MODEL,activation=kind,seed=seed,epoch=best_epoch,state_dict=params,
                        stats=d["stats"],split_sha256=vf.SPLIT,check_sha256=CHECK,steps=base.PRIMARY_STEPS),
                   OUT/f"{kind}_{seed}.pt")
        return dict(best_epoch=best_epoch,curve=curve,workers=workers,reused=False)


def evaluate(kind,seed,record,d,src,previous):
    # Reload on one device so the DDP reducer never sees the diagnostic backward pass.
    if kind=="silu":
        net = ac.restore(src,seed,record["best_epoch"],d)
    else:
        ck = torch.load(OUT/f"{kind}_{seed}.pt",map_location="cpu",weights_only=True)
        assert ck["activation"]==kind and ck["seed"]==seed and ck["epoch"]==record["best_epoch"]
        assert ck["check_sha256"]==CHECK and ck["split_sha256"]==vf.SPLIT
        net = ac.make(kind,seed)
        net.load_state_dict(ck["state_dict"],strict=True)
        net = net.to(d["x"].device).eval()
    assert sum(p.numel() for p in net.parameters())==199558
    scores = ac.replay(net,d)
    ref = record["curve"][record["best_epoch"]-1]["validation"]
    gap = max(abs(a-b) for a,b in zip(ref["draw_rmse"],scores["draw_rmse"],strict=True))
    assert gap<1e-4
    record.update(validation=scores,max_gap=gap,initial_sha256=previous["initial_sha256"],
                  checkpoint_probe=ac.probe(net,d),ms_p50_p95=base.latency(net,d,base.PRIMARY_STEPS))


def finish(report):
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout="constrained")
    scores,paired = {},{}
    for i,kind in enumerate(ac.ACTIVATIONS):
        runs = [report["runs"][f"{kind}_{s}"] for s in base.SEEDS]
        val = [r["curve"][r["best_epoch"]-1]["validation"]["rmse"] for r in runs]
        if kind=="silu":
            ref = np.array(val)
        scores[kind] = float(np.mean(val))
        paired[kind] = (np.asarray(val)-ref).tolist()
        ax = axes.flat[i]
        for j,r in enumerate(runs):
            curve = r["curve"]
            x = [p["epoch"] for p in curve]
            for label,color,y in [("Train 803","C0",[p["train_rmse"] for p in curve]),
                                  ("Val 803","C1",[p["validation"]["draw_rmse"][0] for p in curve]),
                                  ("Val mean","C2",[p["validation"]["rmse"] for p in curve])]:
                ax.plot(x,y,color=color,alpha=.65,label=label if j==0 else None)
        ax.set(title=kind,xlabel="Epoch",ylabel="Command RMSE")
        ax.legend(fontsize=8)
        grad = np.mean([[b["grad_pre_rms"] for b in r["checkpoint_probe"]["blocks"]] for r in runs],axis=0)
        axes.flat[4].semilogy(range(1,5),grad,"o-",label=kind)
        axes.flat[5].plot(base.SEEDS,paired[kind],"o-",label=kind)
    axes.flat[4].set(title="Train probe | gradient RMS",xlabel="Residual block",xticks=[1,2,3,4])
    axes.flat[5].set(title="Validation RMSE minus SiLU",xlabel="Training seed",xticks=base.SEEDS)
    for ax in axes.flat[4:]:
        ax.legend(fontsize=8)
    fig.savefig(OUT/"activation_learning.png",dpi=150)
    plt.close(fig)
    report.update(val_means=scores,paired_rmse_delta=paired,candidate=min(scores,key=scores.get))
    (OUT/"activation_gpu.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Validation only",scores,flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"])==torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        start = perf_counter()
        audit, = dp.chunks.INPUT.rglob("activation_check.json")
        assert vf.digest(audit)==CHECK
        check = json.loads(audit.read_text())
        assert check["source_sha256"]==vf.digest(Path(ac.__file__)) and check["baseline_sha256"]==ac.RUN
        d,src,old = ac.prepare(torch.device("cuda",rank))
        print("Worker",rank,torch.cuda.get_device_name(),"Train",int(d["train"].sum()),flush=True)
        if rank==0:
            OUT.mkdir(parents=True,exist_ok=True)
            report = dict(source_sha256=vf.digest(Path(__file__)),check_sha256=CHECK,baseline_sha256=ac.RUN,
                          split_sha256=vf.SPLIT,counts=old["counts"],steps=base.PRIMARY_STEPS,
                          model=ac.MODEL,trained=list(NEW),reused=["silu"],seeds=base.SEEDS,draws=base.DRAWS,
                          epochs=base.EPOCHS,patience=base.PATIENCE,batch=base.BATCH,lr=base.LR,
                          weight_decay=base.WD,clip=1.0,parameters=check["parameters"],
                          torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
                          baseline_torch=old["torch"],baseline_cuda=old["cuda"],runs={})
        for seed in base.SEEDS:
            previous = check["results"][str(seed)]
            for kind in ac.ACTIVATIONS:
                if kind=="silu":
                    old_run = old["runs"][f"{ac.MODEL}_{seed}"]
                    record = {k:old_run[k] for k in ("curve","best_epoch","workers")}
                    record["reused"] = True
                    assert record["best_epoch"]==previous["best_epoch"]
                else:
                    record = train(kind,seed,d,previous["initial_sha256"])
                if rank==0:
                    evaluate(kind,seed,record,d,src,previous)
                    report["runs"][f"{kind}_{seed}"] = record
                    (OUT/"activation_progress.json").write_text(json.dumps(report,allow_nan=False)+"\n")
                dist.barrier()
        if rank==0:
            report["seconds_before_plot"] = perf_counter()-start
            finish(report)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
