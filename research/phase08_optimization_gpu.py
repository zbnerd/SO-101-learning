"""8d. Select an AdamW rate, then compare optimizers at that rate. Kaggle Draft T4 x2."""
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

import phase08_optimization as opt
from phase08_optimization import ac, base, dp, vf

CHECK = "584df5e18727ff5c920209ede0a60c8fce01eaf14abf0dfd8d42686db0adf13c"
OUT = Path("/kaggle/working/optimization_gpu")


def train(label,algorithm,lr,seed,d,initial):
    assert label!=opt.REFERENCE
    rank,device = dist.get_rank(),d["x"].device
    torch.cuda.reset_peak_memory_stats()
    net = ac.make(opt.KIND,seed)
    assert ac.fingerprint(net)==initial
    net = net.to(device)
    ddp = DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False)
    optimizer = opt.optimizer(algorithm,net.parameters(),lr)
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
        norms = []
        for batch in order.tensor_split(math.ceil(len(rows)/base.BATCH)):
            idx = batch[rank::2]
            t = torch.randint(1,dp.T+1,(len(idx),),device=device,generator=noise_gen)
            eps = torch.randn(len(idx),16,6,device=device,generator=noise_gen)[:,:net.k]
            optimizer.zero_grad(set_to_none=True)
            loss = dp.losses(ddp,d,idx,net.k,t,eps)
            (loss.sum()*(2/len(batch))).backward()
            norms.append(nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True).detach())
            optimizer.step()
            total += loss.detach().sum()
            updates += 1
        dist.all_reduce(total)
        tr = dp.measure(base.generate(net,d,True,base.PRIMARY_STEPS,0),d,True)
        val = base.validate(net,d,base.PRIMARY_STEPS)
        value = val["rmse"]
        grad = torch.stack(norms)
        curve.append(dict(epoch=epoch,noise_mse=total.item()/len(rows),train_rmse=tr["rmse"],validation=val,
                          preclip_mean=grad.mean().item(),preclip_max=grad.max().item(),
                          clipped_steps=int((grad>1).sum())))
        if value<best:
            best,best_epoch = value,epoch
            params = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if rank==0:
            print(f"{label} lr={lr} seed={seed} epoch={epoch} train={tr['rmse']:.6f} "
                  f"val={value:.6f} clipped={curve[-1]['clipped_steps']}",flush=True)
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
        torch.save(dict(config=ac.MODEL,activation=opt.KIND,optimizer=algorithm,lr=lr,weight_decay=base.WD,
                        seed=seed,epoch=best_epoch,state_dict=params,stats=d["stats"],
                        split_sha256=vf.SPLIT,check_sha256=CHECK,steps=base.PRIMARY_STEPS),
                   OUT/f"{label}_{seed}.pt")
        return dict(best_epoch=best_epoch,curve=curve,workers=workers,reused=False)


def run_group(label,lr,d,src,old,report):
    algorithm = "adamw" if label in opt.RATES else label
    rank = dist.get_rank()
    for seed in base.SEEDS:
        origin = old["runs"][f"{opt.KIND}_{seed}"]
        initial = origin["initial_sha256"]
        if label==opt.REFERENCE:
            record = {k:origin[k] for k in ("curve","best_epoch","workers")}
            record["reused"] = True
            path = src.with_name(f"{opt.KIND}_{seed}.pt")
            checksum = old["check_sha256"]
        else:
            record = train(label,algorithm,lr,seed,d,initial)
            path = OUT/f"{label}_{seed}.pt"
            checksum = CHECK
        if rank==0:
            net = opt.load_net(path,seed,record["best_epoch"],d,checksum)
            record.update(opt.replay(net,d,record))
            record.update(optimizer=algorithm,lr=lr,initial_sha256=initial,
                          checkpoint_probe=ac.probe(net,d),ms_p50_p95=base.latency(net,d,base.PRIMARY_STEPS))
            del net
            report["runs"][f"{label}_{seed}"] = record
            (OUT/"optimization_progress.json").write_text(json.dumps(report,allow_nan=False)+"\n")
        dist.barrier()


def trials(report,label):
    return [report["runs"][f"{label}_{s}"] for s in base.SEEDS]


def errors(report,label):
    return np.array([r["curve"][r["best_epoch"]-1]["validation"]["rmse"] for r in trials(report,label)])


def select(report,labels,reference):
    # All three paired training seeds must be present. A tie retains the first (reference) setting.
    assert labels[0]==reference
    values = {label:errors(report,label) for label in labels}
    assert all(np.isfinite(v).all() and len(v)==3 for v in values.values())
    means = {k:float(v.mean()) for k,v in values.items()}
    differences = {k:(v-values[reference]).tolist() for k,v in values.items()}
    return dict(reference=reference,means=means,paired_delta=differences,candidate=min(means,key=means.get))


def finish(report):
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout="constrained")
    for i,label in enumerate([*opt.RATES,*opt.ALTERNATIVES]):
        ax = axes.flat[i]
        for j,r in enumerate(trials(report,label)):
            curve = r["curve"]
            x = [p["epoch"] for p in curve]
            for title,color,y in [("Train 803","C0",[p["train_rmse"] for p in curve]),
                                  ("Val 803","C1",[p["validation"]["draw_rmse"][0] for p in curve]),
                                  ("Val mean","C2",[p["validation"]["rmse"] for p in curve])]:
                ax.plot(x,y,color=color,alpha=.65,label=title if j==0 else None)
        ax.set(title=f"{r['optimizer']} | lr={r['lr']:g}",xlabel="Epoch",ylabel="Command RMSE")
        ax.legend(fontsize=8)
    ax = axes.flat[-1]
    for stage in ["rate_selection","optimizer_selection"]:
        choice = report[stage]
        for label,delta in choice["paired_delta"].items():
            if label!=choice["reference"]:
                ax.plot(base.SEEDS,delta,"o-",label=label)
    ax.axhline(0,ls="--",color="k")
    ax.set(title="RMSE relative to each stage baseline",xlabel="Training seed",xticks=base.SEEDS)
    ax.legend(fontsize=8)
    fig.savefig(OUT/"optimization_learning.png",dpi=145)
    plt.close(fig)
    (OUT/"optimization_gpu.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Validation only",report["rate_selection"],report["optimizer_selection"],flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"])==torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        start = perf_counter()
        path, = dp.chunks.INPUT.rglob("optimization_check.json")
        assert vf.digest(path)==CHECK
        check = json.loads(path.read_text())
        assert check["source_sha256"]==vf.digest(Path(opt.__file__))
        assert check["activation_sha256"]==opt.ACTIVATION_RUN and check["rates"]==opt.RATES
        d,src,old = opt.data(torch.device("cuda",rank))
        print("Worker",rank,torch.cuda.get_device_name(),"Train",int(d["train"].sum()),flush=True)
        report = None
        if rank==0:
            OUT.mkdir(parents=True,exist_ok=True)
            report = dict(source_sha256=vf.digest(Path(__file__)),check_sha256=CHECK,split_sha256=vf.SPLIT,
                          activation_sha256=opt.ACTIVATION_RUN,model=ac.MODEL,activation=opt.KIND,
                          counts=old["counts"],steps=base.PRIMARY_STEPS,seeds=base.SEEDS,draws=base.DRAWS,
                          epochs=base.EPOCHS,patience=base.PATIENCE,batch=base.BATCH,weight_decay=base.WD,
                          betas=opt.BETAS,alpha=opt.ALPHA,eps=opt.EPS,clip=1.0,parameters=old["parameters"],
                          torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
                          baseline_torch=old["torch"],baseline_cuda=old["cuda"],runs={})
        for label,lr in opt.RATES.items():
            run_group(label,lr,d,src,old,report)
        chosen = [None]
        if rank==0:
            result = select(report,list(opt.RATES),opt.REFERENCE)
            report["rate_selection"] = result
            chosen[0] = result["candidate"]
            print("Locked learning rate",opt.RATES[chosen[0]],flush=True)
            (OUT/"optimization_progress.json").write_text(json.dumps(report,allow_nan=False)+"\n")
        dist.broadcast_object_list(chosen,src=0)
        winner = chosen[0]
        for label in opt.ALTERNATIVES:
            run_group(label,opt.RATES[winner],d,src,old,report)
        if rank==0:
            report["optimizer_selection"] = select(report,[winner,*opt.ALTERNATIVES],winner)
            report["seconds_before_plot"] = perf_counter()-start
            finish(report)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
