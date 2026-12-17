"""Phase 9b. Kaggle web Draft, one paired seed and two T4s, no Test inputs."""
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

import phase09_models as models
from phase09_models import CONFIG, SEED, vf

OUT = Path("/kaggle/working/full_gpu")
CHECK = "95eef26fe09323813f121839fd661ed1dc67a0925beb3922b6156946e8ac320e"
BATCH = {"joint":1024,"video":128}
EPOCHS, PATIENCE = 14, 4


@torch.no_grad()
def errors(net,kind,d,rows,stats):
    net.eval()
    err = d["q"].new_zeros((len(rows),6))
    # Each validation point belongs to just one rank, even if the count is odd.
    positions = torch.arange(dist.get_rank(),len(rows),2,device=rows.device)
    for slots in positions.split(BATCH[d["mode"]]//2):
        idx = rows[slots]
        pred = models.predict(net,kind,d,idx,stats)
        err[slots] = pred-(d["a"][idx]-d["q"][idx])
    dist.all_reduce(err)
    assert torch.isfinite(err).all()
    return err/d["stats"]["action_sd"]


def rmse(err):
    return err.double().square().mean().sqrt().item()


def summary(err,d):
    z = err.cpu().double().numpy()
    tr = d["tr"]
    ep,tasks = d["ep"][~tr],d["task"][~tr]
    paired = np.isin(np.flatnonzero(~tr),d["paired"])
    assert len(z)==len(ep) and paired.sum()==2982
    raw = z*d["stats"]["action_sd"].cpu().numpy()
    sq = np.square(z).mean(1)
    def groups(ids):
        labels,inv,n = np.unique(ids,return_inverse=True,return_counts=True)
        values = np.sqrt(np.bincount(inv,weights=sq)/n)
        return {str(k):dict(n=int(size),rmse=float(v)) for k,size,v in zip(labels,n,values,strict=True)}
    def subset(mask):
        if not mask.any():
            return None
        return dict(frames=int(mask.sum()),tasks=len(np.unique(tasks[mask])),
                    rmse=float(np.sqrt(sq[mask].mean())),
                    raw_joint_rmse=np.sqrt(np.mean(raw[mask]**2,axis=0)).tolist())
    seen = np.isin(tasks,np.unique(d["task"][tr]))
    return dict(rmse=rmse(err),mae=float(np.abs(z).mean()),frames=len(z),
                arm_rmse=float(np.sqrt(np.mean(z[:,:5]**2))),gripper_rmse=float(np.sqrt(np.mean(z[:,5]**2))),
                joint_rmse=np.sqrt(np.mean(z**2,axis=0)).tolist(),
                raw_joint_rmse=np.sqrt(np.mean(raw**2,axis=0)).tolist(),
                macro_rmse=float(np.mean([r["rmse"] for r in groups(ep).values()])),
                by_task=groups(tasks),seen= subset(seen),unseen=subset(~seen),paired=subset(paired))


@torch.no_grad()
def latency(net,kind,d):
    net.eval()
    times = []
    for row in d["val"][:130].split(1):
        torch.cuda.synchronize()
        start = perf_counter()
        eps = torch.randn(1,8,6,device=row.device) if kind=="diffusion" else None
        action = models.predict(net,kind,d,row,d["stats"],eps)+d["q"][row]
        torch.cuda.synchronize()
        times.append((perf_counter()-start)*1000)
    assert torch.isfinite(action).all()
    return np.percentile(times[30:],[50,95]).tolist()


def fit(kind,d):
    rank,mode = dist.get_rank(),d["mode"]
    rows,device = d["train"],d["x"].device
    name,algorithm,lr,ref = CONFIG[mode][kind]
    # Re-score the initial policy on all identical 30 Hz validation anchors, with its own scaling.
    initial,stats,_,prior_epoch = models.initial(mode,kind,device)
    prior = summary(errors(initial,kind,d,d["val"],stats),d)
    del initial,stats
    torch.cuda.reset_peak_memory_stats()
    net = models.make(mode,kind).to(device)
    ddp = DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False)
    optimizer = getattr(torch.optim,algorithm)(net.parameters(),lr=lr,weight_decay=1e-4)
    torch.manual_seed(SEED+rank)
    permutation = torch.Generator(device=device).manual_seed(SEED)
    batches = math.ceil(len(rows)/BATCH[mode])
    # Fixed diagnostic only. Online loss and coverage include every Train row.
    diag = rows[::32] if mode=="joint" else rows
    expected = torch.from_numpy(d["tr"].astype(np.int32)).to(device)
    curve,best,updates,consumed = [],float("inf"),0,0
    dist.barrier()
    start = perf_counter()
    for epoch in range(1,EPOCHS+1):
        ddp.train()
        epoch_start = perf_counter()
        order = rows[torch.randperm(len(rows),generator=permutation,device=device)]
        visits = torch.zeros_like(expected)
        total = torch.zeros((),device=device,dtype=torch.float64)
        for batch in order.tensor_split(batches):
            idx = batch[rank::2]
            optimizer.zero_grad(set_to_none=True)
            losses = models.losses(ddp,kind,d,idx)
            (losses.sum()*(2/len(batch))).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            total += losses.detach().sum()
            visits.index_add_(0,idx,torch.ones_like(idx,dtype=visits.dtype))
            consumed += len(idx)
            updates += 1
        dist.all_reduce(visits)
        dist.all_reduce(total)
        assert torch.equal(visits,expected) and torch.isfinite(total)
        train = rmse(errors(net,kind,d,diag,d["stats"]))
        val = rmse(errors(net,kind,d,d["val"],d["stats"]))
        curve.append(dict(epoch=epoch,loss=total.item()/len(rows),train_diagnostic_rmse=train,
                          validation_rmse=val,unique_train=int(visits.sum()),seconds=perf_counter()-epoch_start))
        if val<best:
            best,best_epoch = val,epoch
            params = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            if rank==0:
                torch.save(dict(state_dict=params,stats={k:v.cpu() for k,v in d["stats"].items()},
                                kind=kind,mode=mode,config=name,optimizer=algorithm,lr=lr,seed=SEED,
                                epoch=epoch,split_sha256=vf.SPLIT,input_sha256=models.DATA[mode],
                                check_sha256=CHECK),OUT/f"{mode}_{kind}.pt")
        if rank==0:
            print(mode,kind,epoch,"unique",len(rows),"train diag",round(train,6),
                  "validation",round(val,6),"s",round(curve[-1]["seconds"],1),flush=True)
        if epoch-best_epoch>=PATIENCE:
            break
    elapsed = perf_counter()-start
    net.load_state_dict(params,strict=True)
    vector = nn.utils.parameters_to_vector(net.parameters()).detach()
    other = vector.clone()
    dist.broadcast(other,src=0)
    worker = dict(device=rank,gpu=torch.cuda.get_device_name(),updates=updates,rows=consumed,
                  fit_seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  same_weights=torch.equal(vector,other))
    workers = [None,None]
    dist.all_gather_object(workers,worker)
    assert all(w["updates"]==batches*len(curve) and w["same_weights"] for w in workers)
    assert sum(w["rows"] for w in workers)==len(rows)*len(curve)
    result = summary(errors(net,kind,d,d["val"],d["stats"]),d)
    assert abs(result["rmse"]-best)<1e-5
    if rank==0:
        ms = latency(net,kind,d)
        print(mode,kind,"p50/p95 ms",ms,flush=True)
        return dict(model=name,optimizer=algorithm,lr=lr,parameters=vector.numel(),workers=workers,
                    initial_run=ref,initial_epoch=prior_epoch,initial=prior,validation=result,
                    best_epoch=best_epoch,curve=curve,unique_train=len(rows),coverage=1.0,
                    diagnostic_train=len(diag),batch=BATCH[mode],ms_p50_p95=ms,
                    checkpoint_sha256=vf.digest(OUT/f"{mode}_{kind}.pt"))


def finish(report):
    fig,axes = plt.subplots(2,3,figsize=(14,7),layout="constrained")
    for ax,(key,run) in zip(axes.flat,report["runs"].items(),strict=True):
        curve = run["curve"]
        for name,label in (("train_diagnostic_rmse","Train diagnostic"),("validation_rmse","Validation")):
            ax.plot([p["epoch"] for p in curve],[p[name] for p in curve],"o-",label=label)
        ax.axhline(run["initial"]["rmse"],ls="--",color="grey",label="Initial on same validation")
        ax.set(title=key,xlabel="Epoch",ylabel="30 Hz command RMSE")
        ax.legend(fontsize=8)
    fig.savefig(OUT/"full_learning.png",dpi=145)
    plt.close(fig)
    (OUT/"full_gpu.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"])==torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        start = perf_counter()
        p, = models.INPUT.rglob("full_check.json")
        assert vf.digest(p)==CHECK
        audit = json.loads(p.read_text())
        assert audit["source_sha256"]==vf.digest(Path(models.__file__))
        assert audit["inputs"]==models.DATA and audit["sources"]==models.sources()
        assert audit["split_sha256"]==vf.SPLIT and len(audit["checks"])==6
        print("Worker",rank,torch.cuda.get_device_name(),flush=True)
        if rank==0:
            OUT.mkdir(parents=True,exist_ok=True)
            report = dict(source_sha256=vf.digest(Path(__file__)),split_sha256=vf.SPLIT,check_sha256=CHECK,
                          inputs=models.DATA,initial=models.INITIAL,seed=SEED,noise=models.NOISE,epochs=EPOCHS,
                          patience=PATIENCE,weight_decay=1e-4,clip=1.,torch=str(torch.__version__),
                          cuda=torch.version.cuda,numpy=np.__version__,counts={},runs={})
        for mode in CONFIG:
            d = models.read(mode,torch.device("cuda",rank))
            if rank==0:
                report["counts"][mode] = d["report"]["counts"]
            for kind in CONFIG[mode]:
                record = fit(kind,d)
                if rank==0:
                    report["runs"][mode+"_"+kind] = record
                    (OUT/"full_progress.json").write_text(json.dumps(report,allow_nan=False)+"\n")
                dist.barrier()
            del d
            torch.cuda.empty_cache()
        if rank==0:
            report["seconds_before_plot"] = perf_counter()-start
            finish(report)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
