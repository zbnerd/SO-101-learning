"""9b Kaggle Draft T4 x2: restore the full-video BC experiment, blend with frozen diffusion."""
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

import phase09_full_gpu as full
import phase09_hybrid as hybrid
from phase09_full_gpu import models, SEED, vf

OUT = Path("/kaggle/working/video_hybrid")
PILOT = "4d5c68d6da4afbc152f0673061155dd6ef67152fb2666f3748fe3a7f113e49d5"
FIXED = 8
MODE, KIND = "video","bc"


def save_bc(net,opt,d,gen,epoch,best):
    states = [None,None]
    dist.all_gather_object(states,torch.cuda.get_rng_state())
    if dist.get_rank()==0:
        ck = dict(state_dict={k:v.cpu() for k,v in net.state_dict().items()},
                  stats={k:v.cpu() for k,v in d["stats"].items()},optimizer_state=opt.state_dict(),
                  cuda_rng=states,order_rng=gen.get_state(),kind=KIND,mode=MODE,config="history_cnn",
                  optimizer="AdamW",lr=1e-3,seed=SEED,epoch=epoch,split_sha256=vf.SPLIT,
                  input_sha256=models.DATA[MODE],check_sha256=full.CHECK)
        if best:
            torch.save(ck,OUT/"video_bc_best.pt")
        if epoch==FIXED:
            torch.save(ck,OUT/"video_bc_epoch08.pt")


def load_bc(path,device):
    ck = torch.load(path,map_location="cpu",weights_only=True)
    assert (ck["mode"],ck["kind"],ck["config"],ck["seed"])==(MODE,KIND,"history_cnn",SEED)
    assert ck["split_sha256"]==vf.SPLIT and ck["input_sha256"]==models.DATA[MODE]
    net = models.make(MODE,KIND)
    net.load_state_dict(ck["state_dict"],strict=True)
    return net.to(device).eval(),ck


def train_bc(d,rank):
    rows,device = d["train"],d["x"].device
    assert len(rows)==23289 and len(d["val"])==2982
    name,algorithm,lr,_ = models.CONFIG[MODE][KIND]
    assert (name,algorithm,lr)==("history_cnn","AdamW",.001)
    torch.cuda.reset_peak_memory_stats()
    net = models.make(MODE,KIND).to(device)
    ddp = DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False)
    optimizer = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
    torch.manual_seed(SEED+rank)
    permutation = torch.Generator(device=device).manual_seed(SEED)
    batches = math.ceil(len(rows)/full.BATCH[MODE])
    expected = torch.from_numpy(d["tr"].astype(np.int32)).to(device)
    curve,best,updates,consumed = [],float("inf"),0,0
    dist.barrier()
    start = perf_counter()
    for epoch in range(1,full.EPOCHS+1):
        ddp.train()
        epoch_start = perf_counter()
        order = rows[torch.randperm(len(rows),generator=permutation,device=device)]
        visits = torch.zeros_like(expected)
        total = torch.zeros((),device=device,dtype=torch.float64)
        for batch in order.tensor_split(batches):
            idx = batch[rank::2]
            optimizer.zero_grad(set_to_none=True)
            losses = models.losses(ddp,KIND,d,idx)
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
        train = full.rmse(full.errors(net,KIND,d,rows,d["stats"]))
        val = full.rmse(full.errors(net,KIND,d,d["val"],d["stats"]))
        if val<best or epoch==FIXED:
            save_bc(net,optimizer,d,permutation,epoch,val<best)
        if val<best:
            best,best_epoch = val,epoch
        row = dict(epoch=epoch,loss=total.item()/len(rows),train_rmse=train,validation_rmse=val,
                   gap=val-train,unique_train=int(visits.sum()),seconds=perf_counter()-epoch_start)
        curve.append(row)
        if rank==0:
            print("video_bc",json.dumps(row,allow_nan=False),flush=True)
            (OUT/"bc_progress.json").write_text(json.dumps(curve,allow_nan=False)+"\n")
        if epoch>=FIXED and epoch-best_epoch>=full.PATIENCE:
            break
    elapsed = perf_counter()-start
    vector = nn.utils.parameters_to_vector(net.parameters()).detach()
    other = vector.clone()
    dist.broadcast(other,src=0)
    worker = dict(device=rank,gpu=torch.cuda.get_device_name(),updates=updates,rows=consumed,
                  fit_seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  same_weights=torch.equal(vector,other))
    workers = [None,None]
    dist.all_gather_object(workers,worker)
    assert {w["device"] for w in workers}=={0,1}
    assert all(w["updates"]==batches*len(curve) and w["same_weights"] for w in workers)
    assert sum(w["rows"] for w in workers)==len(rows)*len(curve)
    return dict(workers=workers,best_epoch=best_epoch,curve=curve,parameters=vector.numel(),
                epoch08_delta_previous=curve[FIXED-1]["validation_rmse"]-.057646)


def restore(d,fit):
    results = {}
    for name,epoch in (("epoch08",FIXED),("best",fit["best_epoch"])):
        path = OUT/f"video_bc_{name}.pt"
        net,ck = load_bc(path,d["x"].device)
        assert ck["epoch"]==epoch
        for k,value in d["stats"].items():
            torch.testing.assert_close(ck["stats"][k],value.cpu(),rtol=0,atol=0)
        value = full.summary(full.errors(net,KIND,d,d["val"],d["stats"]),d)
        assert abs(value["rmse"]-fit["curve"][epoch-1]["validation_rmse"])<1e-5
        results[name] = dict(epoch=epoch,validation=value,sha256=vf.digest(path))
    fit["restored"] = results
    return net


def plot(fit,result):
    fig,axes = plt.subplots(1,3,figsize=(15,4),layout="constrained")
    for key,name in (("train_rmse","Train"),("validation_rmse","Validation")):
        axes[0].plot([x["epoch"] for x in fit["curve"]],[x[key] for x in fit["curve"]],"o-",label=name)
    axes[0].axvline(fit["best_epoch"],ls="--",color="grey")
    axes[0].set(xlabel="Epoch",ylabel="BC first action RMSE")
    axes[0].legend()
    for ax,key in zip(axes[1:],["rmse","gripper"]):
        for j,seed in enumerate(result["draw_seeds"]):
            ax.plot(hybrid.GRID,[r["draws"][j][key] for r in result["grid"]],"o-",label=str(seed))
        ax.axvline(result["selected"],ls="--",color="grey")
        ax.set(xlabel="Diffusion fraction (0 = BC)",ylabel=key+" RMSE" if key!="rmse" else "Action RMSE")
        ax.legend()
    fig.savefig(OUT/"hybrid.png",dpi=145)
    plt.close(fig)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"])==torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        path, = models.INPUT.rglob("hybrid_pilot.json")
        assert vf.digest(path)==PILOT
        pilot = json.loads(path.read_text())
        assert pilot["source_sha256"]==vf.digest(Path(hybrid.__file__)) and pilot["replay_sha256"]==hybrid.REPLAY
        if rank==0:
            OUT.mkdir(exist_ok=False)
        dist.barrier()
        device = torch.device("cuda",rank)
        d = models.read(MODE,device)
        # Load and verify the frozen branch before any gradient updates.
        # The verified replay loader compares normalization tensors on CPU.
        # Keep x on the worker GPU so the frozen model goes to that device.
        dp,reference = hybrid.diffusion(dict(x=d["x"],stats={k:v.cpu() for k,v in d["stats"].items()}))
        print("Worker",rank,torch.cuda.get_device_name(),"Training video BC only",flush=True)
        fit = train_bc(d,rank)
        bc = restore(d,fit)
        if rank==0:
            result = hybrid.evaluate(bc,d["stats"],dp,reference,d)
            assert abs(result["grid"][0]["mean"]["rmse"]-fit["restored"]["best"]["validation"]["rmse"])<1e-5
            cost = hybrid.timing(bc,d["stats"],dp,d,result["best_interior"])
            policy = dict(bc_file="video_bc_best.pt",bc_sha256=fit["restored"]["best"]["sha256"],
                          diffusion_source="geekdele/so101-phase09-diffusion-epochs/2",
                          diffusion_file="epoch_29.pt",diffusion_sha256=reference["checkpoint_sha256"],
                          selected_alpha=result["selected"],interior_alpha=result["best_interior"],
                          output="q_t + (1-alpha)*bc_residual + alpha*diffusion_residual_0")
            report = dict(source_sha256=vf.digest(Path(__file__)),pilot_sha256=PILOT,
                          split_sha256=vf.SPLIT,input_sha256=models.DATA[MODE],seed=SEED,
                          batch=128,lr=.001,weight_decay=1e-4,clip=1,epochs=full.EPOCHS,patience=full.PATIENCE,
                          torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
                          bc=fit,validation=result,timing=cost,policy=policy)
            (OUT/"policy.json").write_text(json.dumps(policy,indent=2)+"\n")
            (OUT/"hybrid.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
            plot(fit,result)
            print("BC best",fit["best_epoch"],"DDP",fit["workers"],flush=True)
            print("Selected",policy,"timing",cost,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
