"""Phase 9b. One fresh 30-epoch video diffusion run, paired comparisons, no Test."""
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
from phase09_full_gpu import models, vf, SEED

OUT = Path("/kaggle/working/diffusion_epochs")
BASE_SOURCE = "99621b50df52d930424341e2a79cf61af1e2e3c01e4601fa243fdf33f2f0a43c"
BASE, LIMIT = 14, 30
DRAWS = (803,804,805)
MODE, KIND = "video","diffusion"


def verify_inputs():
    path, = models.INPUT.rglob("full_check.json")
    assert vf.digest(path)==full.CHECK and vf.digest(Path(full.__file__))==BASE_SOURCE
    audit = json.loads(path.read_text())
    assert audit["source_sha256"]==vf.digest(Path(models.__file__))
    assert audit["inputs"]==models.DATA and audit["sources"]==models.sources()
    assert audit["split_sha256"]==vf.SPLIT and audit["checks"]["video_diffusion"]["finite_gradients"]
    assert SEED==43 and models.NOISE==DRAWS[0] and full.BATCH[MODE]==128
    assert models.CONFIG[MODE][KIND]==("rgb8","AdamW",5e-4,"diffusion")


def save_net(net,opt,d,epoch,batch_rng,rank):
    # Keep AdamW moments and both workers' CUDA random states for future continuation.
    rng = [None,None]
    dist.all_gather_object(rng,torch.cuda.get_rng_state())
    if rank==0:
        torch.save(dict(state_dict={k:v.cpu() for k,v in net.state_dict().items()},
                        stats={k:v.cpu() for k,v in d["stats"].items()},
                        optimizer_state=opt.state_dict(),cuda_rng=rng,order_rng=batch_rng.get_state(),
                        kind=KIND,mode=MODE,config="rgb8",optimizer="AdamW",lr=5e-4,seed=SEED,
                        epoch=epoch,split_sha256=vf.SPLIT,input_sha256=models.DATA[MODE],
                        check_sha256=full.CHECK),OUT/f"epoch_{epoch:02}.pt")


def train(net,d,rank):
    device = d["x"].device
    rows = d["train"]
    assert len(rows)==23289 and len(d["val"])==2982
    ddp = DistributedDataParallel(net,device_ids=[rank],broadcast_buffers=False)
    optimizer = torch.optim.AdamW(net.parameters(),lr=5e-4,weight_decay=1e-4)
    torch.manual_seed(SEED+rank)
    permutation = torch.Generator(device=device).manual_seed(SEED)
    batches = math.ceil(len(rows)/full.BATCH[MODE])
    expected = torch.from_numpy(d["tr"].astype(np.int32)).to(device)
    curve,seen,updates = [],0,0
    dist.barrier()
    start = perf_counter()
    for epoch in range(1,LIMIT+1):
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
            seen += len(idx)
            updates += 1
        dist.all_reduce(visits)
        dist.all_reduce(total)
        assert torch.equal(visits,expected) and torch.isfinite(total)
        tr = full.rmse(full.errors(net,KIND,d,rows,d["stats"]))
        val = full.rmse(full.errors(net,KIND,d,d["val"],d["stats"]))
        # No stopping on a transient plateau. Both fixed endpoints must be evaluated.
        if epoch in (BASE,LIMIT) or not curve or val<min(x["validation_rmse"] for x in curve):
            save_net(net,optimizer,d,epoch,permutation,rank)
        row = dict(epoch=epoch,unique_train=int(visits.sum()),noise_mse=total.item()/len(rows),
                   train_rmse=tr,validation_rmse=val,gap=val-tr,seconds=perf_counter()-epoch_start)
        curve.append(row)
        if rank==0:
            print("video_diffusion",json.dumps(row,allow_nan=False),flush=True)
            (OUT/"epochs_progress.json").write_text(json.dumps(curve,allow_nan=False)+"\n")
    vector = nn.utils.parameters_to_vector(net.parameters()).detach()
    first = vector.clone()
    dist.broadcast(first,src=0)
    info = dict(device=rank,gpu=torch.cuda.get_device_name(),updates=updates,examples=seen,
                same_weights=torch.equal(vector,first),fit_seconds=perf_counter()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    workers = [None,None]
    dist.all_gather_object(workers,info)
    assert all(w["updates"]==LIMIT*batches and w["same_weights"] for w in workers)
    assert sum(w["examples"] for w in workers)==len(rows)*LIMIT
    return curve,workers


@torch.no_grad()
def compare(net,d,curve,rank):
    winners = {cap:min(curve[:cap],key=lambda x:x["validation_rmse"])["epoch"] for cap in (BASE,LIMIT)}
    # Supplemental noises are used only after both selections are locked.
    scores = {}
    rows = d["val"]
    ep = d["ep"][~d["tr"]]
    for epoch in sorted({BASE,LIMIT,*winners.values()}):
        path = OUT/f"epoch_{epoch:02}.pt"
        ck = torch.load(path,map_location="cpu",weights_only=True)
        assert ck["epoch"]==epoch and ck["input_sha256"]==models.DATA[MODE]
        net.load_state_dict(ck["state_dict"],strict=True)
        draws = []
        for seed in DRAWS:
            d["noise"] = torch.randn(len(d["x"]),8,6,generator=torch.Generator().manual_seed(seed)).to(rows.device)
            err = full.errors(net,KIND,d,rows,d["stats"])
            score = full.summary(err,d)
            sq = err.double().square().mean(1).cpu().numpy()
            score["episode_rmse"] = [float(np.sqrt(sq[ep==i].mean())) for i in np.unique(ep)]
            draws.append(score)
        assert abs(draws[0]["rmse"]-curve[epoch-1]["validation_rmse"])<1e-5
        scores[epoch] = dict(per_draw=draws,mean_rmse=float(np.mean([r["rmse"] for r in draws])),
                             checkpoint_sha256=vf.digest(path))
        if rank==0:
            scores[epoch]["ms_p50_p95"] = full.latency(net,KIND,d)
            print("Checkpoint",epoch,json.dumps(scores[epoch],allow_nan=False),flush=True)
        dist.barrier()
    return winners,scores


def run():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"])==torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    assert "T4" in torch.cuda.get_device_name()
    dist.init_process_group("nccl")
    try:
        verify_inputs()
        if rank==0:
            OUT.mkdir(exist_ok=False)
        dist.barrier()
        d = models.read(MODE,torch.device("cuda",rank))
        print("Worker",rank,torch.cuda.get_device_name(),len(d["train"]),flush=True)
        torch.cuda.reset_peak_memory_stats()
        net = models.make(MODE,KIND).to(d["x"].device)
        curve,workers = train(net,d,rank)
        winners,scores = compare(net,d,curve,rank)
        if rank==0:
            report = dict(source_sha256=vf.digest(Path(__file__)),baseline_source_sha256=BASE_SOURCE,
                          split_sha256=vf.SPLIT,input_sha256=models.DATA[MODE],check_sha256=full.CHECK,
                          seed=SEED,draws=DRAWS,batch=128,lr=5e-4,weight_decay=1e-4,clip=1.,steps=8,
                          torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
                          curve=curve,workers=workers,best_by_cap=winners,scores=scores)
            (OUT/"epochs.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
            print("Workers",workers,"Best epochs",winners,flush=True)
            fig,axes = plt.subplots(1,3,figsize=(14,4),layout="constrained")
            for ax,keys,label in zip(axes,[["train_rmse","validation_rmse"],["gap"],["noise_mse"]],
                                     ["Command RMSE","Validation minus Train","Online noise MSE"],strict=True):
                for k in keys:
                    ax.plot([r["epoch"] for r in curve],[r[k] for r in curve],label=k)
                ax.axvline(BASE,color="grey",linestyle="--")
                ax.set(xlabel="Epoch",ylabel=label)
                ax.legend()
            fig.savefig(OUT/"epochs.png",dpi=135)
            plt.close(fig)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    run()
