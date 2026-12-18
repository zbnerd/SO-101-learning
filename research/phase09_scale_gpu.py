"""9n supervised scaling pilot. GPU training only from the user's Kaggle Draft."""
import json
import math
import os
import sys
from time import perf_counter
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
import phase09_models as models
from phase09_scale import OUT, read, SIZES, SEED

BATCH=128
EPOCHS=14
PATIENCE=4


def moving(data,idx):
    # Previous action is only used to form an evaluation stratum.
    prev=(idx-1).clamp_min(0)
    same=data["left"][prev]==data["left"][idx]+1
    change=data["a"][idx,:5]-data["a"][prev,:5]
    return same & (change.abs().amax(dim=1)>=math.radians(.5))


def reference(data,rows):
    residual=data["a"][rows]-data["q"][rows]
    active=moving(data,rows)
    assert 0<active.sum()<len(rows)
    return dict(frames=len(rows),motion_frames=active.sum().item(),
                rmse_rad=residual.double().square().mean().sqrt().item(),
                motion_rad=residual[active].double().square().mean().sqrt().item(),
                axis_rad=residual.double().square().mean(0).sqrt().tolist())


@torch.no_grad()
def error(net,kind,data,rows,rank,detail=False):
    net.eval()
    result=torch.zeros(9,dtype=torch.float64,device=rows.device)
    for ix in rows[rank::2].split(BATCH//2):
        delta=models.predict(net,kind,data,ix,data["stats"])
        residual=delta-(data["a"][ix]-data["q"][ix])
        squared=residual.double().square()
        result[:6]+=squared.sum(0)
        result[6]+=len(ix)
        if detail:
            active=moving(data,ix)
            result[7]+=(squared*active[:,None]).sum()
            result[8]+=active.sum()
    dist.all_reduce(result)
    assert torch.isfinite(result).all() and result[6].item()==len(rows)
    rmse=(result[:6].sum()/(6*len(rows))).sqrt().item()
    if detail:
        assert result[8]>0
        return dict(rmse_rad=rmse,motion_rad=(result[7]/(6*result[8])).sqrt().item(),
                    motion_frames=int(result[8].item()),axis_rad=(result[:6]/len(rows)).sqrt().tolist())
    return rmse


def fit(kind,size,data,desc,rank):
    device=data["train"].device
    torch.cuda.reset_peak_memory_stats()
    model=models.make("video",kind).to(device)
    ddp=DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False)
    name,alg,lr,_=models.CONFIG["video"][kind]
    optimizer=getattr(torch.optim,alg)(model.parameters(),lr=lr,weight_decay=1e-4)
    torch.manual_seed(SEED+rank)
    rng=torch.Generator(device=device).manual_seed(SEED)
    ids=data["train"]
    diagnostic=ids[::max(1,len(ids)//2048)]
    curve=[]
    best=float("inf")
    best_epoch=0
    count=0
    label=f"{kind}_{size}"
    path=OUT/f"{label}.pt"
    dist.barrier()
    tic=perf_counter()
    for epoch in range(1,EPOCHS+1):
        ddp.train()
        order=ids[torch.randperm(len(ids),device=device,generator=rng)]
        seen=torch.zeros(len(ids),device=device,dtype=torch.int32)
        total=torch.zeros((),dtype=torch.float64,device=device)
        for batch in order.tensor_split(math.ceil(len(order)/BATCH)):
            ix=batch[rank::2]
            optimizer.zero_grad(set_to_none=True)
            loss=models.losses(ddp,kind,data,ix)
            (loss.sum()*(2/len(batch))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            total+=loss.detach().sum()
            seen[ix]+=1
            count+=len(ix)
        dist.all_reduce(total)
        dist.all_reduce(seen)
        assert torch.all(seen==1) and torch.isfinite(total)
        train=error(model,kind,data,diagnostic,rank)
        val=error(model,kind,data,data["val"],rank)
        curve.append(dict(epoch=epoch,loss=total.item()/len(ids),train_rad=train,validation_rad=val,
                          seconds=perf_counter()-tic))
        if val<best:
            best,best_epoch=val,epoch
            if rank==0:
                torch.save(dict(kind=kind,config=name,units="rad",seed=SEED,epoch=epoch,
                                split_sha256=desc["split_sha256"],episodes=size,
                                state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                                stats={k:v.detach().cpu() for k,v in data["stats"].items()}),path)
        if rank==0:
            print(label,epoch,"diagnostic",train,"validation",val,flush=True)
        if epoch-best_epoch>=PATIENCE:
            break
    vector=torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    first=vector.clone()
    dist.broadcast(first,src=0)
    workers=[None,None]
    dist.all_gather_object(workers,dict(rank=rank,name=torch.cuda.get_device_name(),rows=count,
         peak_mib=torch.cuda.max_memory_allocated()/2**20,identical=torch.equal(vector,first)))
    assert sum(w["rows"] for w in workers)==len(ids)*len(curve)
    assert all(w["identical"] and w["rows"]>0 for w in workers)
    dist.barrier()
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["split_sha256"]==desc["split_sha256"] and ck["epoch"]==best_epoch
    model.load_state_dict(ck["state_dict"],strict=True)
    measured=error(model,kind,data,data["val"],rank,detail=True)
    assert abs(measured["rmse_rad"]-best)<1.e-5
    return dict(algorithm=alg,lr=lr,epoch=best_epoch,**measured,curve=curve,workers=workers,
                diagnostic_frames=len(diagnostic),checkpoint=path.name,sha256=models.vf.digest(path))


def check():
    # Independent preflight on Kaggle CPU. No labels, raw images or model weights exported.
    torch.set_num_threads(3)
    records={}
    baselines={}
    for size in SIZES[:2]:
        data,desc=read(size,"cpu")
        assert len(desc["train"])==size and not set(desc["train"])&set(desc["validation"])
        assert torch.isfinite(data["x"]).all()
        baselines[size]={s:reference(data,data[s]) for s in ("train","val")}
        # Check both ranks' indexing before requesting the user's GPU session.
        batches=data["train"].tensor_split(math.ceil(len(data["train"])/BATCH))
        indices=torch.cat([b[r::2] for b in batches for r in range(2)])
        assert torch.equal(indices.sort().values,data["train"])
        assert all(2<=len(b)<=BATCH for b in batches)
        if records:
            assert desc["train"][:50]==records[50]["train"]
            assert desc["validation"]==records[50]["validation"]
            assert baselines[50]["val"]==baselines[size]["val"]
        ids=torch.where(data["left"]==0)[0]
        labels,valid=models.targets(data,ids)
        assert valid.sum()==len(ids) and not labels[:,1:].any()
        for kind in models.CONFIG["video"]:
            model=models.make("video",kind)
            values=models.losses(model,kind,data,ids[:8])
            assert torch.isfinite(values).all()
            values.mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            pred=models.predict(model.eval(),kind,data,ids[:8],data["stats"])
            assert torch.isfinite(pred).all() and pred.shape==(8,6)
        records[size]=desc
        del data
    (OUT/"scale_verified.json").write_text(json.dumps(records,indent=2))
    (OUT/"scale_reference.json").write_text(json.dumps(baselines,indent=2))


def main():
    rank=int(os.environ["LOCAL_RANK"])
    assert torch.cuda.device_count()==2 and int(os.environ["WORLD_SIZE"])==2
    assert all("T4" in torch.cuda.get_device_name(i) for i in range(2))
    torch.cuda.set_device(rank)
    device=torch.device("cuda",rank)
    dist.init_process_group("nccl")
    try:
        report=dict(seed=SEED,batch=BATCH,epochs=EPOCHS,patience=PATIENCE,noise=models.NOISE,
                    torch=str(torch.__version__),cuda=torch.version.cuda,splits={},runs={})
        from phase09_scale import ROOT
        proof,=ROOT.rglob("scale_verified.json")
        expected=json.loads(proof.read_text())
        for size in SIZES[:2]:
            d,desc=read(size,device)
            assert expected[str(size)]==desc
            report["splits"][str(size)]=desc
            for kind in models.CONFIG["video"]:
                record=fit(kind,size,d,desc,rank)
                report["runs"][f"{kind}_{size}"]=record
                if rank==0:
                    (OUT/"scale_gpu.json").write_text(json.dumps(report,indent=2,allow_nan=False))
                dist.barrier()
            del d
            torch.cuda.empty_cache()
        if rank==0:
            import matplotlib.pyplot as plt
            fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
            for ax,(key,r) in zip(axes.flat,report["runs"].items(),strict=True):
                for k in ("train_rad","validation_rad"):
                    ax.plot([p["epoch"] for p in r["curve"]],[p[k] for p in r["curve"]],label=k)
                ax.set(title=key,xlabel="Epoch",ylabel="First action RMSE (rad)")
                ax.legend()
            fig.savefig(OUT/"scale_curves.png",dpi=145)
            plt.close(fig)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        check()
    else:
        main()
