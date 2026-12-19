"""9r-e. Offline T4 x2. No Test in training or model choice."""
import argparse
import json
import os
from time import perf_counter

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from phase09_adapt import h, models, initialize, metrics, save, source, KINDS
from phase09_adapt_design import schedule, design, gpu_check_pair, nominated, BATCH, UPDATES
from phase09_adapt_prefix import subsets
from phase09_adapt_selection import WINNER, TRANSFER


def progress(**event):
    # Only rank zero emits these events. The parent notebook owns the display.
    print("SO101_PROGRESS", json.dumps(event), flush=True)


def fit(d, split, k, seed, mode, pretrained, rank):
    torch.cuda.reset_peak_memory_stats()
    net,meta = initialize(k,mode,pretrained,seed)
    net.to(d["q"].device)
    ddp = DDP(net,device_ids=[rank],broadcast_buffers=False)
    seedgen = seed+rank
    torch.manual_seed(seedgen)
    opt = torch.optim.AdamW(net.parameters(),lr=models.CONFIG["video"][k][2],weight_decay=.0001)
    n = len(d["train"])
    order = torch.as_tensor(schedule(n,seed),device=d["q"].device)
    assert torch.unique(order).numel()==n and BATCH%2==0
    name = f"{k}_{mode}_{len(split['train'])}_{seed}"
    path = h.OUT/(name+".pt")
    sums = torch.zeros((),device=d["q"].device,dtype=torch.float64)
    tic = perf_counter()
    curve = []
    if rank == 0:
        progress(name=name, step=0)
    for step, rows in enumerate(order,1):
        ddp.train()
        opt.zero_grad(set_to_none=True)
        loss = models.losses(ddp,k,d,rows[rank::2]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sums += loss.detach()
        if step%100==0:
            dist.all_reduce(sums)
            if rank==0:
                v = metrics(net,k,d,d["val"][::16],d["stats"])
                tr = metrics(net,k,d,d["train"][::max(1,n//512)],d["stats"])
                curve.append(dict(step=step,loss=sums.item()/200,train_deg=tr["rmse_deg"],
                                  val_deg=v["rmse_deg"],f1=v["close_f1"],seconds=perf_counter()-tic))
                progress(name=name, **curve[-1])
                (h.OUT/(name+"_curve.json")).write_text(json.dumps(curve,indent=2))
            sums.zero_()
            dist.barrier()
        elif rank == 0 and step % 20 == 0:
            progress(name=name, step=step)
    vec = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
    ref = vec.clone()
    dist.broadcast(ref,src=0)
    workers = [None,None]
    dist.all_gather_object(workers,dict(device=torch.cuda.get_device_name(),rank=rank,
                          same=bool(torch.equal(vec,ref)),rows=UPDATES*BATCH//2,
                          peak_mib=torch.cuda.max_memory_allocated()/2**20))
    assert all(w["same"] and w["rows"]>0 for w in workers)
    if rank==0:
        result = dict(kind=k,mode=mode,size=len(split["train"]),name=name,seed=seed,
                      curve=curve,workers=workers,split=split["split_sha256"],seen=n,**meta,
                      **metrics(net,k,d,d["val"],d["stats"]))
        result["sha256"] = save(net,k,split,d["stats"],result,path)
        ck = torch.load(path,map_location="cpu",weights_only=True)
        assert all(torch.equal(p.cpu(),ck["state_dict"][key]) for key,p in net.state_dict().items())
        result["seconds"] = perf_counter()-tic
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-pair", action="store_true")
    check = parser.parse_args().check_pair
    rank = int(os.environ["LOCAL_RANK"])
    assert torch.cuda.device_count()==2 and int(os.environ["WORLD_SIZE"])==2
    assert all("T4" in torch.cuda.get_device_name(i) for i in range(2))
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("nccl")
    try:
        tic = perf_counter()
        grid = list(design(WINNER,TRANSFER,KINDS))
        jobs = gpu_check_pair() if check else grid
        if check:
            assert set(jobs).isdisjoint(grid)
        if rank == 0:
            progress(total=len(jobs), updates=UPDATES)
        sources = {k:source(k) for k in KINDS if any(j[1]==k for j in jobs)}
        doc = dict(updates=UPDATES,batch=BATCH,
                   sources={k:triple[2] for k,triple in sources.items()},
                   torch=str(torch.__version__),cuda=torch.version.cuda,splits={},runs=[])
        if check:
            doc["study"] = "diffusion_pair"
        else:
            doc.update(winner=WINNER, transfer=TRANSFER)
        for n,d,split in subsets(torch.device("cuda",rank)):
            if not any(j[0] == n for j in jobs):
                continue
            doc["splits"][n] = split
            for size,k,seed,mode in jobs:
                if n!=size:
                    continue
                result = fit(d,split,k,seed,mode,sources[k][0].state_dict(),rank)
                if rank==0:
                    doc["runs"].append(result)
                    doc["elapsed_s"] = perf_counter()-tic
                    (h.OUT/"progress.json").write_text(json.dumps(doc,allow_nan=False))
                    progress(verified=len(doc["runs"]))
                dist.barrier()
            if n == max(j[0] for j in jobs):
                break
        if rank==0:
            assert len(doc["runs"])==len(jobs)
            if not check:
                doc["rollout"] = nominated(doc["runs"],WINNER)
            card = "adapt_pair.json" if check else "adapt_gpu.json"
            (h.OUT/card).write_text(json.dumps(doc,indent=2,allow_nan=False))
            print("Verified checkpoints",len(jobs),"seconds",doc["elapsed_s"],flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
