"""One data pass, four independent offline objectives. User-triggered Kaggle T4 x2 only."""
import os
import time
from datetime import timedelta
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from phase10_full_label import identity,copy_file
from phase10_full_train import latest,expired
from phase10_rpl_train import atomic,dump,rng,recover
from phase10_action_data import read,batches,move
from phase10_action_models import KEYS,Policies
from phase10_resume_amp import guarded_step

OUT=Path("/kaggle/working/rpl_actions_real")


def policy_loss(net,batch):
    parts=net(*batch).float()
    return parts.sum(),parts,None


def run(cfg,device,rank):
    if cfg["mode"]!="scratch" or cfg["epochs"]!=1:
        raise ValueError("Research split requires a clean initialization")
    seed=cfg["seed"]
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    t,views,stats,tables=read(cfg)
    sizes=[len(x[0]) for x in tables]
    steps=[len(x[1]) for x in tables]
    model=Policies(cfg,len(t["vocab"]),stats).to(device)
    ddp=DistributedDataParallel(model,device_ids=[rank],output_device=rank)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg["lr"],weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps[0],eta_min=cfg["lr"]/20)
    scaler=torch.amp.GradScaler("cuda",init_scale=64.)
    signature=identity(cfg)
    OUT.mkdir(exist_ok=True,parents=True)
    cursors=[0,0]
    # Per split, columns are loss by model, first-action MAE by model, window count.
    totals=np.zeros((2,2,9),float)
    samples=[0,0]
    current=np.zeros(4)
    last=slot=0
    retries=0
    state=latest(OUT,signature)
    torch.manual_seed(seed+rank)
    if state:
        ck,path=state
        cursors=[ck["step"],ck["validation_step"]]
        assert ck["world_size"]==2 and ck["config"]==cfg and ck["schedule"]==steps
        assert all(0<=a<=b for a,b in zip(cursors,steps)) and (not cursors[1] or cursors[0]==steps[0])
        model.load_state_dict(ck["net"],strict=True)
        opt.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        retries=ck["fp32_retries"]
        totals[:]=ck["totals"]
        samples=ck["rank_samples"]
        for i,c in enumerate(cursors):
            assert totals[i,0,-1]==(tables[i][1][c-1][1] if c else 0)
        assert sum(samples)==totals[0,0,-1] and scheduler.last_epoch==cursors[0]
        last=cursors[0]
        slot=1-int(path.stem[-1])
        recover(ck["rng"][rank],device)
        if path.parent!=OUT and not rank:
            for source in (path,path.with_name("history.jsonl"),path.with_name("precision.jsonl")):
                if source.exists():
                    atomic(OUT/source.name,lambda f:copy_file(source,f))
        del ck,state
    agreement=[None,None]
    dist.all_gather_object(agreement,(signature,cursors,samples))
    assert agreement[0]==agreement[1]
    offset=int(totals[:,0,-1].sum())
    local_start=samples[rank]
    start=time.monotonic()
    times=[{},{}]
    wait=compute=0.
    act_sd=torch.as_tensor(stats["action_sd"],device=device)

    def report(event):
        if not rank:
            with (OUT/"precision.jsonl").open("a") as f:
                f.write(json.dumps(event,allow_nan=False)+"\n")

    def display(stage):
        if rank:
            return
        n=int(totals[:,0,-1].sum())
        means=totals[:,:,:8]/np.maximum(1,totals[:,:,8:])
        row=dict(stage=stage,cursors=cursors,steps=steps,epoch=1,images=n,total=sum(sizes),
                 train=int(totals[0,0,-1]),val=int(totals[1,0,-1]),speed=(n-offset)/max(time.monotonic()-start,.001),
                 episodes=tables[0][2][cursors[0]-1] if cursors[0] else 0,targets=tables[0][2][-1],
                 loss=current.tolist(),average=means[0,0,:4].tolist(),val_loss=means[1,0,:4].tolist(),
                 mae=means[1,0,4:].tolist(),proxy_mae=means[1,1,4:].tolist(),
                 val_candidates=int(totals[1,1,8]),models=KEYS,rank_samples=samples,stats=times,
                 saved=last,lr=scheduler.get_last_lr()[0],fp32_retries=retries)
        dump(Path("actions-live.json"),row)
        return row

    def save(done=False):
        nonlocal slot,last
        states=[None,None]
        dist.all_gather_object(states,rng(device))
        if not rank:
            last=cursors[0]
            if done:
                assert cursors==steps and totals[:,0,8].tolist()==sizes
                for i,k in enumerate(KEYS):
                    record=dict(config=cfg,kind=k,net=model.networks[k].state_dict(),epoch=1,
                                stats={name:torch.as_tensor(x) for name,x in stats.items()},step=last)
                    atomic(OUT/(k+"-final.pt"),lambda f:torch.save(record,f))
            ck=dict(signature=signature,config=cfg,net=model.state_dict(),opt=opt.state_dict(),
                    scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),step=last,
                    epoch=int(done),cursor=last,validation_step=cursors[1],rank_samples=samples,
                    totals=totals.tolist(),rng=states,world_size=2,schedule=steps,complete=done,
                    fp32_retries=retries)
            path=OUT/f"resume-{slot}.pt"
            atomic(path,lambda f:torch.save(ck,f))
            slot=1-slot
            row=display("완료" if done else "저장")
            row.update(signature=signature,completed=done,path=path.name)
            dump(OUT/"progress.json",row)
            with (OUT/"history.jsonl").open("a") as f:
                f.write(json.dumps(row,allow_nan=False)+"\n")
        dist.barrier(device_ids=[rank])

    display("복원" if offset else "시작")
    if not offset:
        save()
    for s,table in enumerate(tables):
        if cursors[s]==steps[s]:
            continue
        ddp.train(not s)
        first=cursors[s]
        tic=time.monotonic()
        for i,raw in enumerate(batches(t,views,stats,table,rank,first,seed+s),first):
            wait+=time.monotonic()-tic
            b,weak=move(raw,device)
            a,z=table[1][i]
            assert len(weak)==len(range(a+rank,z,2))
            begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            retried=False
            if not s:
                _,losses,retried=guarded_step(ddp,b,opt,scaler,2/(z-a),i+1,policy_loss,
                                              report,groups=model.networks.values())
                retries+=int(retried)
                scheduler.step()
                samples[0]+=(z-a+1)//2
                samples[1]+=(z-a)//2
                error=torch.zeros_like(losses)
            else:
                with torch.no_grad():
                    losses=ddp(*b).float()
                proposals=model.actions(*b[:-1],seed+2*i+rank)
                error=torch.stack([((proposals[k][:,0]-b[-1][:,0])*act_sd).abs().mean(1)
                                   for k in KEYS],1)
            end.record()
            values=torch.cat([losses.detach(),error,torch.ones_like(error[:,:1])],1)
            total=torch.stack([values.sum(0),(values*weak[:,None]).sum(0)])
            dist.all_reduce(total)
            if not torch.isfinite(total).all():
                raise FloatingPointError("Non-finite validation or reduction")
            local=total.cpu().numpy()
            compute+=begin.elapsed_time(end)/1000
            totals[s]+=local
            current=local[0,:4]/(z-a)
            cursors[s]=i+1
            if i==first or (i+1)%20==0 or (i+1)==steps[s]:
                times=[None,None]
                dist.all_gather_object(times,dict(wait_s=wait,compute_s=compute,
                                       rate=(samples[rank]-local_start)/max(time.monotonic()-start,.001)))
                display("검증" if s else "학습")
                if expired(device):
                    save()
                    return
            if retried or (i+1)%cfg["save_steps"]==0 or (not s and (i+1)==steps[0]):
                save()
            tic=time.monotonic()
    save(True)


if __name__=="__main__":
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device=torch.device("cuda",rank)
    print("GPU",rank,torch.cuda.get_device_name(rank),flush=True)
    assert torch.cuda.device_count()==int(os.environ["WORLD_SIZE"])==2
    dist.init_process_group("nccl",timeout=timedelta(minutes=30),device_id=device)
    try:
        run(json.loads(Path("rpl.json").read_text()),device,rank)
    finally:
        dist.destroy_process_group()
