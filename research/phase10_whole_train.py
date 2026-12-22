"""One complete eligible real pass plus three augmented simulation examples per real image."""
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from phase10_full_label import identity,copy_file
from phase10_full_train import latest,expired
from phase10_full_teacher import top
from phase10_rpl_train import atomic,dump,rng,recover
from phase10_resume_amp import guarded_step
from phase10_whole_data import setup,batches
import phase10_rpl_bin as api

OUT=Path("/kaggle/working/rpl_whole_mix")


def consumed(table,cursor,rank):
    # Each step starts a fresh two-rank split, including the rebalanced tail.
    return sum((b-a+1-rank)//2 for a,b in table[1][:cursor])


def run(cfg,device,rank):
    seed=cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    jobs,tables,labels,bank=setup(cfg)
    real,nval=[len(t[0]) for t in tables]
    steps,vsteps=[len(t[1]) for t in tables]
    n=4*real
    signature=identity(cfg)
    assert cfg["epochs"]==1 and cfg["real"]==real and cfg["simulation"]==3*real
    model=api.model().to(device)
    net=DistributedDataParallel(model,device_ids=[rank],output_device=rank)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg["lr"],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=cfg["lr"]/20)
    scaler=torch.amp.GradScaler("cuda",init_scale=64.)
    totals=np.zeros(5,dtype=np.float64)
    valid=np.zeros(4,dtype=np.float64)
    samples=[0,0]
    step=validation=slot=retries=0
    saved=latest(OUT,signature)
    torch.manual_seed(seed+rank)
    if saved:
        ck,path=saved
        step,validation=ck["step"],ck["validation_step"]
        assert ck["config"]==cfg and ck["schedule"]==[steps,vsteps] and ck["world_size"]==2
        assert ck["cursor"]==step and 0<=step<=steps and 0<=validation<=vsteps and (not validation or step==steps)
        samples=ck["rank_samples"]
        assert samples==[4*consumed(tables[0],step,i) for i in (0,1)]
        totals[:]=ck["totals"]
        valid[:]=ck["validation"]
        assert valid[0]==(tables[1][1][validation-1][1] if validation else 0)
        retries=ck["fp32_retries"]
        slot=1-int(path.stem.split("-")[-1])
        model.load_state_dict(ck["net"],strict=True)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        assert sched.last_epoch==step
        recover(ck["rng"][rank],device)
        if rank==0 and path.parent!=OUT:
            for name in ("resume-0.pt","resume-1.pt","history.jsonl","precision.jsonl","final.pt","best.pt","progress.json"):
                src=path.with_name(name)
                if src.is_file() and not (OUT/name).exists():
                    atomic(OUT/name,lambda f:copy_file(src,f))
        print("Resume",rank,path,step,validation,flush=True)
        del ck,saved
    agreed=[None,None]
    dist.all_gather_object(agreed,(signature,step,validation,samples,slot))
    assert agreed[0]==agreed[1]
    started=time.monotonic()
    initial=samples[rank]
    offset=sum(samples)+int(valid[0])
    checkpoint=step
    record=np.zeros(5)
    stats=[{},{}]
    wait=compute=0.

    def report(event):
        if not rank:
            with (OUT/"precision.jsonl").open("a") as f:
                f.write(json.dumps(event,allow_nan=False)+"\n")

    def display(stage):
        if rank:
            return
        elapsed=max(.001,time.monotonic()-started)
        seen=sum(samples)
        done=seen+int(valid[0])
        dump(Path("fit.json"),dict(stage=stage,step=step,steps=steps,val_step=validation,
            val_steps=vsteps,epoch=1,train=n,val_n=nval,images=seen,real=seen//4,simulation=3*(seen//4),
            episodes=tables[0][2][step-1] if step else 0,targets=tables[0][2][-1],saved=checkpoint,
            speed=(done-offset)/elapsed,remaining=n+nval-done,rank_samples=samples,
            metrics=stats,scale=scaler.get_scale(),fp32_retries=retries,loss=float(record[0]),parts=record[1:].tolist(),
            mean=float(totals[0]/max(1,seen)),lr=sched.get_last_lr()[0],
            validation=dict(images=int(valid[0]),loss=float(valid[1]/max(1,valid[0])),
                            hit50=float(valid[2]/max(1,valid[0])),mean_iou=float(valid[3]/max(1,valid[0])))))

    def snapshot(done=False):
        nonlocal slot,checkpoint
        states=[None,None]
        dist.all_gather_object(states,rng(device))
        if not rank:
            path=OUT/f"resume-{slot}.pt"
            value=dict(signature=signature,config=cfg,world_size=2,net=model.state_dict(),
                       opt=opt.state_dict(),sched=sched.state_dict(),scaler=scaler.state_dict(),
                       rng=states,epoch=int(done),step=step,cursor=step,validation_step=validation,
                       totals=totals.tolist(),validation=valid.tolist(),rank_samples=samples,
                       fp32_retries=retries,schedule=[steps,vsteps],complete=done)
            if done:
                assert sum(samples)==n and valid[0]==nval and step==steps and validation==vsteps
                for name in ("best.pt","final.pt"):
                    atomic(OUT/name,lambda f:torch.save(dict(net=model.state_dict(),config=cfg,step=step,
                                                             epoch=1,validation=valid.tolist()),f))
            atomic(path,lambda f:torch.save(value,f))
            slot=1-slot
            checkpoint=step
            display("완료" if done else "저장")
            state=json.loads(Path("fit.json").read_text())
            state.update(completed=done,path=path.name,signature=signature)
            dump(OUT/"progress.json",state)
            with (OUT/"history.jsonl").open("a") as f:
                f.write(json.dumps(state,allow_nan=False)+"\n")
        dist.barrier(device_ids=[rank])

    if step==steps and validation==vsteps:
        if all((OUT/x).is_file() for x in ("final.pt","best.pt","progress.json")):
            state=json.loads((OUT/"progress.json").read_text())
            if state["completed"] and state["signature"]==signature:
                display("완료")
                return
        snapshot(True)
        return
    if not step:
        snapshot()
    display("복원" if step else "시작")
    for s,table in enumerate(tables):
        train=s==0
        net.train(train)
        start=step if train else validation
        if start==len(table[1]):
            continue
        stream=batches(jobs,table,rank,labels,bank if train else None,seed,start)
        tic=time.monotonic()
        for idx,raw in enumerate(stream,start):
            wait+=time.monotonic()-tic
            begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            batch={k:x.to(device,non_blocking=True) for k,x in raw.items()}
            count=len(batch["img"])
            a,b=table[1][idx]
            assert count==(4 if train else 1)*len(range(a+rank,b,2))
            begin.record()
            if train:
                loss,parts,retried=guarded_step(net,batch,opt,scaler,2*count/(4*(b-a)),idx+1,api.forward,report)
                retries+=int(retried)
                sched.step()
                samples[0]+=4*((b-a+1)//2)
                samples[1]+=4*((b-a)//2)
                step=idx+1
                result=torch.cat([loss.detach().view(1),parts.detach().flatten()]).float()*count
            else:
                with torch.no_grad():
                    loss,parts,pred=api.forward(net,batch)
                invalid=(~torch.isfinite(loss)).int()
                dist.all_reduce(invalid,op=dist.ReduceOp.MAX)
                if invalid.item():
                    raise FloatingPointError("Non-finite validation loss")
                conf,mask,_=top(pred)
                target=batch["masks"].bool()
                iou=(mask&target).sum((1,2))/(mask|target).sum((1,2)).clamp_min(1)
                iou=iou*(conf>=.25)
                result=torch.stack([loss.new_tensor(count),loss*count,(iou>=.5).sum(),iou.sum()]).float()
                validation=idx+1
            end.record()
            dist.all_reduce(result)
            result=result.cpu().numpy()
            compute+=begin.elapsed_time(end)/1000
            if train:
                totals+=result
                record=result/(4*(b-a))
            else:
                valid+=result
            if idx==start or (idx+1)%25==0 or idx+1==len(table[1]):
                elapsed=max(.001,time.monotonic()-started)
                stats=[None,None]
                dist.all_gather_object(stats,dict(rank=rank,train_sps=(samples[rank]-initial)/elapsed,
                                                 wait_s=wait,compute_s=compute))
                display("학습" if train else "검증")
                if expired(device):
                    snapshot(step==steps and validation==vsteps)
                    return
            if (idx+1)%cfg["save_steps"]==0 or (train and (step==steps or retried or step==25)):
                snapshot()
            tic=time.monotonic()
    snapshot(True)


if __name__=="__main__":
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device=torch.device("cuda",rank)
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==int(os.environ["WORLD_SIZE"])==2
    print("Rank",rank,torch.cuda.get_device_name(rank),flush=True)
    dist.init_process_group("nccl",timeout=timedelta(minutes=30),device_id=device)
    try:
        run(json.loads(Path("rpl.json").read_text()),device,rank)
    finally:
        dist.destroy_process_group()
