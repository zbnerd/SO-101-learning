"""Manual two-T4, exactly one pass per selected frame. No implicit padding or restart."""
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import pickle
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from phase10_full_label import OUT,identity,inputs,copy_file
from phase10_full_batches import index,plan,loader
from phase10_full_teacher import top
from phase10_rpl_train import atomic,dump,rng,recover
import phase10_rpl_bin as api
from phase10_resume_amp import guarded_step


def latest(out,signature):
    files=set(out.glob("resume-*.pt"))|set(Path("/kaggle/input").rglob(out.name+"/resume-*.pt"))
    good=[]
    for path in sorted(files):
        try:
            ck=torch.load(path,map_location="cpu",weights_only=True)
            if ck["signature"]!=signature or len(ck["rng"])!=2:
                raise ValueError("Run mismatch")
            good.append((ck["step"],ck["validation_step"],ck["complete"],path))
            del ck
        except (ValueError,KeyError,IndexError,OSError,RuntimeError,EOFError,pickle.UnpicklingError) as exc:
            print("Skipping unreadable checkpoint",path,exc,flush=True)
    if not good:
        if files or any((out/name).exists() for name in ("progress.json","final.pt","history.jsonl")):
            raise RuntimeError("No matching intact optimizer checkpoint. Refusing to start over.")
        return None
    path=max(good)[-1]
    return torch.load(path,map_location="cpu",weights_only=True),path


def expired(device):
    value=torch.tensor([int(time.time()>=float(os.environ["RPL_UNTIL"]))],device=device)
    dist.all_reduce(value,op=dist.ReduceOp.MAX)
    return bool(value.item())


def run(cfg,device,rank):
    seed=cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    t,flags,held=inputs(cfg)
    data,fingerprint=index(cfg,t,flags,held,rank)
    signature=identity([identity(cfg),fingerprint])
    tables=[plan(r,cfg["batch"],rank,seed if s==0 else None) for s,r in enumerate(data)]
    n,val_n=[len(table[0]) for table in tables]
    steps,val_steps=[len(table[1]) for table in tables]
    assert cfg["epochs"]==1
    model=api.model().to(device)
    net=DistributedDataParallel(model,device_ids=[rank],output_device=rank)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                          lr=cfg["lr"],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=cfg["lr"]/20)
    scaler=torch.amp.GradScaler("cuda",init_scale=64.)
    step=validation=slot=0
    totals=np.zeros(5,dtype=np.float64)
    valid=np.zeros(4,dtype=np.float64)
    samples=[0,0]
    source=None
    saved=latest(OUT,signature)
    manifest=json.loads(Path("recovery.json").read_text())
    if not saved or signature!=manifest["receipt"]["signature"] or saved[0]["step"]<16200:
        raise RuntimeError("Full-Real v2 resume required. Refusing to restart.")
    torch.manual_seed(seed+rank)
    retries=0
    if saved:
        ck,source=saved
        step,validation=ck["step"],ck["validation_step"]
        assert 0<=step<=steps and 0<=validation<=val_steps and (step==steps or not validation)
        assert ck["world_size"]==2 and ck["cursor"]==step and ck["schedule"]==[steps,val_steps]
        assert ck["inventory"]==fingerprint and ck["config"]==cfg
        slot=1-int(source.stem.split("-")[-1])
        model.load_state_dict(ck["net"],strict=True)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        precision=ck["scaler"].copy()
        retries=ck.get("fp32_retries",0)
        if "recovery_sources" not in ck:
            if step!=16200:
                raise ValueError("Unexpected parent cursor")
            precision.update(scale=min(64.,precision["scale"]),_growth_tracker=0)
        elif ck["recovery_sources"]!=manifest["sources"]:
            raise ValueError("Recovery version mismatch")
        scaler.load_state_dict(precision)
        print("Resume",rank,step,validation,"scale",precision["scale"],flush=True)
        totals[:]=ck["totals"]
        valid[:]=ck["validation"]
        samples=ck["rank_samples"]
        assert sum(samples)==(tables[0][1][step-1][1] if step else 0)
        assert sched.last_epoch==step
        recover(ck["rng"][rank],device)
        if not rank and source.parent!=OUT:
            for path in [source,source.with_name("history.jsonl")]:
                if path.is_file():
                    atomic(OUT/path.name,lambda f:copy_file(path,f))
        del saved,ck
    agreement=[None,None]
    dist.all_gather_object(agreement,(step,validation,signature,samples))
    assert agreement[0]==agreement[1]
    started=last=time.monotonic()
    offset=sum(samples)+int(valid[0])
    checkpoint=step
    record=np.zeros(5)
    stats=[{},{}]
    wait=compute=0.
    initial=samples[rank]

    def report(event):
        if rank==0:
            with (OUT/"precision.jsonl").open("a") as f:
                f.write(json.dumps(event,allow_nan=False)+"\n")
            print(event,flush=True)

    def display(stage):
        if rank:
            return
        elapsed=max(.001,time.monotonic()-started)
        done=sum(samples)+int(valid[0])
        dump(Path("fit.json"),dict(stage=stage,step=step,steps=steps,val_step=validation,
            val_steps=val_steps,epoch=1,train=n,val_n=val_n,images=sum(samples),
            episodes=tables[0][2][step-1] if step else 0,targets=tables[0][2][-1],saved=checkpoint,
            speed=(done-offset)/elapsed,remaining=n+val_n-done,rank_samples=samples,
            metrics=stats,scale=scaler.get_scale(),fp32_retries=retries,loss=float(record[0]),parts=record[1:].tolist(),
            mean=float(totals[0]/max(1,sum(samples))),lr=sched.get_last_lr()[0],
            validation=dict(images=int(valid[0]),loss=float(valid[1]/max(1,valid[0])),
                            hit50=float(valid[2]/max(1,valid[0])),mean_iou=float(valid[3]/max(1,valid[0])))))

    def snapshot(done=False):
        nonlocal slot,checkpoint
        states=[None,None]
        dist.all_gather_object(states,rng(device))
        if not rank:
            sample=OUT/f"resume-{slot}.pt"
            value=dict(signature=signature,config=cfg,world_size=2,net=model.state_dict(),
                       opt=opt.state_dict(),sched=sched.state_dict(),scaler=scaler.state_dict(),
                       rng=states,epoch=int(done),step=step,cursor=step,validation_step=validation,
                       totals=totals.tolist(),validation=valid.tolist(),rank_samples=samples,
                       inventory=fingerprint,recovery_sources=manifest["sources"],fp32_retries=retries,schedule=[steps,val_steps],complete=done)
            if done:
                assert sum(samples)==n and valid[0]==val_n and step==steps and validation==val_steps
                exported=dict(net=model.state_dict(),config=cfg,step=step,epoch=1,
                              validation=valid.tolist(),inventory=fingerprint,recovery_sources=manifest["sources"])
                for name in ("best.pt","final.pt"):
                    atomic(OUT/name,lambda f:torch.save(exported,f))
            atomic(sample,lambda f:torch.save(value,f))
            slot=1-slot
            checkpoint=step
            display("완료" if done else "저장")
            state=json.loads(Path("fit.json").read_text())
            state.update(completed=done,path=sample.name,signature=signature)
            dump(OUT/"progress.json",state)
            with (OUT/"history.jsonl").open("a") as f:
                f.write(json.dumps(state,allow_nan=False)+"\n")
        dist.barrier(device_ids=[rank])

    if source is not None and step==steps and validation==val_steps and (OUT/"progress.json").exists():
        if all((OUT/name).is_file() for name in ("final.pt","best.pt")):
            info=json.loads((OUT/"progress.json").read_text())
            if info["completed"] and info["signature"]==signature:
                display("완료")
                return
    if source is None:
        snapshot()
    display("복원" if source else "시작")
    for s,table in enumerate(tables):
        training=s==0
        net.train(training)
        start=step if training else validation
        if start==len(table[1]):
            continue
        display("학습 입력" if training else "검증 입력")
        batches=loader(t["jobs"],table,rank,start,seed+s)
        tic=time.monotonic()
        for idx,raw in enumerate(batches,start):
            wait+=time.monotonic()-tic
            begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            batch={k:x.to(device,non_blocking=True) for k,x in raw.items()}
            count=len(batch["img"])
            a,b=table[1][idx]
            assert count==len(range(a+rank,b,2))
            begin.record()
            if training:
                loss,parts,retried=guarded_step(net,batch,opt,scaler,2*count/(b-a),
                                                idx+1,api.forward,report)
                retries+=int(retried)
                sched.step()
                samples[0]+=(b-a+1)//2
                samples[1]+=(b-a)//2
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
            if training:
                totals+=result
                record=result/(b-a)
            else:
                valid+=result
            if idx==start or (idx+1)%25==0 or idx+1==len(table[1]):
                elapsed=max(.001,time.monotonic()-started)
                stats=[None,None]
                dist.all_gather_object(stats,dict(rank=rank,train_sps=(samples[rank]-initial)/elapsed,
                                                 wait_s=wait,compute_s=compute))
                display("학습" if training else "검증")
                if expired(device):
                    snapshot()
                    return
            if ((idx+1)%cfg["save_steps"]==0 or (training and
                    (step==steps or retried or (step<=16400 and step%25==0)))):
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
