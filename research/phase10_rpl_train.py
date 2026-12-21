"""Shared two-rank trainer. Only the user's Kaggle Run All starts this file."""
from pathlib import Path
import hashlib
import json
import math
import os
import random
import pickle
import shutil
import subprocess
import time
from datetime import timedelta
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader


def atomic(path,writer):
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,path)


def dump(path,content):
    atomic(path,lambda f:f.write(json.dumps(content,indent=2,allow_nan=False).encode()))


def rng(device):
    alg,keys,*tail=np.random.get_state()
    return (torch.get_rng_state(),torch.cuda.get_rng_state(device),(alg,keys.tolist(),*tail),random.getstate())


def recover(state,device):
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1],device)
    np.random.set_state(state[2])
    random.setstate(state[3])


def latest(out,signature):
    # Same-session reruns and read-only mounted Save Outputs use the same checkpoint contract.
    files=[*out.glob("resume-*.pt"),*Path("/kaggle/input").rglob(out.name+"/resume-*.pt")]
    valid=[]
    for path in files:
        try:
            state=torch.load(path,weights_only=True,map_location="cpu")
            if state["signature"]==signature and len(state["rng"])==2:
                valid.append((int(state["step"]),path))
            else:
                print("Incompatible checkpoint",path,flush=True)
        except (ValueError,RuntimeError,KeyError,EOFError,OSError,pickle.UnpicklingError) as exc:
            print("Checkpoint unreadable",path,str(exc),flush=True)
    if not valid:
        if files or (out/"progress.json").exists() or (out/"best.pt").exists():
            raise RuntimeError("정상 호환 체크포인트를 복원할 수 없습니다. 자동 초기화 중단")
        return None
    step,path=max(valid)
    print("Resume",path,"step",step,flush=True)
    return torch.load(path,weights_only=True,map_location="cpu"),path


def display(step,total,ep,loss,mean,lr,t0,initial,batch,extra):
    seconds=time.monotonic()-t0
    rate=(step-initial)/max(seconds,.001)
    print(f"Epoch {ep} | {step}/{total} ({100*step/total:.1f}%) | Loss {loss:.5f} | 평균 {mean:.5f} | "
          f"LR {lr:.3g} | {rate*batch:.1f} samples/s | ETA {timedelta(seconds=round((total-step)/max(rate,1e-6)))} | "
          f"GPU당 {step*batch//2} samples | {extra}",flush=True)
    cmd=["nvidia-smi","--query-gpu=index,utilization.gpu,memory.used,memory.total","--format=csv,noheader,nounits"]
    try:
        for line in subprocess.check_output(cmd,text=True,timeout=3).splitlines():
            i,u,m,t=line.split(", ")
            print(f"GPU {i} {u}% VRAM {m}/{t} MiB",flush=True)
    except (OSError,subprocess.SubprocessError,ValueError) as exc:
        print("nvidia-smi",exc,flush=True)


def train(cfg,rank,device):
    if cfg["kind"]=="seg":
        import phase10_rpl_vision as api
    else:
        import phase10_rpl_routes as api
        api.configure(cfg)
    epochs=cfg["epochs"]
    batch=cfg["batch"]
    signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    out=Path("/kaggle/working")/("rpl_"+cfg["kind"])
    out.mkdir(exist_ok=True)
    seed=cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model=api.model().to(device)
    net=DistributedDataParallel(model,device_ids=[rank],output_device=rank)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg["lr"],weight_decay=1.e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=cfg["lr"]/20)
    scaler=torch.amp.GradScaler("cuda",init_scale=64.)
    train_set,val_set=api.data(cfg["index"])
    n=len(train_set)
    if not n or not val_set or n%2 or len(val_set)%2 or batch%2:
        raise ValueError("DDP requires two nonempty equal shards without padding")
    steps=math.ceil(n/batch)
    total=steps*epochs
    if not rank:
        print(cfg, "Train",n,"Validation",len(val_set),"DDP World Size 2",flush=True)
    def loader(source,ids):
        # Keep the pilot split in host RAM. Preload the next page through the pinning thread.
        return DataLoader(source,sampler=ids,batch_size=batch//2,collate_fn=api.collate,
                          num_workers=0,pin_memory=True,generator=torch.Generator().manual_seed(seed))
    def move(data):
        return {k:v.to(device,non_blocking=True) for k,v in data.items()}
    log=[]
    best=-math.inf
    epoch=cursor=step=0
    cumulative=0.
    restored=latest(out,signature)
    torch.manual_seed(seed+rank)
    if restored:
        state,source=restored
        model.load_state_dict(state["net"],strict=True)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        epoch,cursor,step=state["epoch"],state["cursor"],state["step"]
        log,best,cumulative=state["log"],state["best"],state["cumulative"]
        if step!=steps*epoch+cursor or not 0<=cursor<=steps or len(log)!=epoch:
            raise RuntimeError("Checkpoint cursor mismatch")
        recover(state["rng"][rank],device)
        if not rank and source.parent!=out:
            for artifact in (source,source.with_name("best.pt"),source.with_name("progress.json")):
                if artifact.exists() and not (out/artifact.name).exists():
                    shutil.copyfile(artifact,out/artifact.name)
        del state,restored
    agreement=[None,None]
    dist.all_gather_object(agreement,(epoch,cursor,step,signature))
    assert agreement[0]==agreement[1]
    initial=step
    start=last=time.monotonic()
    def save(epoch,cursor):
        states=[None,None]
        dist.all_gather_object(states,rng(device))
        if not rank:
            path=out/f"resume-{(step//20+epoch)%2}.pt"
            record=dict(signature=signature,config=cfg,net=model.state_dict(),opt=opt.state_dict(),
                        sched=sched.state_dict(),scaler=scaler.state_dict(),rng=states,epoch=epoch,
                        cursor=cursor,step=step,log=log,best=best,cumulative=cumulative)
            atomic(path,lambda f:torch.save(record,f))
            dump(out/"progress.json",dict(step=step,epoch=epoch,cursor=cursor,total=total,
                 saved=str(path),completed=epoch==epochs,mean=cumulative/max(1,step),history=log))
            print("저장 완료",step,path,flush=True)
        dist.barrier(device_ids=[rank])
    if not step:
        save(0,0)
    while epoch<epochs:
        net.train()
        if hasattr(api,"training"):
            api.training(model)
        ids=torch.randperm(n,generator=torch.Generator().manual_seed(seed+epoch)).tolist()
        ids=ids[cursor*batch+rank::2]
        for raw in loader(train_set,ids):
            opt.zero_grad(set_to_none=True)
            data=move(raw)
            with torch.autocast("cuda",dtype=torch.float16):
                loss,parts,_=api.forward(net,data)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
            scaler.step(opt)
            scaler.update()
            step+=1
            cursor+=1
            values=torch.cat([loss.detach().float().reshape(1),parts.detach().flatten().float()])
            dist.all_reduce(values)
            values=values.cpu().numpy()/2
            cumulative+=float(values[0])
            if not rank and (step==initial+1 or time.monotonic()-last>=8 or cursor==steps):
                display(step,total,epoch+1,values[0],cumulative/step,sched.get_last_lr()[0],start,initial,batch,
                        dict(zip(cfg["loss"],values[1:].round(5).tolist())))
                last=time.monotonic()
            if step%20==0 and cursor<steps:
                save(epoch,cursor)
        assert cursor==steps
        net.eval()
        samples=[]
        costs=[]
        with torch.no_grad():
            for raw in loader(val_set,list(range(rank,len(val_set),2))):
                data=move(raw)
                loss,parts,pred=api.forward(net,data)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite validation loss")
                costs.append(float(loss))
                samples.extend(api.score(data,pred))
        results=[None,None]
        dist.all_gather_object(results,(samples,costs))
        metric=api.report(results[0][0]+results[1][0])
        val=float(np.mean(results[0][1]+results[1][1]))
        objective=(float(np.mean([metric[k]["mask_ap"] for k in ("round_bin","square_bin")]))
                   if cfg["kind"]=="seg" else -val)
        log.append(dict(epoch=epoch+1,step=step,validation_loss=val,metrics=metric,
                        mean_train_loss=(cumulative-(log[-1]["sum"] if log else 0.))/steps,sum=cumulative))
        if not rank:
            print("검증",json.dumps(log[-1]),flush=True)
            if objective>best:
                atomic(out/"best.pt",lambda f:torch.save(dict(net=model.state_dict(),config=cfg,
                                                    metric=metric,epoch=epoch+1,step=step),f))
        best=max(objective,best)
        sched.step()
        epoch+=1
        cursor=0
        save(epoch,cursor)
    if not rank:
        print("학습 완료 · Save Version → Quick Save → Save Output",out,flush=True)


if __name__=="__main__":
    rank=int(os.environ["LOCAL_RANK"])
    device=torch.device("cuda",rank)
    torch.cuda.set_device(device)
    assert int(os.environ["WORLD_SIZE"])==torch.cuda.device_count()==2
    print("GPU",rank,torch.cuda.get_device_name(device),flush=True)
    dist.init_process_group("nccl",device_id=device)
    try:
        train(json.loads(Path("rpl.json").read_text()),rank,device)
    finally:
        dist.destroy_process_group()
