"""Offline pose forecasting only. Inputs and train targets from measured masks, never issue actions."""
from copy import deepcopy
from time import perf_counter
import json
import numpy as np
import torch
from torch import nn

from phase09_reobserve import Table, policy, h, scene
from phase09_prepose import instance, axes, wrap
from phase09_watch import sample

SEED=2200000
WINDOW=6
GROUPS=("vision","joints","tcp","both")


def readings(t,r,model,seed):
    # Passive kinematic camera snapshots at 10 Hz. FK poses are unrelated to the target.
    q=t.configure(seed,False)
    rng=np.random.default_rng(seed)
    loc=np.array([.18,.16])+rng.uniform(-.014,.014,2)
    speed=rng.uniform(-.003,.003,2)
    yaw=rng.uniform(-.7,.7)
    omega=rng.uniform(-.065,.065)
    phase=rng.uniform(0,6)
    t.place([scene.prop("block",loc,seed%7,yaw)])
    observed,robot,truth=[],[],[]
    for i in range(16):
        time=i if seed%3 else 4*np.sin(i/4)
        p=loc+speed*time
        a=yaw+omega*time
        raw=t.d.joint("block_free").qpos
        raw[:2]=p
        raw[3:]=[np.cos(a/2),0,0,np.sin(a/2)]
        t.d.qpos[t.qa[0]]=q[0]+.1*np.sin(i/5+phase)
        t.mj.mj_forward(t.m,t.d)
        _,z,cam=t.capture(r)
        ref=t.references(r,t.d.qpos[t.qa])["top"]
        z=z+rng.normal(0,.00015,z.shape)
        items=policy.observe((None,z,None,ref,cam),model)
        result=None
        if len(items)==1 and items[0].class_name=="block" and items[0].status=="visible":
            obs=instance(items[0],z,cam,i/10,None)
            pts=obs.xyz[obs.xyz[:,2]>.55*obs.item.top[2],:2]
            if len(pts)>=5:
                _,theta,xy=axes(pts)
                result=np.r_[xy,theta]
        observed.append(result)
        robot.append(np.r_[t.d.qpos[t.qa],t.tcp()])
        truth.append(np.r_[p,a])  # held separately for scoring
    return observed,np.array(robot),truth


def delta(x,anchor):
    return np.r_[(x[:2]-anchor[:2])*1000,np.rad2deg(wrap(x[2]-anchor[2],np.pi/2))]


def dataset(t,r,model,base,n,split):
    seq=[]
    for seed in range(base,base+n):
        measured,state,truth=readings(t,r,model,seed)
        for i in range(WINDOW,len(measured)):
            if split!="test" and measured[i] is None:
                continue
            for delay in (1,2,3):
                ids=list(range(i-WINDOW,i))
                valid=[j for j in ids if j<=i-delay and measured[j] is not None]
                if len(valid)<2:
                    continue
                last=valid[-1]
                anchor=measured[last]
                x=[]
                for j in ids:
                    d=delta(measured[j],anchor) if j in valid else np.zeros(3)
                    x.append(np.r_[d,j in valid,j-last,state[j]-state[last]])
                dest=truth[i] if split=="test" else measured[i]
                vel=-delta(measured[valid[-2]],anchor)*(i-last)/(last-valid[-2])
                seq.append((np.array(x),delta(dest,anchor),seed,i,delay,vel))
    return seq


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(14,24)
        self.pos=nn.Parameter(torch.randn(1,WINDOW,24)*.01)
        self.layer=nn.TransformerEncoderLayer(24,4,48,batch_first=True,dropout=.05)
        self.out=nn.Linear(24,3)

    def forward(self,x):
        return self.out(self.layer(self.embed(x)+self.pos)[:,-1])


def main():
    torch.set_num_threads(2)
    t,model=Table(),policy.load()
    with t.mj.Renderer(t.m,height=192,width=256) as r:
        train,val,test=[dataset(t,r,model,SEED+j*1000,n,k) for j,(k,n) in
                        enumerate((("train",32),("validation",8),("test",16)))]
    print(len(train),len(val),len(test),flush=True)
    scale=torch.tensor([5.,5.,10.])
    def tensors(g):
        return (torch.tensor(np.stack([a[0] for a in g]),dtype=torch.float32),
                torch.tensor(np.stack([a[1] for a in g]),dtype=torch.float32)/scale)
    x,y=tensors(train)
    std=x.std((0,1)).clamp(min=.0001)
    history,evals,settings=[],[],{}
    for kind in GROUPS:
        torch.manual_seed(SEED)
        keep=torch.ones(14)
        if kind not in ("joints","both"):
            keep[5:11]=0.
        if kind not in ("tcp","both"):
            keep[11:]=0.
        net=Predictor()
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        best=None
        xv,yv=tensors(val)
        tick=perf_counter()
        for epoch in range(1,21):
            net.train()
            total=0.
            for idx in torch.randperm(len(x)).split(64):
                opt.zero_grad()
                loss=nn.functional.smooth_l1_loss(net(x[idx]/std*keep),y[idx])
                loss.backward()
                opt.step()
                total+=float(loss.detach())*len(idx)
            net.eval()
            with torch.no_grad():
                score=float(nn.functional.smooth_l1_loss(net(xv/std*keep),yv))
            history.append(dict(kind=kind,epoch=epoch,train=total/len(x),validation=score))
            if best is None or score<best[0]:
                best=score,epoch,deepcopy(net.state_dict())
        net.load_state_dict(best[2])
        path=h.OUT/("temporal_"+kind+".pt")
        torch.save(dict(weights=best[2],std=std,mask=keep,scale=scale),path)
        settings[kind]=dict(epoch=best[1],sha=h.digest(path),seconds=perf_counter()-tick)
        with torch.no_grad():
            xt,yt=tensors(test)
            pred=(net(xt/std*keep)*scale).numpy()
            elapsed=[]
            for j in range(min(100,len(xt))):
                start=perf_counter()
                net(xt[j:j+1]/std*keep)
                elapsed.append(1000*(perf_counter()-start))
        settings[kind]["p95_ms"]=np.percentile(elapsed,95)
        for prediction,(_,gold,seed,i,delay,velocity) in zip(pred,test,strict=True):
            candidates={kind:prediction}
            if kind=="vision":
                candidates.update(hold=np.zeros(3),velocity=velocity,hybrid=(velocity+prediction)/2)
            for key,result in candidates.items():
                err=gold-result
                evals.append(dict(method=key,seed=seed,frame=i,delay=delay,error_mm=np.linalg.norm(err[:2]),
                                  deg=abs((err[2]+45)%90-45)))
    h.write("temporal.csv",evals)
    h.write("temporal_history.csv",history)
    (h.OUT/"temporal.json").write_text(json.dumps(dict(counts=[len(g) for g in (train,val,test)],
                                             models=settings,seed=SEED,torch=torch.__version__),indent=2))


if __name__=="__main__":
    main()
