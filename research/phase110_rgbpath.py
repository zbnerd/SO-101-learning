"""Camera-conditioned six-axis reference generator. Offline only, no actuator interface."""
from pathlib import Path
import sys, hashlib
from time import perf_counter
import numpy as np
import torch
from torch import nn

SEEDS = (110,2110)
EPOCHS = 12
BATCH = 128


def inputs(q):
    return torch.cat((q[:,-1],(q[:,-1:]-q[:,:-1]).flatten(1)),dim=1)


class PathNet(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual=visual
        self.state=nn.Sequential(nn.Linear(36,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        if self.visual:
            layers=[]
            for a,b in ((6,12),(12,24),(24,32)):
                layers.extend([nn.Conv2d(a,b,3,2,1),nn.BatchNorm2d(b),nn.SiLU()])
            self.images=nn.Sequential(*layers,nn.Flatten(),nn.Linear(32*3*4,64),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(128 if visual else 64,128),nn.SiLU(),
                                nn.Dropout(.1),nn.Linear(128,180))

    def forward(self,x,rgb):
        features=self.state(x)
        if self.visual:
            image=self.images(rgb.flatten(1,2).float()/63.75-2)
            features=torch.cat((features,image),dim=1)
        return self.head(features).reshape(-1,30,6)


def generate(model,stats,q,rgb):
    if q.shape[1:]!=(6,6) or rgb.shape[1:]!=(2,3,24,32) or len(q)!=len(rgb):
        raise ValueError('Expected paired state and camera observations')
    mu,sd,scale=stats
    return q[:,-1:]+model((inputs(q)-mu)/sd,rgb)*scale


def predict(path,q,rgb):
    """q is B x 6 x 6 in dataset units. rgb is B x 2 x 3 x 24 x 32, uint8."""
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=PathNet(ck['visual'])
    model.load_state_dict(ck['weights'])
    if not np.isfinite(q).all() or rgb.dtype!=np.uint8:
        raise ValueError('invalid sequence')
    with torch.inference_mode():
        return generate(model.eval(),ck['stats'],torch.as_tensor(q,dtype=torch.float32),
                        torch.as_tensor(rgb)).numpy()


def metrics(error):
    return dict(mae=error.abs().mean().item(),rmse=error.square().mean().sqrt().item(),
                end_mae=error[:,-1].abs().mean().item(),arm_mae=error[:,:,:5].abs().mean().item(),
                grip_mae=error[:,:,5].abs().mean().item())


def groups(ep,split):
    # A lockbox inside the original validation set. Never fit or pick on these episodes.
    eligible=np.unique(ep[split=='validation'])
    shuffled=np.random.default_rng(110).permutation(eligible)
    sets=dict(val=shuffled[::2],held=shuffled[1::2],probe=np.unique(ep[split=='probe']))
    return {k:torch.from_numpy(np.flatnonzero(np.isin(ep,v))) for k,v in sets.items()}


def main(root):
    from phase110_clips import OUT
    from phase109_recovery_score import save, write
    torch.set_num_threads(1)
    with np.load(root/'clips.npz',allow_pickle=False) as f:
        ep,split=f['episode'],f['split']
        q,y,rgb=map(torch.from_numpy,(f['q'],f['y'],f['rgb']))
    seen=np.random.default_rng(110).permutation(np.unique(ep[split=='train']))
    sets=groups(ep,split)
    assert not np.any(split=='test') and min(len(sets[k]) for k in ('val','held'))>0
    save(OUT/'rgb_design.json',dict(train_order=seen.tolist(), cohorts={k:np.unique(ep[x.numpy()]).tolist()
       for k,x in sets.items()},seeds=SEEDS,epochs=EPOCHS,batch=BATCH,lr=.002,optimizer='AdamW',
       loss='normalized MSE',select='lowest validation MAE',baseline='hold measured q(t)',
       primary='mean absolute error over 30 x 6 future commands on held',fraction=[.25,1.]))
    history,checkpoints,summary,curves,episodes=[],[],[],[],[]
    by={}
    start=perf_counter()
    def report(size,method,tag,ix,out):
        actual=y[ix]
        err=out-actual
        key=dict(size=size,method=method,group=tag)
        summary.append(dict(**key,n=len(ix),episodes=len(np.unique(ep[ix.numpy()])),**metrics(err)))
        for i,e in enumerate(err.abs().mean((0,2))):
            curves.append(dict(**key,frame=i+1,mae=e.item()))
        for code in np.unique(ep[ix.numpy()]):
            subset=ep[ix.numpy()]==code
            episodes.append(dict(**key,episode=code,windows=int(subset.sum()),**metrics(err[subset])))
    for size in (.25,1.0):
        train=torch.from_numpy(np.flatnonzero(np.isin(ep,seen[:round(size*len(seen))])))
        assert np.all(split[train.numpy()]=='train')
        x=inputs(q)
        stats=x[train].mean(0),x[train].std(0).clamp_min(1e-5),(y[train]-q[train,-1:]).std((0,1)).clamp_min(1e-5)
        for visual in (False,True):
            method='rgb' if visual else 'state'
            by[size,method]=[]
            for s in SEEDS:
                tic=perf_counter()
                torch.manual_seed(s)
                rng=torch.Generator().manual_seed(s)
                model=PathNet(visual)
                opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
                schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0001)
                dst=root/f'{method}_{int(100*size)}_{s}.pt'
                best=float('inf')
                for epoch in range(EPOCHS):
                    model.train()
                    total=0.
                    for ix in train[torch.randperm(len(train),generator=rng)].split(BATCH):
                        opt.zero_grad(set_to_none=True)
                        pred=generate(model,stats,q[ix],rgb[ix])
                        loss=(((pred-y[ix])/stats[-1])**2).mean()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                        opt.step()
                        total+=loss.item()*len(ix)
                    schedule.step()
                    model.eval()
                    with torch.inference_mode():
                        def score(ids):
                            errors=[generate(model,stats,q[ix],rgb[ix])-y[ix] for ix in ids.split(256)]
                            return torch.cat(errors).abs().mean().item()
                        val=score(sets['val'])
                        fit=score(train)
                    history.append(dict(size=size,method=method,seed=s,epoch=epoch+1,loss=total/len(train),
                                        train_mae=fit,val_mae=val,seconds=perf_counter()-tic))
                    if val<best:
                        best,chosen=val,epoch+1
                        torch.save(dict(weights=model.state_dict(),stats=stats,visual=visual),dst)
                info=dict(size=size,method=method,seed=s,epoch=chosen,val_mae=best,name=dst.name,
                          sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),params=sum(v.numel() for v in model.parameters()),
                          episodes=len(np.unique(ep[train.numpy()])),windows=len(train),seconds=perf_counter()-tic)
                checkpoints.append(info)
                by[size,method].append(dst)
                write(OUT/'rgb_learning.csv',history)
                print('TRAIN',size,method,s,chosen,round(best,4),round(info['seconds'],2),flush=True)
    # All checkpoints are fixed before inspecting held-out data.
    write(OUT/'rgb_checkpoints.csv',checkpoints)
    timings=[]
    for tag,ix in sets.items():
        if not len(ix):
            continue
        report(0,'hold',tag,ix,q[ix,-1:].expand(-1,30,-1))
        for (size,method),files in by.items():
            def batch(order):
                preds=[]
                for f in files:
                    ck=torch.load(f,weights_only=True,map_location='cpu')
                    net=PathNet(ck['visual']).eval()
                    net.load_state_dict(ck['weights'])
                    with torch.inference_mode():
                        pred=torch.cat([generate(net,ck['stats'],q[i],rgb[j])
                                      for i,j in zip(ix.split(256),order.split(256))])
                        if tag=='held' and torch.equal(ix,order):
                            ii=ix[:1]
                            assert np.allclose(pred[:1].numpy(),predict(f,q[ii].numpy(),rgb[ii].numpy()),atol=.0002)
                            t=[]
                            for j in range(110):
                                t0=perf_counter()
                                generate(net,ck['stats'],q[ii],rgb[ii])
                                t.append(1000*(perf_counter()-t0))
                            timings.append(dict(model=f.name,median_ms=np.median(t[10:]),p95_ms=np.quantile(t[10:],.95)))
                        preds.append(pred)
                return torch.stack(preds).mean(0)
            out=batch(ix)
            report(size,method,tag,ix,out)
            if size==1 and tag=='held':
                np.savez(root/f'example_{method}.npz',q=q[ix],target=y[ix],output=out,episode=ep[ix.numpy()])
            if method=='rgb' and size==1 and tag=='held':
                # Shift whole synchronized pairs; no initial state is replaced.
                order=ix.roll(len(ix)//2)
                assert not np.any(ep[ix.numpy()]==ep[order.numpy()])
                report(size,'rgb_swapped',tag,ix,batch(order))
    for name,records in (('rgb_metrics',summary),('rgb_horizon',curves),('rgb_episodes',episodes),('rgb_cpu',timings)):
        write(OUT/(name+'.csv'),records)
    print('seconds',perf_counter()-start,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
