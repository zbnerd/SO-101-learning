"""Condition a regression MLP and a denoising diffusion model on exactly the same held-object observations."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from torch import nn
from phase109_audit import kmeans
from phase109_collect import digest
from phase109_routebank import OUT,PRIVATE,TAGS,read,write,save

MODELS=('mse','directional','diffusion')
SEEDS=(109,209,309)
STEPS=32
UPDATES=1800
# A cosine signal schedule with non-zero endpoints at the final noisy step.
ALPHA=torch.cos(torch.linspace(0,1,STEPS+1)*1.56)**2


def rows(split):
    return [r for r in read(OUT/'teachers.csv') if r['split']==split and r['valid']=='1']


def matrix(data,prefix,size):
    return torch.tensor([[float(r[prefix+str(k)]) for k in range(size)] for r in data],dtype=torch.float32)


def stats(data):
    x,y=matrix(data,'f',17),matrix(data,'q',5)
    # Suppress numerical jitter of nearly fixed joints in the common pick fixture.
    return dict(x=x.mean(0),sx=x.std(0).clamp_min(.003),y=y.mean(0),sy=y.std(0).clamp_min(.01))


def features(x,norm):
    return (x-norm['x'])/norm['sx']


def network(mode):
    dim={'mse':17,'directional':20,'diffusion':30}[mode]
    return nn.Sequential(nn.Linear(dim,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,5))


def noisy(x,y,t):
    phase=t[:,None]*torch.tensor([1.,2.,4.,8.])*torch.pi/STEPS
    return torch.cat((x,y,torch.sin(phase),torch.cos(phase)),1)


def examples(mode,items,norm,seed):
    x=features(matrix(items,'f',17),norm)
    y=(matrix(items,'q',5)-norm['y'])/norm['sy']
    counts=Counter(r['case'] for r in items)
    w=torch.tensor([1/counts[r['case']] for r in items])
    if mode=='directional':
        label=torch.tensor([TAGS.index(r['target']) for r in items])
        x=torch.cat((x,nn.functional.one_hot(label,3).float()),1)
    data=x,y,w/w.sum()
    return corrupt(data,seed) if mode=='diffusion' else data


def corrupt(data,seed):
    # Predict the clean knot using an independently drawn diffusion step per row.
    x,y,w=data
    g=torch.Generator().manual_seed(seed)
    t=torch.randint(1,STEPS+1,(len(x),),generator=g)
    a=ALPHA[t,None]
    z=a.sqrt()*y+(1-a).sqrt()*torch.randn(y.shape,generator=g)
    return noisy(x,z,t),y,w


def loss(net,example):
    x,y,w=example
    return ((net(x)-y).square().mean(1)*w).sum()


def fit(mode,train,valid,norm,seed):
    torch.manual_seed(seed)
    net=network(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.0001)
    hold=examples(mode,valid*8,norm,404)
    base=examples(mode,train,norm,405)
    clean=examples('mse',train,norm,0)
    logs=[]
    tic=perf_counter()
    for i in range(UPDATES+1):
        if i%100==0:
            with torch.no_grad():
                logs.append(dict(model=mode,seed=seed,update=i,train=float(loss(net,base)),
                                 validation=float(loss(net,hold))))
        if i==UPDATES:
            break
        data=corrupt(clean,seed*10000+i) if mode=='diffusion' else base
        opt.zero_grad(set_to_none=True)
        obj=loss(net,data)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        schedule.step()
    assert np.isfinite([r['validation'] for r in logs]).all()
    path=PRIVATE/f'{mode}-{seed}.pt'
    torch.save(dict(state=net.state_dict(),norm=norm,mode=mode,seed=seed),path)
    return logs,dict(model=mode,seed=seed,seconds=perf_counter()-tic,params=sum(p.numel() for p in net.parameters()),
                     path=path.name,sha256=digest(path))


def load(mode,seed=SEEDS[0]):
    obj=torch.load(PRIVATE/f'{mode}-{seed}.pt',weights_only=True,map_location='cpu')
    assert obj['mode']==mode and obj['seed']==seed
    model=network(mode)
    model.load_state_dict(obj['state'])
    return model.eval(),obj['norm']


@torch.inference_mode()
def predict(fitted,mode,features0,seed):
    net,norm=fitted
    x=features(torch.as_tensor(np.array(features0),dtype=torch.float32).view(1,17),norm)
    if mode=='mse':
        y=net(x)
    elif mode=='directional':
        y=net(torch.cat((x.expand(3,-1),torch.eye(3)),1))
    else:
        assert mode=='diffusion'
        # Deterministic DDIM reverse path for each of 32 independently drawn initial noises.
        z=torch.randn(32,5,generator=torch.Generator().manual_seed(seed))
        for k in range(STEPS,0,-1):
            a,b=ALPHA[k],ALPHA[k-1]
            y=net(noisy(x.expand(len(z),-1),z,torch.full((len(z),),k)))
            eps=(z-a.sqrt()*y)/(1-a).sqrt()
            z=b.sqrt()*y+(1-b).sqrt()*eps
        y=z
    return (y*norm['sy']+norm['y']).double().numpy()


def errors(valid,mode,model,seed):
    result=[]
    for k in sorted({r['case'] for r in valid}):
        group=[r for r in valid if r['case']==k]
        x=matrix(group,'f',17)[0].numpy()
        target=matrix(group,'q',5).double().numpy()
        values=model if mode=='kmeans' else predict(model,mode,x,int(group[0]['seed']))
        for budget in (1,3,4,8,16,32):
            sample=values[:budget]
            dist=np.sqrt(((target[:,None]-sample[None])**2).mean(2))
            result.append(dict(case=k,model=mode,seed=seed,k=budget,n=len(sample),labels=len(target),
                               closest_rad=dist.min(1).mean(),average_rad=dist.mean()))
    return result


def main():
    torch.set_num_threads(1)
    train,valid=rows('train'),rows('validation')
    norm=stats(train)
    centroids=kmeans(matrix(train,'q',5).double().numpy(),3)
    save(OUT/'centers.json',centroids.tolist())
    meta,curve=[],[]
    errors0=errors(valid,'kmeans',centroids,803)
    for seed in SEEDS:
        for mode in MODELS:
            history,info=fit(mode,train,valid,norm,seed)
            meta.append(info)
            curve+=history
            errors0+=errors(valid,mode,load(mode,seed),seed)
            print(mode,seed,round(info['seconds'],2),history[-1],flush=True)
    write(OUT/'loss.csv',curve)
    write(OUT/'validation.csv',errors0)
    save(OUT/'fit.json',dict(torch=str(torch.__version__),python=sys.version.split()[0],numpy=np.__version__,
        updates=UPDATES,steps=STEPS,train=len(train),validation=len(valid),seed_for_execution=SEEDS[0],
        source=digest(Path(__file__)),teachers=digest(OUT/'teachers.csv'),models=meta))


if __name__=='__main__':
    main()
