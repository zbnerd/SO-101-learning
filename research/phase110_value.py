"""Learn from completed paired interventions. Predict task completion after each action."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from torch import nn

from phase110_explore import ROOT,OUT,read,write,save,digest,FIELDS,lock

SEEDS=(110,2110,4110)
EPOCHS=80


def data(tag):
    rows=read(OUT/f'{tag}_choices.csv')
    assert rows and len(rows)%2==0
    assert all(r['split']==tag and int(r['candidate'])==i%2 for i,r in enumerate(rows))
    assert all(a['seed']==b['seed'] and a['angle']!=b['angle'] for a,b in zip(rows[::2],rows[1::2]))
    x=torch.tensor([[float(r[k]) for k in FIELDS] for r in rows]).reshape(-1,2,len(FIELDS))
    y=torch.tensor([[float(r[k]) for k in ('label','hold')] for r in rows]).reshape(-1,2,2)
    return x,y


def net(kind):
    if kind=='linear':
        return nn.Linear(len(FIELDS),2)
    if kind=='mlp':
        return nn.Sequential(nn.Linear(len(FIELDS),16),nn.SiLU(),nn.Linear(16,8),nn.SiLU(),nn.Linear(8,2))
    raise ValueError(kind)


def evaluate(p,target):
    label=target[:,:,0]
    score=p[:,:,0]
    idx=score.argmax(1)
    return dict(brier=float(((label-score)**2).mean()),n=len(label),
        complete=int(label[torch.arange(len(label)),idx].sum()),first=int(label[:,0].sum()),
        second=int(label[:,1].sum()),upper=int(label.max(1).values.sum()),
        different=int((label[:,0]!=label[:,1]).sum()),switch=int(idx.sum()))


def train(root):
    torch.set_num_threads(1)
    x,y=data('train')
    v,w=data('val')
    assert torch.isfinite(x).all() and torch.isfinite(v).all()
    order=torch.tensor(np.random.default_rng(110).permutation(len(x)))
    logs,scores,models=[],[],[]
    for fraction in (.5,1.):
        a,b=x[order[:round(fraction*len(x))]],y[order[:round(fraction*len(y))]]
        mu=a.mean((0,1))
        sd=a.std((0,1),unbiased=False).clamp_min(.05)
        prior=b.mean((0,1))
        scores.append(dict(fraction=fraction,kind='prior',split='val',**evaluate(prior.expand_as(w),w)))
        for kind in ('linear','mlp'):
            probs,fit=[],[]
            for seed in SEEDS:
                torch.manual_seed(seed)
                m=net(kind)
                opt=torch.optim.AdamW(m.parameters(),lr=.008,weight_decay=.02)
                best=np.inf
                for epoch in range(1,EPOCHS+1):
                    pred=m((a-mu)/sd)
                    # Separate physical lift and task labels. No planner pass bits.
                    loss=nn.functional.binary_cross_entropy_with_logits(pred,b)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    with torch.inference_mode():
                        u=m((a-mu)/sd).sigmoid()
                        p=m((v-mu)/sd).sigmoid()
                        val=float(((p[:,:,0]-w[:,:,0])**2).mean())
                        logs.append(dict(fraction=fraction,kind=kind,seed=seed,epoch=epoch,loss=loss.item(),
                            train_brier=float(((u[:,:,0]-b[:,:,0])**2).mean()),val_brier=val))
                        if val<best:
                            state={k:t.clone() for k,t in m.state_dict().items()}
                            best,step=val,epoch
                m.load_state_dict(state)
                with torch.inference_mode():
                    probs.append(m((v-mu)/sd).sigmoid())
                    fit.append(m((a-mu)/sd).sigmoid())
                name=f'value_{kind}_{int(100*fraction)}_{seed}.pt'
                torch.save(dict(weights=state,mu=mu,sd=sd),root/name)
                models.append(dict(name=name,kind=kind,fraction=fraction,seed=seed,step=step,sha=digest(root/name)))
            for part,out,tgt in [('train',fit,b),('val',probs,w)]:
                scores.append(dict(fraction=fraction,kind=kind,split=part,
                                   **evaluate(torch.stack(out).mean(0),tgt)))
    write(OUT/'value_history.csv',logs)
    write(OUT/'value_metrics.csv',scores)
    save(OUT/'freeze.json',dict(base=digest(OUT/'lock.json'),models=models,kind='mlp',fraction=1.,
        selection='minimum validation Brier per training seed, fixed full MLP for generation',
        rule='highest original score, runner-up, learned choice and probability-weighted same-side generation',
        labels={s:digest(OUT/(s+'_choices.csv')) for s in ('train','val')},
        sources={k:digest(ROOT/'research'/f'phase110_{k}.py') for k in ('value','evaluate','labels')}))
    print('paired train',len(x),'val',len(v),scores[-1],flush=True)


class Predictor:
    def __init__(self,path,kind='mlp',fraction=1.):
        frozen=json.loads((OUT/'freeze.json').read_text())
        self.members=[]
        for d in frozen['models']:
            if d['kind']==kind and d['fraction']==fraction:
                f=path/d['name']
                assert digest(f)==d['sha']
                ck=torch.load(f,map_location='cpu',weights_only=True)
                m=net(kind)
                m.load_state_dict(ck['weights'])
                self.members.append((m.eval(),ck['mu'],ck['sd']))
        assert len(self.members)==len(SEEDS)

    @torch.inference_mode()
    def __call__(self,x):
        data=torch.tensor(x,dtype=torch.float32)
        p=torch.stack([m((data-mu)/sd).sigmoid()[:,0] for m,mu,sd in self.members]).mean(0)
        if p.shape!=(2,) or not torch.isfinite(p).all():
            raise ValueError('invalid predictions')
        return int(p.argmax()),p.tolist()


if __name__=='__main__':
    assert json.loads((OUT/'lock.json').read_text())==json.loads(json.dumps(lock()))
    train(Path(sys.argv[1]))
