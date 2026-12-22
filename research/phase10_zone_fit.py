"""Kaggle CPU. Train only on zo-bank Train. Never import any evaluation rollouts."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from phase09_real_models import RealPolicy
from phase10_aff_metrics import quality,write
from phase10_zone_graph import edges
from phase10_zone_net import Score, Proposal, METHODS, PROPOSALS, SCALE, masked_loss
from phase10_zone_map import score

ROOT=Path('/kaggle/input')
OUT=Path('/kaggle/working')
IMAGES=('bc','act','diffusion')


def digest(f):
    with f.open('rb') as fp:
        import hashlib
        return hashlib.file_digest(fp,'sha256').hexdigest()


def read(f):
    with f.open() as fp:
        return list(csv.DictReader(fp))


def points(clouds):
    xyz=np.vstack(clouds)
    if not len(xyz):
        return np.zeros((128,3),'f')
    return xyz[np.linspace(0,len(xyz)-1,128).astype(int)].astype('f')


def volumes(a):
    return np.stack([a[k].ravel() for k in ('voxel','history','tsdf','weight','prob','esdf')],1).astype('f')


def render_summary(a,seed):
    # Coarse plan view, no RGB, depth, contact truth or restorable physics.
    cells=a['voxel'].reshape(28,3,53,2,8)
    occupied=(cells==1).any((1,3,4))
    unseen=(cells<0).any((1,3,4))
    bitmap=np.where(occupied,2,np.where(unseen,1,0)).astype('u1')
    data=dict(seed=seed,map=''.join(str(int(v)) for v in bitmap.flat))
    def compact(v):
        return json.dumps(np.round(v.astype(float),5).tolist(),separators=(',',':'))
    data['nodes']=compact(a['nodes'][:,:12])
    for k in ['original','interval','fusion']:
        data[k]=compact(a[k+'_support']) if k+'_support' in a else ''
    data['paths']=json.dumps({k[5:]:np.round(a[k],5).tolist() for k in a.files if k.startswith('plan_')},
                             separators=(',',':'))
    return data


def pack(cfg):
    root,=[f.parent for f in ROOT.rglob('scenes.csv') if digest(f)==cfg['data']['scenes.csv']]
    for k in ('choices.csv','stations.csv','runtime.json'):
        assert digest(root/k)==cfg['data'][k]
    scenes=sorted(read(root/'scenes.csv'),key=lambda r:int(r['seed']))
    assert len(scenes)==len({r['scene'] for r in scenes})==len({r['seed'] for r in scenes})==648
    options={r['seed']:[] for r in scenes}
    side={r['seed']:{} for r in scenes}
    for r in read(root/'stations.csv'):
        side[r['seed']][int(r['index'])]=int(r['success'])
    for r in read(root/'choices.csv'):
        if r['mode']=='original':
            options[r['seed']].append(r)
    data=[]
    vox=[]
    target=[]
    rgb=[]
    graph=[]
    xyz=[]
    fts=[]
    stations=[]
    idx=[]
    split=[]
    seeds=[]
    names=[]
    display=[]
    counts={}
    for i,r in enumerate(tqdm(scenes,desc='장면 무결성 및 센서 입력',mininterval=5)):
        seed=r['seed']
        folder=root/'zone'/seed
        for k in ('sensor','teacher'):
            assert digest(folder/(k+'.npz'))==r[k]
        assert len(options[seed])==(4 if r['split']=='diagnostic' else 8) and len(side[seed])==4
        split.append(r['split'])
        seeds.append(int(seed))
        with np.load(folder/'sensor.npz',allow_pickle=False) as a:
            rgb.append(cv2.resize(a['rgb0'],(128,96),interpolation=cv2.INTER_AREA))
            pts=points([a['cloud'+str(j)] for j in range(3)])
            xyz.append(pts)
            fts.append(a['features'])
            graph.append(a['nodes'])
            stations.append([side[seed][j] for j in range(4)])
            # Record actions, never endpoints of executed paths or post-action observations as inputs.
            for row in sorted(options[seed],key=lambda b:b['action']):
                name=row['action']
                nodes=a['nodes'].copy()
                nodes[-1,:14]=a['tcp_'+name]
                u=a['plan_'+name]
                delta=u[-1,:5]-a['robot'][12:17]
                assert np.allclose(u[-1],json.loads(row['q_end']))
                outcome=int(row['success']) if row['issued']=='1' and row['success'] else -1
                action=np.r_[delta,len(u)/30].astype('f')
                y=[int(row['eligible']),outcome,np.log1p(float(row['preview_ms'])) if row['preview_ms'] else -1,int(row['gate']=='blind_sweep')]
                data.append((nodes,edges(nodes),action,y))
                idx.append(i)
                names.append(name)
            if r['split']=='validation':
                key=(r['group'],r['before'])
                counts[key]=counts.get(key,0)+1
                if counts[key]<=3:
                    display.append(render_summary(a,seed))
            # Labels from the sealed teacher data are used only for the voxel estimator.
            if r['split']=='train':
                sample=np.random.default_rng([int(seed),18]).choice(a['voxel'].size,512,replace=False)
                vox.append(volumes(a)[sample])
                with np.load(folder/'teacher.npz') as labels:
                    target.append(labels['occupied'].ravel()[sample])
    write(OUT/'display.csv',display)
    tensors=[torch.as_tensor(np.stack(x),dtype=torch.float32) for x in zip(*data)]
    nodes,ed,actions,y=tensors
    images=(torch.tensor(np.stack(rgb)).permute(0,3,1,2).float()/255.-.5)/.25
    base=torch.tensor(np.stack(graph),dtype=torch.float32)
    table=dict(nodes=nodes,edge=ed,action=actions,y=y,image=images,base=base,
        blank=torch.tensor(np.stack([edges(x) for x in graph])),station=torch.tensor(stations).float(),
        xyz=torch.tensor(np.stack(xyz)),sensor=torch.tensor(np.stack(fts)),parent=torch.tensor(idx),
        seeds=torch.tensor(seeds),train=torch.tensor([s=='train' for s in split]),
        valid=torch.tensor([s=='validation' for s in split]),names=names)
    assert table['train'].sum()==500 and table['valid'].sum()==100
    return root,scenes,table,np.vstack(vox),np.concatenate(target)


def occupancy(root,scenes,x,y):
    import joblib
    clf=HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,random_state=803,early_stopping=False)
    clf.fit(x,y)
    joblib.dump(clf,OUT/'grid.joblib')
    metrics=[]
    for row in scenes:
        if row['split']=='train':
            continue
        folder=root/'zone'/row['seed']
        with np.load(folder/'sensor.npz') as a:
            inputs=volumes(a)
            tic=perf_counter()
            p=clf.predict_proba(inputs)[:,1]
            # Unknown cells never become free, even at a high predicted confidence.
            prediction=np.where(p>=.5,1,np.where(inputs[:,0]==0,0,-1)).reshape(a['voxel'].shape)
            dt=(perf_counter()-tic)*1000
        with np.load(folder/'teacher.npz') as label:
            truth=label['occupied']
            metrics.append(dict(seed=row['seed'],split=row['split'],ms=dt,
                brier=np.mean((truth.ravel()-p)**2),uncertainty=np.mean(p*(1-p)),**score(prediction,truth)))
    write(OUT/'grid.csv',metrics)


def frozen(data,cfg):
    for kind in IMAGES:
        ck,=[x for x in ROOT.rglob(f'real4367_{kind}_resume.pt') if digest(x)==cfg['resume'][kind]]
        weights=torch.load(ck,map_location='cpu',weights_only=True)
        assert weights['step']==9793
        net=RealPolicy(kind,1081)
        net.load_state_dict(weights['model'],strict=True)
        encoder=(net.vision if kind=='act' else net.encoder).eval().requires_grad_(False)
        with torch.no_grad():
            result=torch.cat([encoder(x) for x in data['image'].split(32)])
            if kind=='act':
                result=result.mean((2,3))
            assert result.shape==(len(data['seeds']),64)
            data[kind]=result


def input_for(data,j,kind):
    ix=data['parent'][j]
    rgb=kind if kind in IMAGES else 'image' if kind=='rgb_new' else 'sensor'
    return (data['nodes'][j],data['edge'][j],data['xyz'][ix],data['sensor'][ix],data['action'][j],data[rgb][ix])


def positive(data):
    return (data['y'][:,0]>0)&(data['y'][:,1]==1)&data['train'][data['parent']]


def supervised(data,j):
    ix=data['parent'][j]
    return (data['sensor'][ix],data['base'][ix],data['blank'][ix],data['xyz'][ix],
            data['action'][j,:5]/torch.tensor(SCALE))


def camera():
    return torch.nn.Sequential(torch.nn.Linear(30,48),torch.nn.SiLU(),torch.nn.Linear(48,4))


def checkpoint(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def learn(cfg,d,root,scenes):
    measurements=[]
    forecasts=[]
    curves=[]
    outputs={}
    seeds=d['seeds'].numpy()
    models=(*METHODS,'rgb_new',*IMAGES,'station',*PROPOSALS[4:])
    for kind in tqdm(models,desc='센서 모델과 제안기',mininterval=5):
        torch.manual_seed(803)
        net=(Proposal(kind) if kind in PROPOSALS else camera() if kind=='station'
             else Score('rgb' if kind in IMAGES else kind))
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        if kind in PROPOSALS:
            mask=positive(d)
        elif kind=='station':
            mask=d['train']
        else:
            mask=d['train'][d['parent']]
        ids=mask.nonzero().flatten()
        assert len(ids)>0
        valid=d['valid'] if kind=='station' else d['valid'][d['parent']]
        test=valid.nonzero().flatten()
        path=OUT/('checkpoint_'+kind+'.pt')
        start=0
        prev=[path] if path.exists() else list(ROOT.rglob(path.name))
        if prev:
            c=torch.load(prev[0],map_location='cpu',weights_only=True)
            assert c['config']==cfg
            net.load_state_dict(c['state'])
            opt.load_state_dict(c['optimizer'])
            torch.set_rng_state(c['rng'])
            start=c['epoch']
            curves.extend(c['curve'])
        tic=perf_counter()
        for epoch in range(start,cfg['epochs']):
            net.train()
            total=0.
            for j in ids[torch.randperm(len(ids))].split(128):
                if kind in PROPOSALS:
                    loss=net(*supervised(d,j))
                elif kind=='station':
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(net(d['sensor'][j]),d['station'][j])
                else:
                    loss=masked_loss(net(*input_for(d,j,kind)),d['y'][j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                total+=loss.item()*len(j)
            net.eval()
            with torch.no_grad():
                if kind in PROPOSALS:
                    sub=test[d['y'][test,1]==1]
                    vl=net(*supervised(d,sub)).item() if len(sub) else None
                elif kind=='station':
                    vl=torch.nn.functional.binary_cross_entropy_with_logits(net(d['sensor'][test]),d['station'][test]).item()
                else:
                    vl=masked_loss(net(*input_for(d,test,kind)),d['y'][test]).item()
            curves.append(dict(kind=kind,epoch=epoch+1,count=len(ids),loss=total/len(ids),validation=vl))
            checkpoint(path,dict(epoch=epoch+1,state=net.state_dict(),optimizer=opt.state_dict(),
                       rng=torch.get_rng_state(),config=cfg,curve=[r for r in curves if r['kind']==kind]))
        outputs[kind]=net.state_dict()
        if kind in PROPOSALS:
            continue
        with torch.inference_mode():
            elapsed=perf_counter()-tic
            tic=perf_counter()
            if kind=='station':
                prob=net(d['sensor'][test]).sigmoid().numpy()
                target=d['station'][test].numpy()
                metrics=[('station',target,prob)]
                cost=None
            else:
                pred=net(*input_for(d,test,kind))
                prob=pred.sigmoid().numpy()
                target=d['y'][test].numpy()
                valid_obs=target[:,1]>=0
                metrics=[('path',target[:,0],prob[:,0]),('sweep',target[:,3],prob[:,3]),
                         ('observed',target[valid_obs,1],prob[valid_obs,1])]
                timed=target[:,2]>=0
                cost=np.abs(pred[timed,2].expm1().numpy()-np.expm1(target[timed,2])).mean() if timed.any() else None
            ms=(perf_counter()-tic)*1000
            for name,y,p in metrics:
                if len(y):
                    measurements.append(dict(model=kind,label=name,fit_s=elapsed,infer_ms=ms,mae_ms=cost,
                                             **quality(y,p)))
            if kind not in IMAGES and kind!='rgb_new':
                for j,idx in enumerate(test.tolist()):
                    if kind=='station':
                        for i,s in enumerate(prob[j]):
                            forecasts.append(dict(seed=seeds[idx],model=kind,action='camera'+str(i),p_gate=None,
                                p_confirm=s,p_sweep=None,p_cost_ms=None))
                    else:
                        forecasts.append(dict(seed=seeds[d['parent'][idx]],model=kind,action=d['names'][idx],
                            p_gate=prob[j,0],p_confirm=prob[j,1],p_sweep=prob[j,3],p_cost_ms=pred[j,2].expm1().item()))
    from phase10_zone_route import train_routes
    files={(r['seed'],r['action']):r for r in read(root/'choices.csv') if r['mode']=='original'}
    counts=train_routes(root,scenes,d,files,cfg['epochs'],outputs,curves)
    write(OUT/'quality.csv',measurements)
    write(OUT/'forecast.csv',forecasts)
    write(OUT/'curves.csv',curves)
    checkpoint(OUT/'spatial.pt',dict(config=cfg,weights=outputs))
    return counts


def run(cfg):
    torch.set_num_threads(2)
    start=perf_counter()
    with threadpool_limits(limits=2):
        root,scenes,d,x,y=pack(cfg)
        checkpoint(OUT/'training.pt',{k:v for k,v in d.items() if k not in ('image','names')})
        occupancy(root,scenes,x,y)
        if cfg.get('resume'):
            frozen(d,cfg)
        counts=learn(cfg,d,root,scenes)
    result=dict(config=cfg,wall=perf_counter()-start,weights=digest(OUT/'spatial.pt'),
                training=digest(OUT/'training.pt'),fit=int(d['train'].sum()),val=int(d['valid'].sum()),
                positive=int(positive(d).sum()),windows=counts,torch=torch.__version__)
    (OUT/'runtime.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    run(json.loads(Path('rpl.json').read_text()))
