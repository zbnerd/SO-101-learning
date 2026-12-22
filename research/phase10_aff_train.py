"""CPU affordance and recovery scores. Fit only on the designated 400 parent scenes."""
import os
from hashlib import sha256
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import sklearn
import torch
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from phase09_real_models import RealPolicy
from phase10_aff_metrics import write, comparison, tables
from phase10_aff_decide import ACTIONS, Reply, history, rewards, stopped, predict, sequential

O=Path('/kaggle/working')
ROOT=Path('/kaggle/input')
MODELS=('logistic','trees','mlp','encoder_mlp')


def digest(p):
    with p.open('rb') as f:
        import hashlib
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def pinned(name, sha):
    matches=[q for q in ROOT.rglob(name) if digest(q)==sha]
    assert len(matches)==1,(name,len(matches))
    return matches[0]


def load_data(inputs):
    scenes={}
    seen=set()
    for idx,spec in enumerate(inputs):
        folder=pinned('actions.csv',spec['actions.csv']).parent
        for f in ('receipts.csv','runtime.json'):
            assert digest(folder/f)==spec[f]
        receipts={r['seed']:r for r in read(folder/'receipts.csv')}
        for r in read(folder/'actions.csv'):
            s=int(r['seed'])
            item=scenes.setdefault(s,{'folder':folder,'receipt':receipts[str(s)],'actions':{}})
            assert item['folder']==folder and r['action'] not in item['actions']
            item['actions'][r['action']]=r
    examples=[]
    for s,item in sorted(scenes.items()):
        rows=[item['actions'][a] for a in ACTIONS]
        r=rows[0]
        for key in ('scene','parent','split','case','features','before'):
            assert len({x[key] for x in rows})==1
        assert r['scene'] not in seen
        seen.add(r['scene'])
        examples.append(dict(s=s,rows=rows,x=np.asarray(json.loads(r['features'])),folder=item['folder'],
                             sha=item['receipt']['sha'],part=r['split'],initial=r['before']))
    return examples


def frozen_rgb(items, cfg):
    ck=torch.load(pinned('real4367_bc_resume.pt',cfg['bc']),map_location='cpu',weights_only=True)
    assert ck['step']==9793 and ck['epoch']==1
    model=RealPolicy('bc',1081)
    model.load_state_dict(ck['model'],strict=True)
    model.requires_grad_(False).eval()
    for item in tqdm(items,desc='비공개 원장 검증 및 동결 BC 특징',mininterval=5):
        f=item['folder']/'branches'/str(item['s'])/'record.npz'
        assert digest(f)==item['sha']
        with np.load(f,allow_pickle=False) as z:
            # The light and robot state are fixed. The top image is shared by frame 0 and frame 1.
            x=cv2.resize(z['top_rgb'],(128,96),interpolation=cv2.INTER_AREA)
        with torch.inference_mode():
            batch=(torch.from_numpy(x).permute(2,0,1).float()[None]/255.-.5)/.25
            item['rgb']=model.encoder(batch).numpy().ravel()
        assert item['rgb'].shape==(64,)


def response(r,j):
    return Reply(j,r['reason'],bool(int(r['confirmed'])),bool(int(r['found'])),
                 float(r['uncertainty'] or 0),json.loads(r['after'])[20],
                 tuple(np.fromstring(r['bin_xy'].strip('[]'),sep=' ')) if r['bin_xy'] else ())


def labels(items,key):
    return np.asarray([[int(r[key]) for r in item['rows']] for item in items])


def fit_card(x,y):
    norm=StandardScaler().fit(x)
    z=norm.transform(x)
    linear=[]
    for yj in y.T:
        linear.append(LogisticRegression(max_iter=1500).fit(z,yj) if np.unique(yj).size>1 else float(yj[0]))
    trees=ExtraTreesClassifier(n_estimators=192,min_samples_leaf=3,random_state=43,n_jobs=1).fit(z,y)
    net=MLPClassifier(hidden_layer_sizes=(16,),activation='tanh',solver='lbfgs',
                      alpha=1.,max_iter=1000,random_state=43).fit(z,y)
    return dict(norm=norm,logistic=linear,trees=trees,mlp=net)


def fit(items):
    assert len(items)==400 and all(x['part']=='train' for x in items)
    x=np.stack([r['x'] for r in items])
    rgb=np.stack([r['rgb'] for r in items])
    cost=np.array([[float(r['ms']) for r in item['rows']] for item in items])
    checkpoint=dict(cost=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=5,random_state=43).fit(x,cost))
    for label in tqdm(['destination','success'],desc='행동별 확률 학습'):
        y=labels(items,label)
        card=fit_card(x,y)
        z=np.c_[x,rgb]
        card['color']=StandardScaler().fit(z)
        card['encoder_mlp']=MLPClassifier(hidden_layer_sizes=(16,),activation='tanh',solver='lbfgs',
            alpha=1.,max_iter=1000,random_state=43).fit(card['color'].transform(z),y)
        checkpoint[label]=card
    # Conditional on an observed failure of another camera. A row contributes only to
    # different actions and never to its own recovery target. No validation examples.
    hx,hy,exclude=[],[],[]
    for item,y in zip(items,labels(items,'success')):
        for j,r in enumerate(item['rows']):
            reply=response(r,j)
            if not stopped(item['initial'],[reply]):
                hx.append(history(item['x'],[reply]))
                hy.append(y)
                exclude.append(j)
    hx=np.stack(hx)
    hy=np.stack(hy)
    checkpoint['history']=[]
    for j in range(len(ACTIONS)):
        use=np.asarray(exclude)!=j
        model=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=5,random_state=43+j,n_jobs=1)
        checkpoint['history'].append(model.fit(hx[use],hy[use,j]))
    checkpoint['train_failures']=len(hx)
    return checkpoint


def resume(cfg,training):
    path=O/'affordance.joblib'
    if 'weights' in cfg:
        assert not training
        return joblib.load(pinned(path.name,cfg['weights']))
    signature=sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    for candidate in [path,*ROOT.rglob(path.name)]:
        if candidate.exists():
            receipt=candidate.with_suffix('.json')
            if receipt.exists() and json.loads(receipt.read_text())==dict(sha=digest(candidate),signature=signature):
                return joblib.load(candidate)
            if candidate==path:
                raise ValueError('Different or incomplete model, preserve it.')
    model=fit(training)
    tmp=path.with_suffix('.pending')
    joblib.dump(model,tmp,compress=3)
    joblib.load(tmp)
    tmp.rename(path)
    path.with_suffix('.json').write_text(json.dumps(dict(signature=signature,sha=digest(path))))
    return model


def evaluate(items,model,method,part):
    x=np.stack([r['x'] for r in items])
    rgb=np.stack([r['rgb'] for r in items])
    assert x.shape==(len(items),30)
    metrics,select,forecast,policy_rows,traces=[],[],[],[],[]
    prediction={}
    cost=model['cost'].predict(x)
    for label in ['destination','success']:
        y=labels(items,label)
        card=model[label]
        for name in MODELS:
            if name=='encoder_mlp':
                p=card[name].predict_proba(card['color'].transform(np.c_[x,rgb]))
            else:
                p=predict(card,x,name)
            assert p.shape==y.shape and np.isfinite(p).all()
            prediction[label,name]=p
            metrics+=tables(y,p,name,ACTIONS,label)
            rank=np.argsort(-p,axis=1,kind='stable')
            select.append(dict(model=name,label=label,**comparison(y,rank,y[:,0])))
    y=labels(items,'success')
    for i,item in enumerate(tqdm(items,desc='관측 요청 비교 '+part,mininterval=5)):
        common=dict(seed=item['s'],split=part,parent=item['rows'][0]['scene']+'-'+item['rows'][0]['parent'])
        for j,r in enumerate(item['rows']):
            forecast.append(dict(**common,action=ACTIONS[j],ms=float(r['ms']),expected_ms=cost[i,j],
                destination=int(r['destination']),both=y[i,j],**{f'{key}_{m}':p[i,j] for (key,m),p in prediction.items()},
                spread=np.std([prediction['success',m][i,j] for m in MODELS])))
        for policy in ('rule4','B','C','D','rule_repeat','repeat','E'):
            start=perf_counter()
            p=prediction['success',method][i]
            trace,reason,log=sequential(model,item['x'],item['initial'],p,policy,
                lambda j:response(item['rows'][j],j))
            ms=(perf_counter()-start)*1000
            seq=[a.action for a in trace]
            assert len(seq)==len(set(seq))<=3
            costs=[float(item['rows'][j]['ms']) for j in seq]
            chosen=seq[-1] if seq else None
            correct=int(reason=='confirmed' and y[i,chosen])
            wrong=int(reason=='confirmed' and not correct)
            terms=rewards(x[i],trace,costs,correct,wrong,reason in ('disagreement','veto','abstain'))
            policy_rows.append(dict(**common,policy=policy,first=ACTIONS[seq[0]] if seq else '',
                selected=ACTIONS[chosen] if seq else '',options=len(seq),result=reason,
                observed=trace[-1].reason if trace else item['initial'],success=correct,
                recovered=int(correct and len(seq)>1),wrong_target=wrong,dispatch=0,
                request_ms=sum(costs),decision_ms=ms,**terms))
            for k,(j,dist) in enumerate(log):
                traces.append(dict(**common,policy=policy,step=k,action=ACTIONS[j],p=json.dumps(dist),
                    reason=trace[k].reason,terminal=int(k+1==len(seq)),next_state=common['parent']+'-'+ACTIONS[j]))
    for title,rows in [('selection',select),('quality',metrics),('forecast',forecast),('policies',policy_rows),('steps',traces)]:
        cols=dict.fromkeys(k for r in rows for k in r)
        write(O/(part+'_'+title+'.csv'),[cols|r for r in rows])
    return dict(scenes=len(items),decisions=len(policy_rows),requests=len(traces),
                wrong=sum(r['wrong_target'] for r in policy_rows),cost_mae_ms=np.mean(
                    [abs(r['ms']-r['expected_ms']) for r in forecast]))


def run(cfg):
    torch.set_num_threads(1)
    start=perf_counter()
    items=load_data(cfg['inputs'])
    assert len(items)==cfg['count']
    frozen_rgb(items,cfg)
    training=[i for i in items if i['part']=='train']
    with threadpool_limits(limits=1):
        model=resume(cfg,training)
        steps={}
        for part in ('validation','diagnostic','test'):
            group=[i for i in items if i['part']==part]
            if group:
                steps[part]=evaluate(group,model,cfg['method'],part)
    weight=cfg['weights'] if 'weights' in cfg else digest(O/'affordance.joblib')
    meta=dict(config=cfg,model=weight,fit=len(training),history_rows=model['train_failures'],output=steps,
              wall=perf_counter()-start,sklearn=sklearn.__version__,torch=torch.__version__,numpy=np.__version__)
    (O/'runtime.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(steps)


if __name__=='__main__':
    run(json.loads(Path('rpl.json').read_text()))
