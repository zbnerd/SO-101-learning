"""Freeze before test, verify checkpoints, keep paired observations and scene-level errors."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
import json
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from phase110_data import SPLITS, END, STEP, FINAL, OUT, ROOT, read, write, save
from phase110_learn import ARCH, TASKS, SEEDS, split, predict, outputs, load_model, digest


def fmt(x):
    return format(float(x),'.9g')


def architectures(task):
    return ARCH if task=='pan' else [*ARCH,'fourier']


def names(task,arch):
    return [f'{task}_{arch}_{seed}' for seed in SEEDS]


def counters(y,p,cut):
    risk = p>=cut
    return dict(misses=int((y&~risk).sum()),false_stops=int((~y&risk).sum()),
                missed_scenes=int((y&~risk).any(1).sum()),offered=int((~risk).sum()),
                correct_clear=int((~y&~risk).sum()))


def summarize(task,arch,truth,p,cut,gap=None,actual=None):
    assert truth.shape==p.shape and truth.ndim==2
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    row = dict(task=task,model=arch,scenes=len(p),n=p.size,positives=int(truth.sum()),
               hazard_scenes=int(truth.any(1).sum()),brier=np.mean((p-truth)**2),
               ap=average_precision_score(truth.ravel(),p.ravel()),
               auc=roc_auc_score(truth.ravel(),p.ravel()))
    row.update(counters(truth,p,.5))
    row.update(cut=cut,**{'val_'+k:v for k,v in counters(truth,p,cut).items()})
    if gap is not None:
        err = gap-actual
        row.update(mae_mm=abs(err).mean(),rmse_mm=np.sqrt(np.square(err).mean()),
                   p95_mm=np.percentile(abs(err),95))
    return row


def audit(path,tag):
    ledger = read(path/(tag+'.csv'))
    kept = [r for r in ledger if int(r['used'])]
    assert len(kept)==SPLITS[tag][1]
    assert all(not int(r['commands']) and int(r['seed']) not in FINAL for r in ledger)
    assert all(int(r['accepted']) and not int(r['contacts']) for r in kept)
    assert tag=='near' or all(r['accepted']==r['used'] for r in ledger)
    assert len(set(r['seed'] for r in ledger))==len(ledger)
    with np.load(path/(tag+'.npz')) as f:
        assert [int(r['seed']) for r in kept]==list(f['seed'])
        assert not np.any((f['curve']==0)!=f['frame_contact'])
        assert not f['frame_contact'][:,120].any()
        assert np.isfinite(f['radius']).all()
        err = 1000*np.linalg.norm(f['center']-f['proposal'],axis=1)
        assert err.max()<10
        hits = f['contact']
        vis = f['changed']
        assert not np.any((f['gap']==0)!=hits)
        info = dict(split=tag,draws=len(ledger),used=len(kept),
                    rejected_initial=sum(1-int(r['accepted']) for r in ledger),
                    unused_far=sum(int(r['accepted'])-int(r['used']) for r in ledger),
                    pan_positive=int(hits.sum()),pan_hit_scenes=int(hits.any(1).sum()),
                    pan_frames=len(kept)*241,contact_frames=int(f['frame_contact'].sum()),
                    top_hidden=int((vis[:,0]==0).sum()),dual_hidden=int((vis.sum(1)==0).sum()),
                    proposal_mean_mm=float(err.mean()),proposal_max_mm=float(err.max()),
                    npz_sha=digest(path/(tag+'.npz')),draw_sha=digest(path/(tag+'.csv')))
    copyfile(path/(tag+'.csv'),OUT/(tag+'_draws.csv'))
    return info


def disjoint(tags):
    seen = {k:set() for k in ('seed','scene','initial')}
    for name in ('phase10-clearance-v1','phase10-shade-v1','phase10-paired-v1'):
        for r in read(ROOT/'results'/name/'paired.csv'):
            for k in seen:
                seen[k].add(r[k])
    for tag in tags:
        for r in read(OUT/(tag+'_draws.csv')):
            for k in seen:
                assert r[k] not in seen[k],(k,r[k])
                seen[k].add(r[k])


def training_files(path):
    models,history = [],[]
    for task in TASKS:
        for arch in architectures(task):
            for n in names(task,arch):
                m = json.loads((path/(n+'.json')).read_text())
                assert m['source']==digest(ROOT/'research/phase110_learn.py')
                assert m['design']==digest(OUT/'design.json')
                assert digest(path/m['checkpoint'])==m['sha256']
                curve = read(path/(n+'.csv'))
                assert m['epoch']==int(min(curve,key=lambda r:float(r['val']))['epoch'])
                models.append(m)
                history.extend(curve)
    write(OUT/'training.csv',models)
    write(OUT/'curves.csv',history)
    return models


def ensemble(path,task,arch,tag):
    x,_ = split(path,tag,task,arch)
    members = []
    for n in names(task,arch):
        from phase110_height import load
        m = (load if arch=='fourier' else load_model)(path/(n+'.pt'))
        est = outputs(task,predict(m,x))
        if tag=='val':
            with np.load(path/(n+'_val.npz')) as cached:
                assert all(np.array_equal(est[k],cached[k]) for k in est)
        members.append(est)
    return {k:np.mean([m[k] for m in members],axis=0) for k in members[0]}


def evaluate(path,tag,frozen):
    with np.load(path/(tag+'.npz')) as z:
        data = {k:z[k] for k in ('seed','gap','contact','changed','approx','radius','baseline','center','size_mm')}
    seeds = data['seed']
    rows = []
    pan = []
    floor = []
    for i,s in enumerate(seeds):
        for j,q in enumerate(END):
            pan.append(dict(seed=s,pan_rad=round(q*STEP,2),contact=int(data['contact'][i,j]),
                            gap_mm=fmt(data['gap'][i,j]),center_box_mm=fmt(data['approx'][i,j]),
                            fitted_radius_mm=fmt(1000*data['radius'][i])))
        for state in (0,1):
            floor.append(dict(seed=s,occupied=state,insert_mm=fmt(state*data['size_mm'][i]),
                              changed_top=data['changed'][i,0],changed_side=data['changed'][i,1]))
    for task in TASKS:
        arm = task=='pan'
        targets = pan if arm else floor
        y = data['contact'] if arm else np.tile([False,True],(len(seeds),1))
        if arm:
            base = data['approx']
            observed = 1000*data['radius'][:,None]
            estimators = {'nominal122': (base<122,np.maximum(0,base-122)),
                          'rim': (base<observed,np.maximum(0,base-observed))}
        else:
            k = int(task=='dual')
            hole,raised = data['baseline'][:,:,k,:].transpose(2,0,1)
            estimators = {'hole45':(hole>4.5,None),'floor_rule':((hole>4.5)|(raised>1),None)}
            for row,h,r in zip(floor,hole.ravel(),raised.ravel(),strict=True):
                row[task+'_hole_mm'] = fmt(h)
                row[task+'_raised'] = int(r)
        prior = frozen['prior'][task]
        rows.append(summarize(task,'prior',y,np.full(y.shape,prior),.5,
                              np.full(y.shape,frozen['mean_mm']) if arm else None,data['gap']))
        for method,(reject,gap) in estimators.items():
            rows.append(summarize(task,method,y,reject.astype(float),.5,gap,data['gap']))
            for row,value in zip(targets,reject.ravel(),strict=True):
                row[task+'_'+method] = int(value)
        for arch in architectures(task):
            out = ensemble(path,task,arch,tag)
            p = out['prob']
            if tag=='val':
                frozen['cuts'][task+'_'+arch] = float(p[y].min())
            cut = frozen['cuts'][task+'_'+arch]
            metric = summarize(task,arch,y,p,cut,out.get('gap'),data['gap'])
            if arm:
                metric['center_mae_mm'] = np.linalg.norm(out['center']-data['center'],axis=1).mean()*1000
                for row,v in zip(pan,out['gap'].ravel(),strict=True):
                    row[arch+'_mm'] = fmt(v)
            else:
                hidden = data['changed'][:,:1+k].sum(1)==0
                assert np.allclose(p[hidden,0],p[hidden,1],atol=1e-5)
                metric.update(hidden=int(hidden.sum()),hidden_misses=int((p[hidden,1]<.5).sum()),
                              seen_misses=int((p[~hidden,1]<.5).sum()))
            for row,v in zip(targets,p.ravel(),strict=True):
                row[task+'_'+arch] = fmt(v)
            rows.append(metric)
    write(OUT/(tag+'_pan.csv'),pan)
    write(OUT/(tag+'_floor.csv'),floor)
    write(OUT/(tag+'_scores.csv'),rows)
    return rows


def freeze(path):
    assert not (path/'test.npz').exists(), 'holdout already generated'
    model = training_files(path)
    inputs = [audit(path,t) for t in ('train','near','val')]
    disjoint(('train','near','val'))
    with np.load(path/'train.npz') as tr, np.load(path/'near.npz') as near:
        prevalence = float(np.concatenate([tr['contact'],near['contact']]).mean())
        avg = float(np.concatenate([tr['gap'],near['gap']]).mean())
    frozen = dict(prior=dict(pan=prevalence,top=.5,dual=.5),mean_mm=avg,cuts={},chosen={},
                  files={m['checkpoint']:m['sha256'] for m in model},inputs=inputs,
                  code={x.name:digest(x) for x in [ROOT/'research'/('phase110_'+k+'.py')
                                                    for k in ('data','learn','height','score')]},
                  design=digest(OUT/'design.json'),extension=digest(OUT/'extension.json'))
    scores = evaluate(path,'val',frozen)
    for task in TASKS:
        choices = [r for r in scores if r['task']==task and r['model'] in architectures(task)]
        frozen['chosen'][task] = min(choices,key=lambda r:r['brier'])['model']
    save(OUT/'freeze.json',frozen)
    print(frozen['chosen'])


def test(path):
    frozen = json.loads((OUT/'freeze.json').read_text())
    assert digest(OUT/'design.json')==frozen['design'] and digest(OUT/'extension.json')==frozen['extension']
    assert all(digest(path/name)==sha for name,sha in frozen['files'].items())
    assert all(digest(ROOT/'research'/name)==sha for name,sha in frozen['code'].items())
    metadata = audit(path,'test')
    disjoint(SPLITS)
    write(OUT/'datasets.csv',frozen['inputs']+[metadata])
    evaluate(path,'test',frozen)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('mode',choices=('freeze','test'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (freeze if args.mode=='freeze' else test)(args.folder.resolve())
