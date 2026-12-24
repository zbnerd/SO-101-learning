"""Offline checks of released scalar predictions and curves, no training or access to sensors."""
from collections import Counter,defaultdict
from statistics import mean,median
import sys

import numpy as np
from phase10_zone_report import digest, load, save, rows, write, OUT, FIG, SUMMARY


def verified(job):
    root=OUT/job
    manifest=load(root/'run.json')
    assert manifest['private'] and manifest['device']=='CPU'
    for path,sha in manifest['sha256'].items():
        assert digest(root/path)==sha
    return root,set(manifest['outputs'])


def learn(job):
    root,files=verified(job)
    run=load(root/'runtime.json')
    assert run['config']['data']==load(OUT/'zo-bank/run.json')['sha256']
    assert {'spatial.pt','training.pt','grid.joblib'}<=files
    assert (run['fit'],run['val'],run['windows'])==(500,100,[368,77])
    eligible={a['seed'] for a in rows(OUT/'zo-bank/scenes.csv') if a['split']=='validation'}
    series=defaultdict(list)
    for a in rows(root/'curves.csv'):
        series[a['kind']].append(a)
    # In zo-fit/1 both the real Diffusion encoder and the sampler were named
    # diffusion. The second visit restored the same completed sampler.
    n=run['config']['epochs']
    assert len(series)==20 and len(series['diffusion'])==2*n
    assert series['diffusion'][:n]==series['diffusion'][n:]
    series['diffusion']=series['diffusion'][:n]
    quality=rows(root/'quality.csv')
    sources={job:digest(root/'run.json')}
    if (OUT/'zo-encoder/run.json').exists():
        extra,other=verified('zo-encoder')
        cfg=load(extra/'runtime.json')['config']
        assert cfg['training']==run['training'] and cfg['scenes']==run['config']['data']['scenes.csv']
        assert cfg['encoder']==run['config']['resume']['diffusion']
        assert cfg['seed']==run['config']['seed'] and cfg['epochs']==n
        sources['zo-encoder']=digest(extra/'run.json')
        series['frozen_diffusion']=rows(extra/'curves.csv')
        quality.extend(rows(extra/'quality.csv'))
        files|=other
    for k,batch in series.items():
        assert [int(a['epoch']) for a in batch]==list(range(1,run['config']['epochs']+1))
        assert all(np.isfinite([float(a['validation']),float(a['loss'])]).all() for a in batch)
        if not k.startswith('route_'):
            assert 'checkpoint_'+k+'.pt' in files
    predictions=rows(root/'forecast.csv')
    assert set(a['seed'] for a in predictions)==eligible
    assert len({(a['seed'],a['model'],a['action']) for a in predictions})==len(predictions)==6000
    assert len({(a['model'],a['label']) for a in quality})==len(quality)==31+3*('zo-encoder' in sources)
    for a in quality:
        assert int(a['n'])=={'observed':160,'path':800,'sweep':800,'station':400}[a['label']]
    grid=rows(root/'grid.csv')
    assert len(grid)==len({a['seed'] for a in grid})==148 and not any(x['split']=='train' for x in grid)
    cells=[]
    for part in ['validation','diagnostic']:
        data=[a for a in grid if a['split']==part]
        cells.append(dict(split=part,n=len(data),**{k:mean(float(a[k]) for a in data) for k in
                     ('iou','false_free','recall','unknown','over','under','brier','ms')}))
    records=[dict(kind=k,count=int(v[-1]['count']),initial=float(v[0]['loss']),
             loss=float(v[-1]['loss']),validation=float(v[-1]['validation'])) for k,v in series.items()]
    save(SUMMARY/'models.json',dict(sources=sources,grid=cells,learn=records,quality=quality,
                                  duplicate='zo-fit/1 diffusion: identical 18 epoch checkpoint replay'))
    write(SUMMARY/'loss.csv',records)
    write(SUMMARY/'grid.csv',cells)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,7,figsize=(16,7.4),layout='constrained')
    for a in axs.flat[len(series):]:
        a.set_visible(False)
    for a,(kind,curve) in zip(axs.flat,series.items()):
        for key,color in (('loss','#265a88'),('validation','#cc5c22')):
            a.plot(range(1,len(curve)+1),[float(q[key]) for q in curve],c=color,label=key)
        a.set_title(kind,fontsize=10)
        a.spines[['top','right']].set_visible(False)
        a.tick_params(labelsize=8)
    axs[0,0].legend(fontsize=8)
    fig.suptitle('Epoch vs. loss   /   independent scales and objectives   ·   fixed epoch 18')
    fig.savefig(FIG/'curves.png',dpi=140)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,5.4),layout='constrained',sharey=True)
    for a,k,title in zip(ax,['path','observed'],['Path preview · 800 proposals','Confirmation · 160 issued LOOKs']):
        vals=[r for r in quality if r['label']==k]
        a.barh([r['model'] for r in vals],[float(r['roc']) for r in vals],color='#177773')
        a.axvline(.5,c='k',ls='--',lw=.75)
        a.set(xlim=(0,1),xlabel='ROC AUC',title=title)
        a.spines[['top','right']].set_visible(False)
    fig.savefig(FIG/'forecast.png',dpi=160)
    plt.close(fig)
    print('fit seconds',run['wall'],'windows',run['windows'],'grid',cells[0])


def sweep(job):
    root,files=verified(job)
    cfg=load(OUT/(job+'.json'))
    expected={str(r['seed']):r['parent'] for r in cfg['shadow']}
    proposals=rows(root/'proposals.csv')
    routes=rows(root/'routes.csv')
    orders=rows(root/'tree.csv')
    gates=rows(root/'budgets.csv')
    missing={a['seed'] for a in orders if a['action']=='evidence'}
    seen=set(expected)-missing
    assert Counter(r['seed'] for r in proposals)=={s:228 for s in seen}
    assert Counter(r['seed'] for r in routes)=={s:8 for s in seen}
    assert Counter(r['seed'] for r in gates)=={s:32 for s in seen}
    for r in routes+proposals:
        assert r['parent_hash']==expected[r['seed']] and r['issued']=='0'
        assert f"proposals/proposals-{r['seed']}.npz" in files
        if int(r['eligible']):
            assert r['gate']=='clear' and r['supervisor']=='dry_pass' and float(r['min_mm'])>8
    budget=[]
    for kind,k in sorted({(a['method'],int(a['k'])) for a in gates}):
        xs=[a for a in gates if a['method']==kind and int(a['k'])==k]
        found=[float(r['first_ms']) for r in xs if r['first_ms']]
        budget.append(dict(method=kind,k=k,n=len(xs),success=len(found),median_first_ms=median(found) if found else None,
            offered=sum(int(x['n']) for x in xs),unique=sum(int(x['unique']) for x in xs),
            hits=sum(int(x['distinct_valid']) for x in xs),one_second=sum(int(x['in_one_second']) for x in xs),
            avg_ms=mean(float(r['elapsed_ms']) for r in xs),spread=mean(float(r['mean_spread_rad']) for r in xs)))
    methods=[]
    for kind in sorted({r['method'] for r in routes}):
        xs=[r for r in routes if r['method']==kind]
        methods.append(dict(method=kind,n=len(xs),valid=sum(int(r['eligible']) for r in xs),
                            avg_ms=mean(float(r['build_ms'])+float(r['preview_ms']) for r in xs),
                            **Counter(r['gate'] for r in xs)))
    priority=[]
    for kind in sorted({a['method'] for a in gates}):
        for learned in ('0','1'):
            xs=[a for a in orders if a['action']!='evidence' and a['method']==kind and a['learned']==learned]
            first=[r for r in xs if r['eligible']=='1']
            priority.append(dict(method=kind,learned=learned,n=len(seen),nodes=len(xs),
              hit_1=sum(int(a['rank'])==0 for a in first),hit_4=sum(int(a['rank'])<4 for a in first),
              hit_32=len(first),one_second=sum(float(r['ms'])<=1000 for r in first)))
    for name,d in [('budget',budget),('trajectory',methods),('ranking',priority)]:
        write(SUMMARY/(name+'.csv'),d)
    save(SUMMARY/'sweep.json',dict(job=job,raw=digest(root/'run.json'),n=len(expected),
                                 evidence_missing=sorted(missing),budgets=budget,routes=methods,ranking=priority))


if __name__=='__main__':
    (learn if sys.argv[1]=='zo-fit' else sweep)(sys.argv[1])
