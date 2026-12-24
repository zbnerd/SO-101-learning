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


def chart(budget,count,filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    methods=sorted({x['method'] for x in budget})
    labels=[k.removeprefix('zone_') for k in methods]
    y=np.arange(len(methods))
    for j,k in enumerate([4,8,16,32]):
        sample={r['method']:r for r in budget if r['k']==k}
        for ax,field in zip(axes,['success','one_second']):
            ax.barh(y+(j-1.5)*.18,[sample[name][field] for name in methods],height=.17,
                    label='K='+str(k),color=('#27678a','#1e9c88','#eeae43','#ae523d')[j])
    for ax,title in zip(axes,['Full prefix','Within one second']):
        ax.set_yticks(y,labels,fontsize=9)
        ax.set(xlim=(0,count),xlabel='Scenes with at least one verified candidate',title=title)
        ax.spines[['top','right']].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
    fig.suptitle('Development · 600 Hz previews only · no arm motion')
    fig.savefig(FIG/filename,dpi=160)
    plt.close(fig)


def recheck(job):
    root,files=verified(job)
    cfg=load(OUT/(job+'.json'))
    rt=load(root/'runtime.json')
    assert rt['issued']==0 and rt['spec']==digest(OUT/(job+'.json'))
    assert rt['weights']==cfg['trained']=={a['name']:a['sha'] for a in rows(OUT/'zo-verify/snapshots.csv')
                                          if a['epoch']=='30'}
    parents=rows(root/'parents.csv')
    assert len(parents)==12 and {r['seed']:r['parent_hash'] for r in parents}=={
        str(x['seed']):x['parent'] for x in cfg['shadow']}
    active={x['seed'] for x in parents if x['status']=='evaluated'}
    assert all(f"shadow-{s}.npz" in files for s in active)
    groups=defaultdict(list)
    for r in rows(root/'proposals.csv'):
        assert r['issued']=='0'
        if int(r['eligible']):
            assert r['gate']=='clear' and r['supervisor']=='dry_pass' and float(r['min_mm'])>8
        groups[r['seed'],r['method']].append(r)
    assert set(groups)=={(s,m) for s in active for m in cfg['trained']}
    data=rows(root/'budgets.csv')
    assert len(data)==len({(r['seed'],r['method'],r['k']) for r in data})==len(groups)*4
    for a in data:
        k=int(a['k'])
        group=groups[a['seed'],a['method']]
        assert [int(x['index']) for x in group]==list(range(32))
        sub=group[:k]
        valid=[x for x in sub if int(x['eligible'])]
        assert len(valid)==int(a['valid'])
        assert len({x['fingerprint'] for x in valid})==int(a['distinct_valid'])
        assert bool(valid)==bool(a['first_ms'])
        assert int(a['in_one_second'])==int(any(float(x['elapsed_ms'])<=1000 for x in valid))
    budget=[]
    for m in sorted(cfg['trained']):
        for k in (4,8,16,32):
            batch=[a for a in data if a['method']==m and int(a['k'])==k]
            first=[float(a['first_ms']) for a in batch if a['first_ms']]
            budget.append(dict(method=m,k=k,n=len(parents),measured=len(batch),success=len(first),
                     one_second=sum(int(a['in_one_second']) for a in batch),
                     offered=sum(int(a['n']) for a in batch),unique=sum(int(a['unique']) for a in batch),
                     distinct_valid=sum(int(a['distinct_valid']) for a in batch),
                     median_ms=median(first) if first else None,
                     spread=mean(float(a['mean_spread_rad']) for a in batch) if batch else None))
    write(SUMMARY/'ddp_preview.csv',budget)
    chart(budget,len(parents),'dual_preview.png')
    print(rt['wall'],len(parents),len(active),sum(map(len,groups.values())))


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
    chart(budget,len(expected),'budget.png')
    save(SUMMARY/'sweep.json',dict(job=job,raw=digest(root/'run.json'),n=len(expected),
                                 evidence_missing=sorted(missing),budgets=budget,routes=methods,ranking=priority))


if __name__=='__main__':
    {'zo-fit':learn,'zo-recheck':recheck}.get(sys.argv[1],sweep)(sys.argv[1])
