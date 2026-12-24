"""Post-hoc analysis of the pinned Kaggle 600 Hz receipts. No policy imports."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import math
import sys

import numpy as np
from scipy.stats import binomtest
from phase09_pitch_freeze import unsafe
from phase10_zone_report import OUT, FIG, SUMMARY, load, save, rows, digest, write


METRICS=('zone','sweep','target_scene','first_bin','observed','plan','gate','hold9j',
         'transfer','physical','home','complete','strict_complete','collision','drop','wrong','unexpected',
         'recontact','safety','added')
PRIMARY=('zone','observed','complete','strict_complete')


def wilson(x,n):
    if not n or not 0<=x<=n:
        raise ValueError('invalid denominator')
    z=1.959963984540054
    mid=x/n+z*z/(2*n)
    radius=z*math.sqrt(x*(n-x)/n**3+z*z/(4*n*n))
    return [max(0,(mid-radius)/(1+z*z/n)),min(1,(mid+radius)/(1+z*z/n))]


def paired(x,y):
    if not x or len(x)!=len(y) or not set(x+y)<={0,1}:
        raise ValueError('unmatched')
    n=len(x)
    b=sum(a and not z for a,z in zip(x,y))
    c=sum(z and not a for a,z in zip(x,y))
    p=binomtest(c,b+c).pvalue if b+c else 1.
    # Each marginal discordance probability gets an exact 97.5% interval.
    # Their difference covers the paired effect with probability at least 95%.
    lb,hb=binomtest(b,n).proportion_ci(.975)
    lc,hc=binomtest(c,n).proportion_ci(.975)
    return dict(n=n,before=sum(x),after=sum(y),both=sum(x)-b,neither=n-sum(x)-c,
                zero_to_one=c,one_to_zero=b,delta=(c-b)/n,low=lc-hb,high=hc-lb,p=p)


def holm(data):
    cap=0.
    for left,row in zip(range(len(data),0,-1),sorted(data,key=lambda a:a['p'])):
        cap=min(1.,max(cap,left*row['p']))
        row['holm']=cap


def registry(job,work=None):
    root=OUT/job
    meta=load(root/'run.json')
    for name,expected in meta['sha256'].items():
        assert digest(root/name)==expected,(job,name)
    cfg=load(OUT/(job+'.json'))
    rt=load(root/'runtime.json')
    assert rt['complete'] and rt['job']==job and rt['spec']==digest(OUT/(job+'.json'))
    assert rt.get('weights')==cfg.get('weights')
    locked=cfg.get('scope')=='locked evaluation'
    if locked:
        lock=load(OUT/'evaluation.json')
        assert lock['manifests'][job]==rt['spec'] and lock['labels']==cfg['labels']
        assert lock['sources']=={k:v for k,v in rt['config']['source'].items() if k!='allocation.json'}
        assert not rt['excluded']
    planned={str(r['seed']):r for r in cfg['jobs'][job]}
    assert len(planned)==len(cfg['jobs'][job])
    data=rows(root/'trials.csv')
    labels=set(cfg['labels'])-set(rt.get('excluded',[]))
    assert Counter((r['seed'],r['policy']) for r in data)==Counter((s,k) for s in planned for k in labels)
    if cfg.get('safety_first'):
        veto=rows(root/'safety.csv')
        assert Counter(x['arm'] for x in veto)=={k:14 for k in cfg['labels']}
        assert not any(int(x['issued']) or int(x['danger']) for x in veto if x['arm'] in labels)
    receipt={r['track']:r for r in rows(root/'receipts.csv')}
    assert len(receipt)==len(data)==len({a['track'] for a in data})
    names=set(meta['outputs'])
    assert {'full.zip','replay.zip'}<=names
    if work:
        with ZipFile(work/(job+'out')/'replay.zip') as z:
            assert z.testzip() is None
            assert {Path(n).stem for n in z.namelist()}==set(receipt)
    # The fixed MJCF rounds the nominal 1/600 s to eight decimal places.
    dt=load(OUT.parent/'phase09-pair-v1/dev/run.json')['runtime']['dt']
    assert dt==.00166667
    for r in data:
        s=r['seed']
        rec=receipt[r['track']]
        assert all(rec['path']+'/'+n in names for n in ('index.json','payload.zst'))
        assert r['scene']==planned[s]['scene'] and r['split']==planned[s]['split']
        assert r['group']==planned[s]['group'] and len(r['initial'])==64
        assert int(r['steps'])==int(rec['samples'])<=18000
        assert abs(float(r['sim_s'])-dt*int(r['steps']))<1e-8
        assert int(rec['states'])==(int(r['steps'])+19)//20+1 and int(rec['size'])>0
        assert rec['path']==f"blocks/{job}-{s}-{r['policy']}"
        assert all(len(rec[k])==64 for k in ('index','manifest','payload'))
        assert int(r['strict_complete'])<=int(r['complete'])<=int(r['home'])
        assert not int(r['complete']) or (int(r['hold']) and int(r['placed']) and r['stop']=='COMPLETE')
        r.update(zone=int(r['reason']=='blind_zone'),sweep=int(r['reason']=='blind_sweep'),
                 target_scene=int(r['reason']=='target_scene'),safety=int(unsafe(r)),
                 observed=int(bool(int(r['select_ok']) and int(r['selected']))))
        if locked:
            r['observed']=int(r['checked_observation'])
            assert r['observed']<=int(r['selected']) and r['observed']<=int(r['select_ok'])
        r.update({k:int(r[k] or 0) for k in METRICS})
    print(job,len(data),'trials',sum(int(x['size']) for x in receipt.values()),'bytes',
          's',round(rt['wall'],1),'exclusions',rt.get('excluded',[]))
    return data


def summarize(data,name):
    groups=defaultdict(dict)
    for r in data:
        seed=r['seed']
        assert r['policy'] not in groups[seed]
        groups[seed][r['policy']]=r
    arms=sorted(next(iter(groups.values())))
    assert arms[0]=='A'
    for g in groups.values():
        assert sorted(g)==arms and len({(x['initial'],x['scene'],x['split']) for x in g.values()})==1
    output=[]
    failure=[]
    transitions=[]
    tests=[]
    for split in sorted({a['split'] for a in data}):
        part=[g for g in groups.values() if g['A']['split']==split]
        family=[]
        for typ in ['all']+sorted({g['A']['group'] for g in part}):
            sample=[g for g in part if typ=='all' or g['A']['group']==typ]
            for arm in arms:
                subset=[g[arm] for g in sample]
                sums={k:sum(r[k] for r in subset) for k in METRICS}
                n=len(sample)
                lo,hi=wilson(sums['complete'],n)
                common=dict(split=split,group=typ,arm=arm)
                blocked=[g for g in sample if g['A']['zone']]
                output.append(dict(**common,n=n,**sums,rate=sums['complete']/n,lower=lo,upper=hi,
                     zone_reference=len(blocked),zone_to_observed=sum(g[arm]['observed'] for g in blocked),
                     zone_to_complete=sum(g[arm]['complete'] for g in blocked),
                     wall_s=mean(float(x['session_s']) for x in subset),
                     p95_wall_s=float(np.percentile([float(x['session_s']) for x in subset],95)),
                     simulated_s=mean(float(x['sim_s']) for x in subset)))
                if typ!='all':
                    continue
                for (stage,reason),count in Counter((x['failure'],x['reason']) for x in subset if not x['complete']).items():
                    failure.append(dict(**common,stage=stage,reason=reason,n=count))
                if arm=='A':
                    continue
                for k in PRIMARY:
                    family.append(dict(**common,metric=k,**paired([g['A'][k] for g in sample],[x[k] for x in subset])))
                for g in sample:
                    a,r=g['A'],g[arm]
                    transitions.append(dict(seed=a['seed'],split=split,group=a['group'],arm=arm,
                        old=a['reason'] or a['stop'],new=r['reason'] or r['stop'],added=r['added'],
                        observed=r['observed']-a['observed'],complete=r['complete']-a['complete'],
                        strict=r['strict_complete']-a['strict_complete'],initial=r['initial']))
        holm(family)
        tests.extend(family)
    for k,table in [('metrics',output),('failures',failure),('paired',tests),('changes',transitions)]:
        if table:
            write(SUMMARY/f'{name}_{k}.csv',table)
    save(SUMMARY/(name+'_outcomes.json'),dict(summary=output,tests=tests,
        unit='scene',interval='Wilson 95%, paired discordance difference exact conservative 95%',
        multiplicity='Holm across all alternative arms and 4 primary measures per cohort'))
    return output


def plot(summary,name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    order=['first_bin','observed','plan','gate','hold9j','transfer','physical','home','complete','strict_complete']
    labels=['Bin','Both','Route','Grasp','Hold','Carry','Place','Home','Task','Strict']
    for a,part in zip(ax,sorted({r['split'] for r in summary},reverse=True)):
        for r in summary:
            if r['group']=='all' and r['split']==part:
                a.plot(np.arange(len(order)),[r[m] for m in order],marker='o',markersize=4,lw=1.5,
                       label=f"{r['arm']}  {r['complete']}/{r['n']}",alpha=.85)
        a.set_xticks(range(len(order)),labels,rotation=48,ha='right')
        a.set_title(part+' · all starting scenes')
        a.set_ylabel('Scenes meeting criterion')
        a.set_ylim(bottom=-.2)
        a.legend(fontsize=8,ncol=2)
        a.grid(axis='y',alpha=.18)
        a.spines[['top','right']].set_visible(False)
    fig.savefig(FIG/(name+'_loop.png'),dpi=165)
    plt.close(fig)


if __name__=='__main__':
    work=Path(sys.argv[1])
    names=sys.argv[2:]
    result=summarize([r for j in names for r in registry(j,work)],names[-1])
    for r in result:
        if r['group']=='all':
            print(*[r[k] for k in ('split','arm','n','zone','sweep','observed','plan','complete','strict_complete','safety','added')])
    plot(result,names[-1])
