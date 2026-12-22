"""Only reduced observations and post-hoc scores. No model fitting."""
from collections import Counter, defaultdict
import json

import numpy as np
from scipy.stats import binomtest
from phase10_aff_cpu import OUT, ROOT, save, digest, load
from phase10_aff_collect import rows
from phase10_aff_decide import ACTIONS
from phase10_aff_metrics import write

FIG=ROOT/'figures/phase10/affordance'
RESULT=OUT/'analysis'
POLICIES=['A','rule4','B','C','D','rule_repeat','repeat','E']
CONTRASTS=['rule4:B','rule4:C','B:D','C:D','D:repeat','repeat:E','rule_repeat:E','A:E']


def record(root):
    card=load(root/'run.json')
    assert all(digest(root/f)==v for f,v in card['sha256'].items())
    return card


def interval(k,n):
    if not n:
        return None,None
    return tuple(binomtest(k,n).proportion_ci(method='wilson'))


def analyze(part):
    test=part=='test'
    plan=load(OUT/('freeze.json' if test else 'allocation.json'))
    jobs=[k for k in plan['jobs'] if k.startswith('aff-test-' if test else 'aff-data-')]
    fit=OUT/('aff-score' if test else 'aff-fit')
    record(fit)
    runtime=load(fit/'runtime.json')
    if test:
        assert runtime['fit']==0 and runtime['model']==plan['weight'] and runtime['config']['freeze']==digest(OUT/'freeze.json')
        assert plan['contrasts']==CONTRASTS
    def source(file):
        return [r for j in jobs for r in rows(OUT/j/(file+'.csv')) if r.get('split',part)==part]
    lookup={int(r['seed']):r for r in source('baseline')}
    ids=sorted(lookup)
    assert len(ids)==(120 if test else 100)
    candidates={(int(r['seed']),r['action']):r for r in source('actions')}
    decisions={(int(r['seed']),r['policy']):r for r in rows(fit/(part+'_policies.csv'))}
    assert len(decisions)==7*len(ids)
    steps=defaultdict(list)
    for r in rows(fit/(part+'_steps.csv')):
        steps[int(r['seed']),r['policy']].append(r)
    hits={}
    audit=[]
    live={int(x['seed']):x for x in source('live')} if test else {}
    for s in ids:
        a=lookup[s]
        principal=a['scene']+'-'+a['parent']
        original=[candidates[s,k] for k in ACTIONS]
        assert all(r['parent']==a['parent'] and r['scene']==a['scene'] for r in original)
        outcome=[int(r['success']) for r in original]
        decisions[s,'A']=dict(a,first='9y',selected='9y',observed=a['reason'],options=a['views'],request_ms=a['ms'])
        for k in POLICIES:
            row=decisions[s,k]
            hits[s,k]=int(row['success'])
            if k=='A':
                continue
            assert row['parent']==principal
            path=steps[s,k]
            assert len({r['action'] for r in path})==len(path)==int(row['options'])<=3
            assert all(r['reason']==candidates[s,r['action']]['reason'] for r in path)
            if hits[s,k]:
                assert candidates[s,row['selected']]['success']=='1'
        assert decisions[s,'B']['first'] in (*ACTIONS[:4],'')
        assert decisions[s,'D']['first']==decisions[s,'E']['first']==decisions[s,'repeat']['first']
        check={}
        if test:
            x=live[s]
            seq='|'.join(r['action'] for r in steps[s,'E'])
            check=dict(live_match=int(x['sequence']==seq and int(x['success'])==hits[s,'E']),
                       live_result=x['result'],live_success=int(x['success']),live_ms=float(x['ms']),
                       first_match=int(x['sequence'].split('|')[0]==decisions[s,'E']['first']))
            assert x['dispatch']=='0'
            assert json.loads(x['features'])==json.loads(original[0]['features'])
            live_trace=json.loads(x['forecast'])
            assert len(live_trace)==int(x['requests'])<=3
            assert [ACTIONS[a] for a,p in live_trace]==list(filter(None,x['sequence'].split('|')))
            check.update(live_wrong=int(x['wrong']),live_requests=int(x['requests']),
                live_views=len(list(filter(None,x['views'].split('|')))),
                live_score_match=int(len(live_trace)==len(steps[s,'E']) and all(
                    np.allclose(p,json.loads(step['p']),atol=1e-7,rtol=0)
                    for (_,p),step in zip(live_trace,steps[s,'E']))))
        audit.append(dict(seed=s,group=a['group'],shape=a['shape'],parent=principal,
             fixed_any=max(outcome[:4]),expanded_any=max(outcome),different=int(min(outcome)!=max(outcome)),
             **{k:hits[s,k] for k in POLICIES},**check))
    if test:
        assert len(live)==len(ids)
        total=len(ids)
        actual=[x['live_ms'] for x in audit]
        save(RESULT/'live.json',dict(count=total,mean_ms=float(np.mean(actual)),
            p95_ms=float(np.percentile(actual,95)),deadline33=sum(x<=1000/30 for x in actual),
            **{k:sum(x[k] for x in audit) for k in ('live_match','live_success','live_wrong',
                'live_score_match','live_requests','live_views','first_match')}))
    write(RESULT/(part+'_scenes.csv'),audit)
    outcomes=[]
    for reason in sorted({a['reason'] for a in lookup.values()}):
        batch=[x for x in audit if lookup[x['seed']]['reason']==reason]
        outcomes.append(dict(reason=reason,n=len(batch),
            **{k:sum(x[k] for x in batch) for k in ['fixed_any','expanded_any',*POLICIES]}))
    write(RESULT/(part+'_causes.csv'),outcomes)
    groups=dict(all=ids)
    for condition in ['narrow','cube','bin','both']:
        groups[condition]=[s for s in ids if lookup[s]['group']==condition]
    groups['different']=[x['seed'] for x in audit if x['different']]
    groups['top_failed']=[s for s in ids if candidates[s,'top']['success']=='0']
    rates=[]
    pairs=[]
    turns=[]
    for group,subset in groups.items():
        for k in POLICIES:
            n=len(subset)
            total=sum(hits[s,k] for s in subset)
            low,high=interval(total,n)
            opt=[decisions[s,k] for s in subset]
            rates.append(dict(group=group,policy=k,n=n,hits=total,low=low,high=high,
                requests=sum(int(q['options']) for q in opt),ms=np.mean([float(q['request_ms']) for q in opt]) if n else None,
                recovered=sum(int(q.get('recovered',0)) for q in opt) if k!='A' else None))
        for pair in CONTRASTS:
            u,v=pair.split(':')
            cells=Counter((hits[s,u],hits[s,v]) for s in subset)
            g,l=cells[0,1],cells[1,0]
            pairs.append(dict(group=group,pair=pair,n=len(subset),kept=cells[1,1],gain=g,lost=l,failed=cells[0,0],
                              p=binomtest(g,g+l,.5).pvalue if g+l else 1.))
            if group=='all':
                for s in subset:
                    if hits[s,u]!=hits[s,v]:
                        turns.append(dict(pair=pair,seed=s,group=lookup[s]['group'],delta=hits[s,v]-hits[s,u],
                           before=decisions[s,u]['observed'],after=decisions[s,v]['observed'],
                           path='|'.join(r['action'] for r in steps[s,v])))
    # Family-wise sensitivity for the eight pre-registered all-scene contrasts.
    overall=sorted([r for r in pairs if r['group']=='all'],key=lambda r:r['p'])
    floor=0.
    for i,item in enumerate(overall):
        floor=max(floor,min(1.,(len(overall)-i)*item['p']))
        item['holm']=floor
    for item in pairs:
        item.setdefault('holm',None)
    write(RESULT/(part+'_rates.csv'),rates)
    write(RESULT/(part+'_pairs.csv'),pairs)
    if turns:
        write(RESULT/(part+'_switches.csv'),turns)
    return dict(n=len(ids),different=len(groups['different']),upper4=sum(x['fixed_any'] for x in audit),
        upper9=sum(x['expanded_any'] for x in audit),live_matches=sum(x['live_match'] for x in audit) if test else None,
        live_success=sum(x['live_success'] for x in audit) if test else None,baseline=Counter(x['reason'] for x in lookup.values()),
        rates={r['policy']:r['hits'] for r in rates if r['group']=='all'})


def inventory():
    files=[
        ('phase10-observation-v1/options','split',788),
        ('phase10-rpl-v1/paths/paths','result',80),
        ('phase09-redesign-v1/route_candidates','reason',420),
        ('phase10-loop-v1/analysis/cases','reason',480)]
    audit={}
    for path,key,n in files:
        f=OUT.parent/(path+'.csv')
        batch=rows(f)
        assert len(batch)==n
        audit[path]=dict(n=n,sha256=digest(f),counts=Counter(x[key] for x in batch))
        if key=='split':
            audit[path]['turn']={k:Counter(x['reason'] for x in batch if x['action'] in {'1','2'} and x[key]==k)
                                 for k in ['train','valid']}
    save(RESULT/'archives.json',audit)
    summary=[]
    for d in sorted(OUT.glob('aff-*')):
        record(d)
        if not (d/'receipts.csv').exists():
            continue
        costs=rows(d/'receipts.csv')
        acts=rows(d/'actions.csv')
        arms=rows(d/'previews.csv')
        assert all(x['issued']=='0' and x['success']=='' for x in arms)
        elapsed=load(d/'runtime.json')['wall']
        summary.append(dict(job=d.name,scenes=len(costs),actions=len(acts),wrong=sum(int(x['wrong']) for x in acts),
            previews=len(arms),clear=sum(x['reason']=='clear' for x in arms),wall_s=elapsed,
            scenes_min=len(costs)*60/elapsed,bytes=sum(int(x['size']) for x in costs)))
    write(RESULT/'collection.csv',summary)


def checks(part):
    test=part=='test'
    shards=[OUT/(('aff-test-' if test else 'aff-data-')+k) for k in 'abc']
    def all_rows(name):
        return [r for d in shards for r in rows(d/(name+'.csv')) if r['split']==part]
    base=all_rows('baseline')
    turns=all_rows('previews')
    scores=rows(OUT/('aff-score' if test else 'aff-fit')/(part+'_policies.csv'))
    costs=[]
    for k in POLICIES[1:]:
        b=[x for x in scores if x['policy']==k]
        costs.append(dict(policy=k,**{key:sum(float(x.get(key) or 0) for x in b)/len(b) for key in
            ['sparse','dense','destination','target','recovery','uncertainty','visibility','time','repeat',
             'distance','wrong','danger','decision_ms','request_ms','wrong_target','correct_stop']}))
    write(RESULT/(part+'_rewards.csv'),costs)
    return dict(moving=sum(int(x['steps'])>0 for x in base),physics=sum(int(x['steps']) for x in base),
                previews={k:Counter(x['reason'] for x in turns if x['action']==k) for k in sorted({x['action'] for x in turns})},
                policy_veto=Counter(x['policy'] for x in scores if x['result']=='veto'),
                wrong=sum(int(x['wrong_target']) for x in scores),dispatch=sum(int(x['dispatch']) for x in scores))


def charts(part):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def finish(fig, name):
        fig.savefig(FIG/(part+'_'+name+'.png'),dpi=145,bbox_inches='tight')
        plt.close(fig)
    rates=rows(RESULT/(part+'_rates.csv'))
    main=[r for r in rates if r['group']=='all']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.2,3.9),layout='constrained')
    labels=['9y G','Rule 4','B','C','D','Rule x3','Static x3','E']
    for i,r in enumerate(main):
        k,n=int(r['hits']),int(r['n'])
        low,high=[100*float(r[c]) for c in ['low','high']]
        color='#097c78' if i==7 else '#405473'
        ax.plot([low,high],[i,i],color=color,lw=2.6)
        ax.scatter(100*k/n,i,color=color,s=45)
        ax.text(high+1,i,str(k),va='center',color=color)
    ax.set(yticks=range(8),yticklabels=labels,title=f'Correct target and bin   /   {n} scenes',
           xlabel='Rate (%) with Wilson 95% interval')
    ax.invert_yaxis()
    ax.margins(x=.19)
    for i,pair in enumerate(rows(RESULT/(part+'_pairs.csv'))[:8]):
        for key,sign,color in [('gain',1,'#097c78'),('lost',-1,'#c45024')]:
            bx.barh(i,sign*int(pair[key]),color=color,height=.6)
    bx.axvline(0,color='#343c53',lw=1)
    bx.set(yticks=range(8),yticklabels=[s.replace(':',' → ') for s in CONTRASTS],
           title='Paired changes',xlabel='Lost scenes   ←   0   →   New successes')
    bx.invert_yaxis()
    finish(fig,'paired')
    data=rows(OUT/('aff-score' if part=='test' else 'aff-fit')/(part+'_forecast.csv'))
    y=np.array([int(x['both']) for x in data]).reshape(-1,9)
    p=np.array([float(x['success_logistic']) for x in data]).reshape(-1,9)
    idx=np.flatnonzero(y.max(1)!=y.min(1))
    if len(idx):
        fig,(ax,bx)=plt.subplots(1,2,figsize=(11,max(3.,.24*len(idx)+1.5)),layout='constrained')
        for plot,array,title in [(ax,p,'First prediction'),(bx,y,'Measured confirmation')]:
            plot.imshow(array[idx],aspect='auto',cmap='GnBu',vmin=0,vmax=1,interpolation='nearest')
            plot.set(title=title,yticks=range(len(idx)),yticklabels=[data[i*9]['seed'] for i in idx],
                     xticks=range(9),xticklabels=ACTIONS)
            plot.tick_params(axis='x',rotation=36,labelsize=8)
            for j,i in enumerate(idx):
                for k,v in enumerate(array[i]):
                    plot.text(k,j,f'{v:.0%}' if array is p else str(v),ha='center',va='center',
                              color='white' if v>.60 else '#123455',fontsize=8)
        fig.suptitle('Only scenes where observation choice changes the outcome')
        finish(fig,'actions')


def turn_audit():
    folder=OUT/'aff-turn'
    if not folder.exists():
        return
    requests=rows(folder/'turns.csv')
    data=[OUT/f'aff-data-{k}' for k in 'abc']
    reference={r['seed']:r for d in data for r in rows(d/'actions.csv') if r['action']=='top'
               and r['before'] in ('occluded','uncertain')}
    previews={(r['seed'],r['action']):r for d in data for r in rows(d/'previews.csv') if r['seed'] in reference}
    recorded=record(folder)['outputs']
    assert len(requests)==len(previews) and len(reference)*4==len(requests)
    assert set(previews)=={(r['seed'],r['action']) for r in requests}
    for r in requests:
        k=(r['seed'],r['action'])
        assert r['parent']==previews[k]['parent']==reference[k[0]]['parent']
        assert r['preview']==previews[k]['reason']
        if r['preview']!='clear':
            assert r['steps']=='0' and not r['success'] and not r['sha']
        else:
            assert f'turn-{k[0]}-{k[1]}.npz' in recorded
            assert int(r['steps'])>0 and len(r['sha'])==64
    tbl=[]
    for split in ['train','validation']:
        for name in sorted({r['action'] for r in requests}):
            b=[r for r in requests if r['split']==split and r['action']==name]
            tbl.append(dict(split=split,action=name,n=len(b),steps=sum(int(x['steps']) for x in b),
                            issued=sum(int(x['steps'])>0 for x in b),blind_zone=sum(x['preview']=='blind_zone' for x in b),
                            blind_sweep=sum(x['preview']=='blind_sweep' for x in b),identified=sum(x['success']=='1' for x in b),
                            wrong=sum(x['wrong']=='1' for x in b)))
    write(RESULT/'turns.csv',tbl)
    groups=defaultdict(list)
    for d in data:
        for r in rows(d/'actions.csv'):
            if r['seed'] in reference:
                groups[r['seed']].append(r)
    pairs=[]
    for s in sorted(reference):
        options=[r for r in requests if r['seed']==s]
        fixed=[r['action'] for r in groups[s] if r['success']=='1']
        moved=[r['action'] for r in options if r['success']=='1']
        assert len(groups[s])==9 and len(options)==4
        pairs.append(dict(seed=s,split=reference[s]['split'],before=reference[s]['before'],
                          zone=int(all(r['preview']=='blind_zone' for r in options)),
                          safe_paths=sum(r['preview']=='clear' for r in options),
                          fixed_any=int(bool(fixed)),motion_any=int(bool(moved)),new=int(bool(moved and not fixed)),
                          fixed='|'.join(fixed),look='|'.join(moved)))
    write(RESULT/'turn_scenes.csv',pairs)


def branch_chart():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=OUT/'aff-turn'
    if not folder.exists():
        return
    b=rows(folder/'turns.csv')
    selected=sorted({r['seed'] for r in b if r['preview']=='clear'})
    look=['minus_turn','plus_turn','adapt_turn','shoulder']
    arm={(r['seed'],r['action']):r for r in b}
    fixed={(r['seed'],r['action']):r for c in 'abc' for r in rows(OUT/('aff-data-'+c)/'actions.csv')}
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained',gridspec_kw=dict(width_ratios=[1.,2.3]))
    groups=[('Unclear bin',len(b)//4),('Initial clearance',len(selected)),
            ('Confirmed',len({r['seed'] for r in b if r['success']=='1'}))]
    for i,(name,n) in enumerate(groups):
        ax.barh(i,n,color=['#405473','#888997','#087f78'][i],height=.54)
        ax.text(n+2,i,str(n),va='center',fontsize=11)
    ax.set(yticks=range(3),yticklabels=[k for k,n in groups],xlabel='Scenes',xlim=(0,139),title='Arm observation gate')
    ax.invert_yaxis()
    for i,s in enumerate(selected):
        frozen=sum(int(fixed[s,a]['success']) for a in ACTIONS)
        bx.text(0,i,f'{frozen}/9',ha='center',va='center')
        for j,k in enumerate(look):
            r=arm[s,k]
            value=(r['reason'] if r['steps']!='0' else r['preview']).replace('target_scene','target').replace('bin_occluded','occluded').replace('blind_sweep','veto')
            color='#087f78' if value=='ok' else '#a24929' if value=='veto' else '#44556b'
            bx.text(j+1,i,value,va='center',ha='center',color=color,weight='bold' if value=='ok' else 'normal')
    bx.set(yticks=range(len(selected)),yticklabels=selected,xticks=range(5),xticklabels=['Fixed','-1.4 rad','+1.4 rad','Half turn','Shoulder'],
           xlim=(-.45,4.7),ylim=(len(selected)-.5,-.5),title='Scenes with at least one LOOK path')
    bx.tick_params(length=0,pad=8)
    for i in range(0,len(selected),2):
        bx.axhspan(i-.5,i+.5,color='#eef2f6',zorder=-1)
    fig.suptitle('Development only    /    Uncertain or occluded overhead observation')
    fig.savefig(FIG/'turns.png',dpi=145,bbox_inches='tight')
    plt.close(fig)


def calibration(part):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=OUT/('aff-score' if part=='test' else 'aff-fit')
    data=rows(directory/(part+'_forecast.csv'))
    binned=[]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.5,4.0),layout='constrained')
    for axis,key,column in [(ax,'destination','destination'),(bx,'success','both')]:
        axis.plot([0,1],[0,1],ls='--',c='#a5b1bf',lw=1.3,label='Perfect calibration')
        for m,color in zip(('logistic','trees','mlp','encoder_mlp'),('#056b5e','#c95024','#4961bc','#7f4094')):
            x=np.asarray([float(r[key+'_'+m]) for r in data])
            y=np.asarray([int(r[column]) for r in data])
            subset=[]
            for i in range(10):
                use=np.minimum((10*x).astype(int),9)==i
                if use.any():
                    subset.append(dict(model=m,label=key,bin=i,n=int(use.sum()),expected=float(x[use].mean()),
                                       observed=float(y[use].mean())))
            binned.extend(subset)
            axis.plot([r['expected'] for r in subset],[r['observed'] for r in subset],'.-',c=color,label=m,lw=1.25,ms=7)
        axis.set(title='Bin alone' if column=='destination' else 'Target and bin',xlabel='Predicted probability',
                 ylabel='Observed frequency',xlim=(-.04,1.04),ylim=(-.04,1.04))
        axis.grid(alpha=.15)
    ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Calibration by action   /   Nonempty bins only')
    fig.savefig(FIG/(part+'_curves.png'),dpi=145,bbox_inches='tight')
    plt.close(fig)
    write(RESULT/(part+'_curves.csv'),binned)


def hard():
    path=OUT/'aff-hard'/'actions.csv'
    dataset=rows(path)
    details=[]
    for case in sorted({r['case'] for r in dataset}):
        b=[r for r in dataset if r['case']==case]
        details.append(dict(case=case,scenes=len({r['scene'] for r in b}),requests=len(b),
                       count=sum(int(r['success']) for r in b),wrong=sum(int(r['wrong']) for r in b),
                       reasons=json.dumps(Counter(r['reason'] for r in b),sort_keys=True)))
    write(RESULT/'hard.csv',details)


if __name__=='__main__':
    RESULT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True,parents=True)
    inventory()
    turn_audit()
    branch_chart()
    hard()
    summary={}
    for split,job in [('validation','aff-fit'),('test','aff-score')]:
        if (OUT/job/'run.json').exists():
            summary[split]={**analyze(split),**checks(split)}
            charts(split)
            calibration(split)
    save(RESULT/'summary.json',summary)
    print(summary)
