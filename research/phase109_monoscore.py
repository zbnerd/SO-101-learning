"""Compare Mono with Cross at identical task starts and at the no-grasp stop."""
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from phase109_monoalloc import OUT, CROSS, JOBS, PAIR, prior, batches, design, grid
from phase109_recovery_score import read,write,save
from phase109_prescore import terminal,events
from phase109_glimpsescore import scores
import phase109_crossrecord as record
import phase109_crossscore as before
import phase109_twinscore as twin

ALL=(*JOBS,PAIR)


def collect(scratch,job):
    assert job in ALL
    with patch.multiple(record,OUT=OUT,TASKS=ALL,SIDE_BATCHES=ALL):
        record.collect(scratch,job)


def verify():
    cfg=json.loads((OUT/'fixtures.json').read_bytes())
    with design():
        assert cfg['positive']==prior.verify(cfg['random'],read(OUT/'screen.csv'))
    for a,b in zip(grid(),read(OUT/'grid.csv'),strict=True):
        assert {k:str(v) for k,v in a.items()}==b
    files={job:OUT/(job+'.json') for job in ALL}
    data={}
    boundary=[]
    old={r['id']:r for r in read(CROSS/'negative.csv')}
    for job,config in batches():
        assert config==json.loads(files[job].read_bytes())
        with patch.multiple(twin,OUT=OUT,FILES=files):
            data[job]=twin.load(job)
        assert set(data[job])=={str(r['seed']) for r in config['tasks']}
        with patch.object(before,'OUT',OUT):
            arms=before.boundaries(job)
        assert len(arms)==3*len(config['controls'])
        for i,item in enumerate(config['controls']):
            name=item['id']
            row=dict(id=name,seed=item['seed'],group='new' if job==PAIR else 'previous',job=job)
            for j,arm in enumerate(('Span','Mono','Cross')):
                r=arms[name,arm]
                assert r['seed']==str(item['seed']) and int(r['order'])==(j-i)%3
                row.update({arm:int(r['plan']),arm+'_stop':r['reason'],arm+'_ms':r['prepare_ms'],
                            arm+'_views':int(r.get('cross_views') or 0),arm+'_steps':int(r['steps'])})
                if job!=PAIR and arm!='Mono':
                    assert r['plan']==old[name][arm] and r['reason']==old[name][arm+'_stop']
            m,c=arms[name,'Mono'],arms[name,'Cross']
            row.update(compare_views(m,c,'cross_'))
            boundary.append(row)
    assert len({r['id'] for r in boundary})==len(boundary)
    return data,boundary


def compare_views(m,c,prefix=''):
    def value(obs,k):
        return obs.get(prefix+k,'')
    n=int(value(m,'views') or 0)
    k=int(value(c,'views') or 0)
    assert n in (0,1) and n==min(1,k) and k<=2
    assert not value(m,'digest_90')
    if n:
        assert len(value(m,'digest_270'))==64 and value(m,'digest_270')==value(c,'digest_270')
        for key in ('original_cells','cells_270','blocked'):
            assert value(m,key)==value(c,key)
        if k==2:
            assert value(m,'status')=='unseen_space' and len(value(c,'digest_90'))==64
        else:
            assert value(m,'status')==value(c,'status')
    return dict(common=n,mono_ms=value(m,'wall_ms'),cross_ms=value(c,'wall_ms'),
                mono_gate=value(m,'status'),cross_gate=value(c,'status'))


def compare(data):
    old={s:v for j in before.BASE for s,v in before.validated(j).items()}
    assert len(old)==128 and old.keys().isdisjoint(data[PAIR])
    ref={**old,**data[PAIR]}
    for j in JOBS:
        for s,(m,trace,exact) in data[j].items():
            c,base,_=ref[s]
            assert m['initial']==c['initial'] and m['scene']==c['scene'] and m['split']==c['split']=='diagnostic'
            a,b=[events(log,'cross') for log in (trace,base)]
            assert len(a)==len(b)<=1
            x,y=[v[0] if v else {} for v in (a,b)]
            row=dict(seed=s,job=j,group='previous' if s in old else 'new',same=int(m['sha256']==c['sha256']),
                     stop=terminal(m),prior_stop=terminal(c),approach_s=m['approach_s'],
                     prior_approach_s=c['approach_s'],failure=m['failure'],views=int(x.get('views') or 0),
                     prior_views=int(y.get('views') or 0),exact=exact,**compare_views(x,y),**scores(m))
            row.update({'prior_'+key:v for key,v in scores(c).items()})
            if row['prior_views']==2:
                assert not row['steps'] and row['stop']=='unseen_space'
            elif row['stop']=='state_timeout':
                from phase09_fsm_core import LIMIT
                assert m['failure']=='PLAN_APPROACH' and float(m['approach_s'])>LIMIT
                assert m['veto']=='state_timeout' and not row['recovered']
            else:
                assert row['same'] and row['stop']==row['prior_stop']
            yield row


def totals(rows,dual):
    for group in ('previous','new','all'):
        a,b=[[r for r in dataset if group=='all' or r['group']==group] for dataset in (rows,dual)]
        rec=dict(group=group,n=len(a),controls=len(b))
        for key in ('same','views','prior_views','selected','prior_selected','hold','prior_hold',
                    'arrival_home','prior_arrival_home','recovered','prior_recovered'):
            rec[key]=sum(r[key] for r in a)
        for key in ('Span','Mono','Cross','Mono_views','Cross_views'):
            rec[key]=sum(r[key] for r in b)
        rec.update(lost=sum(r['prior_recovered']>r['recovered'] for r in a),
                   gained=sum(r['prior_recovered']<r['recovered'] for r in a),
                   matched=sum(r['common'] for r in a+b))
        for key in ('mono_ms','cross_ms'):
            times=[float(r[key]) for r in b if r['common']]
            if times:
                rec[key]=np.median(times)
        yield rec


def report(rows,dual):
    trials=[r for j in ALL for r in read(OUT/j/'trials.csv')]
    assert len(trials)==176 and len(rows)==len({r['seed'] for r in rows})==152
    scans=read(OUT/'bin.csv')
    return dict(tasks=len(trials),steps=sum(int(r['steps']) for r in trials),
           exact=sum(int(r['exact']) for j in ALL for r in read(OUT/j/'receipts.csv')),
           incidents={k:sum(int(r[k] or 0) for r in trials) for k in ('collision','unexpected','wrong','drop')},
           additional=[r['seed'] for r in rows if r['prior_views']==2],
           stops=Counter(r['stop'] for r in rows),dual_stops=Counter(r['Mono_stop'] for r in dual),
           stationary=Counter(r['status'] for r in scans),bin=Counter(r['bin'] for r in scans))


if __name__=='__main__':
    for job in sys.argv[2:] if len(sys.argv)>2 else ALL if len(sys.argv)>1 else ():
        collect(Path(sys.argv[1]),job)
    if len(sys.argv)<=2:
        data,dual=verify()
        rows=list(compare(data))
        write(OUT/'paired.csv',rows)
        write(OUT/'controls.csv',dual)
        write(OUT/'totals.csv',list(totals(rows,dual)))
        save(OUT/'summary.json',report(rows,dual))
