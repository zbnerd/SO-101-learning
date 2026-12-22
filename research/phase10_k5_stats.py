"""ICROS 2027. Paired analyses of archived K3, live K5 and matched depth controls."""
from collections import Counter, defaultdict
from math import sqrt
from scipy.stats import binomtest
from phase09_gates_cpu import write
from phase09_pitch_stats import flag, exact, cause
from phase10_loop_collect import observations
from phase10_k5_cpu import OUT, OLD_RUN, JOBS, FINAL, FROZEN, load, save, read, digest
from phase10_k5_collect import audit

OLD, NEW = 'historical', 'confirmation'
METHODS = {OLD: ('Depth','K3','K5'), NEW: ('Depth','K5')}
GROUPS = ('all', *JOBS)
FIELDS = ('initial_clear','first_bin','select_ok','selected','plan','gate','lift','hold','reconfirmed',
          'plan_planned','transfer','physical','verified','withdraw','home','complete','strict_complete')
CHECKS = ('collision','drop','recontact','unexpected','wrong')


def bounds(x, n):
    return tuple(binomtest(x,n).proportion_ci(method='wilson'))


def contrast(cells):
    """Newcombe paired score interval with a corrected positive correlation (method 10)."""
    a,b,c,d = (cells[key] for key in ((1,1),(0,1),(1,0),(0,0)))
    n = a+b+c+d
    old, new = (a+c)/n, (a+b)/n
    lo,hi = bounds(a+c,n)
    ln,hn = bounds(a+b,n)
    num = a*d-b*c
    den = sqrt((a+b)*(a+c)*(b+d)*(c+d))
    rho = (max(num-n/2,0) if num>0 else num)/den if den else 0.
    def span(x,y):
        return sqrt(max(x*x+y*y-2*rho*x*y,0.))
    gap = new-old
    return dict(n=n,retained=a,gain=b,loss=c,neither=d,base=a+c,candidate=a+b,
                delta=gap,relative=(b-c)/(a+c) if a+c else None,
                low=gap-span(new-ln,hi-old),high=gap+span(hn-new,old-lo),
                p_exact=exact(b,c),rho=rho)


def outcome(r):
    if flag(r):
        return 'complete'
    if r['reason']=='plan_budget':
        return 'planning_budget'
    if r['reason'] in ('horizon','state_timeout'):
        return 'clock_limit'
    if r['reason']=='destination_lost':
        return 'destination_recheck'
    if r['failure'] in ('PLAN_APPROACH','PLAN_GRASP','PLAN_TRANSPORT','VERIFY_FREE_SPACE') or 'ik' in r['reason']:
        return 'geometry_or_planning'
    if r['failure'] in ('OBSERVE','SELECT_TARGET','ESTIMATE_POSE','REOBSERVE'):
        return 'perception'
    return 'physical_or_execution_check'


def enriched(root, prior):
    if prior:
        card=load(root/'run.json')
        for f in ('observations.csv','adoptions.csv','events.csv','trials.csv','receipts.csv','runtime.json'):
            assert digest(root/f)==card['sha256'][f]
        assert load(root/'runtime.json')['weight']==load(FROZEN)['weight']
        data,frames=read(root/'trials.csv'),read(root/'observations.csv')
        observations(data,frames,read(root/'adoptions.csv'))
    else:
        data,frames=audit(root.name)
    logs=defaultdict(list)
    for obs in frames:
        logs[obs['track']].append(obs)
    timings={x['track']:float(x['total_s']) for x in read(root/'receipts.csv')}
    states=defaultdict(list)
    for event in read(root/'events.csv'):
        states[event['track']].append(event['state'])
    for r in data:
        if prior and r['policy'] not in ('A','C'):
            continue
        method='Depth' if r['policy']=='A' else ('K3' if prior else 'K5')
        cohort=OLD if prior else r['cohort']
        track=r['track']
        assert states[track]==r['states'].split('|')
        assert flag(r)==int(r['stop']=='COMPLETE') and flag(r,'strict_complete')<=flag(r)
        obs=logs[track]
        first=obs[0]
        recheck=[p for p in obs if p['state']=='VERIFY_DESTINATION']
        calls=sum(p['source']=='whole_depth' for p in obs)
        key=dict(cohort=cohort,method=method,job=root.name,trial_id=root.name+'/'+track)
        item=dict(r,**key)
        item.update(initial_clear=int(first['reason']=='clear'),initial_reason=first['reason'],
                    first_rgb=first['rgb_sha'],first_conf=first['conf'],first_area=first['pred_px'],
                    first_iou=first['iou'],post_lift='|'.join(p['reason'] for p in recheck),
                    reconfirmed=int('PLAN_TRANSPORT' in states[track]),
                    packets=len(obs),actual_calls=calls,post_lift_calls=len(recheck) if calls else 0,
                    network_ms=sum(float(p['net_ms'] or 0) for p in obs),recorded_s=timings[track],
                    terminal='COMPLETE' if flag(r) else r['reason'],category=outcome(r),subtype=cause(r))
        assert 0<=int(r['steps'])<=18000
        assert all(flag(item,k) in (0,1) for k in FIELDS)
        assert int(r['select_ok'])==int('ESTIMATE_POSE' in states[track])
        yield item,[dict(o,seed=r['seed'],group=r['group'],**key) for o in obs]


def summarize(rows,cohort,group,method):
    hits={k:sum(flag(r,k) for r in rows) for k in (*FIELDS,*CHECKS)}
    n=len(rows)
    assert n==(120 if group=='all' else 30)
    clear=hits['initial_clear']
    both=sum(flag(x)*flag(x,'initial_clear') for x in rows)
    lo,hi=bounds(hits['complete'],n)
    sl,sh=bounds(hits['strict_complete'],n)
    return dict(cohort=cohort,group=group,method=method,n=n,**hits,rate=hits['complete']/n,
                low=lo,high=hi,strict_rate=hits['strict_complete']/n,strict_low=sl,strict_high=sh,
                clear_and_complete=both,clear_then_fail=clear-both,
                complete_after_refusal=hits['complete']-both,ppv=both/clear if clear else None,
                post_lift_lost=sum(x['terminal']=='destination_lost' for x in rows),
                **{k:sum(int(r[k]) for r in rows) for k in ('actual_calls','post_lift_calls','packets','steps')},
                **{k:sum(float(r[k]) for r in rows) for k in ('duration','session_s','recorded_s','network_ms')})


def check_pairs(rows):
    by_seed=defaultdict(dict)
    for r in rows:
        s=int(r['seed'])
        assert r['method'] not in by_seed[s]
        by_seed[s][r['method']]=r
    assert len(by_seed)==len({d['Depth']['initial'] for d in by_seed.values()})==240
    assert len({d['Depth']['scene'] for d in by_seed.values()})==240
    common=('cohort','group','shape','scene','initial','cube_x','cube_y','cube_yaw','dest_x','dest_y','dest_yaw')
    for s,methods in sorted(by_seed.items()):
        base=methods['Depth']
        assert set(methods)==set(METHODS[base['cohort']])
        pair={k:base[k] for k in common}
        assert all(all(r[k]==pair[k] for k in common) for r in methods.values())
        pair.update(seed=s,order='archived' if 'K3' in methods else '/'.join(
            sorted(methods,key=lambda k:int(methods[k]['position']))))
        for method in METHODS[base['cohort']]:
            row=methods[method]
            for k in ('trial_id','terminal','failure','initial_reason','post_lift','reason','category',*FIELDS):
                pair[method+'_'+k]=row[k]
            if method!='K5':
                y=methods['K5']
                pair[method+'_to_K5']=flag(y)-flag(row)
                pair[method+'_clear_change']=y['initial_clear']-row['initial_clear']
        if 'K3' in methods:
            for k in ('first_rgb','first_conf','first_area','first_iou'):
                pair[k+'_match']=int(methods['K3'][k]==methods['K5'][k])
        yield pair


def compare(rows,cohort,group,baseline,challenger,field):
    a,b=baseline+'_',challenger+'_'
    counts=Counter((flag(r,a+field),flag(r,b+field)) for r in rows)
    return dict(cohort=cohort,group=group,baseline=baseline,challenger=challenger,metric=field,
                **contrast(counts))


def recovery(pairs):
    old=[r for r in pairs if r['cohort']==OLD]
    lost=[r for r in old if flag(r,'Depth_complete') and not flag(r,'K3_complete')]
    assert Counter(r['K3_terminal'] for r in lost)=={'bin_occluded':9,'target_scene':2,'destination_lost':3}
    table=[]
    for reason in ('bin_occluded','target_scene','destination_lost','all'):
        block=[r for r in lost if reason in (r['K3_terminal'],'all')]
        residual=Counter(r['K5_terminal'] for r in block if not flag(r,'K5_complete'))
        table.append(dict(k3_terminal=reason,n=len(block),k3_clear=sum(r['K3_initial_clear'] for r in block),
                     k5_clear=sum(r['K5_initial_clear'] for r in block),
                     recovered=sum(flag(r,'K5_complete') for r in block),remaining=sum(residual.values()),
                     residual='|'.join(f'{k}={v}' for k,v in sorted(residual.items()))))
    return lost,table


def packet_comparison(obs, prior):
    """Match visits within each FSM state. A missing visit is not a refusal."""
    src=OLD_RUN/'loop-audit'
    assert digest(src/'masks.csv')==load(src/'run.json')['sha256']['masks.csv']
    masks={(r['track'],r['packet']):r for r in read(src/'masks.csv')}
    def by_visit(entries):
        seen=Counter()
        result={}
        for r in entries:
            if not r['track'].endswith('_C'):
                continue
            key=(r['track'],r['state'])
            seen[key]+=1
            result[key+(seen[key],)]=r
        return result
    k3=by_visit(prior)
    k5=by_visit(r for r in obs if r['cohort']==OLD)
    contrasts=[]
    for key in sorted(k3.keys()|k5.keys()):
        track,state,visit=key
        left=k3.get(key)
        right=k5.get(key)
        row=dict(track=track,seed=track.split('_')[1],state=state,visit=visit,
                 both=int(bool(left and right)))
        if left:
            rec=masks[track,left['packet']]
            assert rec['returned']==left['reason'] and rec['area']==left['pred_px']
            for col in ('rim_visible','rim_kept','full_sectors','mask_sectors'):
                row['K3_'+col]=rec[col]
        if left and right:
            row['same_rgb']=int(left['rgb_sha']==right['rgb_sha'])
            row['same_step']=int(left['step']==right['step'])
            row['same_prediction_summary']=int(all(left[k]==right[k] for k in ('pred_px','conf','box','detections')))
        for method,r in [('K3',left),('K5',right)]:
            if r:
                for k in ('step','packet','reason','proposal','veto_probe','coverage','iou','rgb_sha','conf'):
                    row[method+'_'+k]=r[k]
        contrasts.append(row)
    return contrasts


def export():
    pool, current, obs, previous = [], [], [], []
    spec=load(FROZEN)
    for job in load(FINAL)['jobs']:
        for x,frames in enriched(OLD_RUN/job,True):
            pool.append(x)
            previous.extend(frames)
    for job in spec['jobs']:
        for r,f in enriched(OUT/job,False):
            current.append(r)
            obs.extend(f)
    assert len(current)==len({x['trial_id'] for x in current})==360
    assert len(obs)==len({(x['trial_id'],x['packet']) for x in obs})
    pool+=current
    pairs=list(check_pairs(pool))
    old=[r for r in pairs if r['cohort']==OLD]
    assert len(old)==120
    assert Counter((r['group'],r['order']) for r in pairs if r['cohort']==NEW)=={
        (g,order):15 for g in JOBS for order in ('Depth/K5','K5/Depth')}
    assert Counter((r['group'],r['shape'],r['cohort']) for r in pairs)=={
        (g,s,c):15 for g in JOBS for s in ('round_bin','square_bin') for c in METHODS}
    lost,recovered=recovery(pairs)
    stages,failures,comparisons,flow=[],[],[],[]
    for cohort,methods in METHODS.items():
        for group in GROUPS:
            def inside(x):
                return x['cohort']==cohort and group in ('all',x['group'])
            subset=list(filter(inside,pairs))
            for method in methods:
                rows=[r for r in pool if inside(r) and r['method']==method]
                s=summarize(rows,cohort,group,method)
                stages.append(s)
                fails=Counter((x['category'],x['failure'],x['terminal']) for x in rows if not flag(x))
                assert sum(fails.values())+s['complete']==s['n']
                for (cat,stage,reason),n in sorted(fails.items()):
                    failures.append(dict(cohort=cohort,group=group,method=method,stage=stage,
                                         category=cat,reason=reason,n=n,rate=n/s['n']))
            for i,left in enumerate(methods):
                for right in methods[i+1:]:
                    for key in FIELDS:
                        comparisons.append(compare(subset,cohort,group,left,right,key))
                    for combo,n in sorted(Counter(tuple(flag(r,m+'_'+k) for k in ('initial_clear','complete')
                                                        for m in (left,right)) for r in subset).items()):
                        flow.append(dict(cohort=cohort,group=group,baseline=left,challenger=right,
                            before_clear=combo[0],after_clear=combo[1],before_done=combo[2],after_done=combo[3],n=n))
    main=[s for s in stages if s['group']=='all']
    assert [(x['method'],x['initial_clear'],x['complete']) for x in main[:2]]==[
        ('Depth',92,49),('K3',77,35)]
    assert sum(x['K3_initial_clear'] and not x['Depth_initial_clear'] for x in old)==0
    contrasts=[s for s in comparisons if s['group']=='all' and s['metric']=='complete']
    table2=[]
    for s in comparisons:
        if s['cohort']==NEW and s['metric']=='complete':
            r=dict(s)
            for x in stages:
                if x['cohort']==NEW and x['group']==s['group']:
                    for k in ('initial_clear','complete','strict_complete','rate','low','high'):
                        r[x['method']+'_'+k]=x[k]
            table2.append(r)
    saved=dict(trials=current,observations=obs,pairs=pairs,failures=failures,
               visits=packet_comparison(obs,previous),
               recovery14=lost,stages=stages,contrasts=comparisons,approval_flow=flow,
               table1=main[:3],table2=table2,table3=recovered)
    for name,data in saved.items():
        write(OUT/(name+'.csv'),data)
    totals=dict(manifest=digest(FROZEN),weight=spec['weight'],historical_runs=120,confirmation_runs=240,
                initial_pairs=len(pairs),trials=len(current),packets=len(obs),
                calls=sum(r['actual_calls'] for r in current),steps=sum(int(x['steps']) for x in current),
                first_equal={k:sum(r[k+'_match'] for r in old) for k in ('first_rgb','first_conf','first_area','first_iou')},
                audit={job:dict(wall=load(OUT/job/'runtime.json')['wall'],run=digest(OUT/job/'run.json'),
                    bytes=sum(int(r['size']) for r in read(OUT/job/'receipts.csv'))) for job in spec['jobs']},
                stages=main,paired=contrasts,recovery=recovered,hashes={f:digest(OUT/(f+'.csv')) for f in saved})
    save(OUT/'summary.json',totals)
    return totals


def crosscheck():
    """Re-count the exported files from serialized columns, independent of pair construction."""
    stats=load(OUT/'summary.json')
    for f,h in stats['hashes'].items():
        assert digest(OUT/(f+'.csv'))==h
    t=read(OUT/'trials.csv')
    o=read(OUT/'observations.csv')
    assert (len(t),len(o))==(360,stats['packets'])
    assert sum(int(r['steps']) for r in t)==stats['steps']
    assert stats['calls']==sum(x['source']=='whole_depth' for x in o)
    pairs=read(OUT/'pairs.csv')
    by_id={r['trial_id']:r for r in t}
    for row in pairs:
        for m in METHODS[row['cohort']]:
            if row['cohort']==NEW or m=='K5':
                r=by_id.pop(row[m+'_trial_id'])
                assert all(row[k]==r[k] for k in ('seed','shape','scene','initial','group'))
                assert all(flag(r,k)==flag(row,m+'_'+k) for k in FIELDS)
    assert not by_id
    for row in read(OUT/'stages.csv'):
        selected=[x for x in pairs if row['group'] in ('all',x['group']) and row['cohort']==x['cohort']]
        n=int(row['n'])
        assert len(selected)==n
        for k in FIELDS:
            assert int(row[k])==sum(flag(r,row['method']+'_'+k) for r in selected)
        assert int(row['complete'])/n==float(row['rate'])
        assert int(row['strict_complete'])/n==float(row['strict_rate'])
    for r in read(OUT/'contrasts.csv'):
        assert flag(r,'candidate')-flag(r,'base')==flag(r,'gain')-flag(r,'loss')
        assert sum(flag(r,k) for k in ('gain','loss','retained','neither'))==int(r['n'])
    for k in ('table1','table2','table3'):
        lines=read(OUT/(k+'.csv'))
        if k=='table1':
            assert [flag(r) for r in lines]==[r['complete'] for r in stats['stages'][:3]]
        if k=='table2':
            assert [(flag(r,'base'),flag(r,'candidate')) for r in lines]==[
                (flag(r,'Depth_complete'),flag(r,'K5_complete')) for r in lines]
        if k=='table3':
            assert sum(flag(r,'K5_complete') for r in read(OUT/'recovery14.csv'))==flag(lines[-1],'recovered')
    return stats


if __name__=='__main__':
    export()
    result=crosscheck()
    print(result['calls'],result['first_equal'],result['paired'])
