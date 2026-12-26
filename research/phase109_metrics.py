"""Recorded endpoints, validated motions, paired policies and separate held-out 9n summaries."""
from phase109_score import ROOT,OUT,KG,PREV,Counter,defaultdict,read,write,save,np,json

def paths():
    from phase109_paths import CASES,choose,MODES
    train=json.loads((OUT/'scenes/train.json').read_bytes())
    pool=train['pool']
    assert len(train['templates'])==3
    valid=[]
    failed=[]
    for r in train['training']:
        (valid if r['valid'] else failed).append({k:v for k,v in r.items() if k not in ('tcp','q30')})
    for filename,records in [('train_valid',valid),('train_failed',failed)]:
        write(OUT/(filename+'.csv'),records)
    options={k:[k] for k in MODES[:6]}
    options.update(rules=MODES[:4],kmeans=['km0','km1','km2'])
    proposals=[]
    selections=[]
    scenes=[]
    for case in CASES:
        item=json.loads((OUT/'scenes'/(case+'.json')).read_bytes())
        rows=item['rows']
        outcomes=item['results']
        assert len(rows)==9 and all(r['seed']!=x['seed'] for x in train['training'] for r in rows)
        assert len({tuple(r['knots'][-1]) for r in rows if r.get('knots')})==1
        assert len({tuple(r['start']) for r in rows})==1
        assert set(outcomes)=={r['name'] for r in rows if r['valid']}
        kinds=sorted({r['kind'] for r in rows if r['valid']})
        for r in rows:
            out=outcomes.get(r['name'],dict(issued=0))
            if r['valid']:
                assert out['issued'] and out['steps']<=18000
                assert not out['strict'] or out['complete'] and out['placed'] and out['home']
            proposals.append({k:v for k,v in r.items() if k not in ('q30','tcp','knots','start','ctrl')}|out)
        scenes.append(dict(case=case,seed=item['seed'],approved=len(outcomes),kinds='|'.join(kinds),
            two_or_more=int(len(kinds)>=2),strict_oracle=int(any(v['strict'] for v in outcomes.values())),
            complete_oracle=int(any(v['complete'] for v in outcomes.values()))))
        for method,names in options.items():
            chosen=choose(rows,names)
            tested=[r for r in rows if r['name'] in names]
            winner=next((r for r in tested if r['name']==chosen),{})
            result=outcomes.get(chosen,{})
            selections.append(dict(case=case,method=method,chosen=chosen,issued=int(bool(chosen)),
               proposals=sum(r['reason']!='pair_unavailable' for r in tested),
               approved=sum(r['valid'] for r in tested),checks600=sum(r['n600'] for r in tested),
               planner_ms=sum(r['ms'] for r in tested),stop=result.get('stop',tested[0]['reason'] if len(tested)==1 else 'none_safe'),
               **{k:winner.get(k) for k in ['kind','stops','servo_mm','seconds','length']},
               **{k:result.get(k) for k in ['elapsed','arrived','placed','home','complete','strict']}))
    summary=[]
    reference={r['case'] for r in selections if r['method']=='direct' and r['complete']}
    for policy in options:
        rows=[r for r in selections if r['method']==policy]
        good={r['case'] for r in rows if r['complete']}
        counted={k:sum(r[k] or 0 for r in rows) for k in ('proposals','approved','issued','arrived','placed','home','complete','strict','checks600')}
        costs={k+'_mean':round(float(np.mean([r[k] for r in rows if r[k] is not None])),5)
               for k in ('planner_ms','seconds','elapsed','length','stops','servo_mm')}
        summary.append(dict(method=policy,scenes=len(rows),**counted,**costs,added=len(good-reference),lost=len(reference-good)))
    assert len(scenes)==6
    for key,rows in [('proposals',proposals),('selections',selections),('transport',scenes),('methods',summary)]:
        write(OUT/(key+'.csv'),rows)
    replica=read(KG/'replica.csv')
    base={(r['case'],r['name']):r for r in proposals}
    repeated=[r for r in replica if (r['case'],r['name']) in base]
    assert len(repeated)==54 and len(replica)==72
    for r in repeated:
        first=base[r['case'],r['name']]
        assert (str(first['valid']),first['reason'],first.get('stop',''))==(r['valid'],r['reason'],r['stop'])
        if first['valid']:
            assert r['measured_kind']==first['kind']
            assert first['strict']==int(r['strict'])
    assert not any(r['valid']=='1' for r in replica if r['case'].startswith('tall'))
    print(Counter((r['reason'],r.get('stop')) for r in proposals))

def nine():
    root=ROOT/'results/phase09-scale-v1'
    fsm={x['seed']:x for x in read(root/'scale_classic.csv')}
    print('fsm',len(fsm),sum(int(x['complete']) for x in fsm.values()))
    summary=[]
    detail=[]
    for model in ('bc','act','diffusion'):
        rows=read(root/(model+'_100_trials.csv'))
        series=defaultdict(list)
        for x in read(root/(model+'_100_frames.csv')): series[x['seed'],x['control']].append(x)
        for control in ('hold','linear'):
            for mode in ('guard','raw'):
                batch=[x for x in rows if (x['mode'],x['control'])==(mode,control)]
                assert len(batch)==30 and all(fsm[r['seed']]['initial']==r['initial'] for r in batch)
                summary.append(dict(model=model,control=control,mode=mode,n=len(batch),
                    **{k:sum(int(r[k]) for r in batch) for k in ('bilateral','lift','hold','placed','complete')},
                    median_closest_mm=np.median([float(r['closest_mm']) for r in batch]),
                    median_frames=np.median([int(r['frames']) for r in batch]),stops=dict(Counter(r['stop'] for r in batch))))
                if mode=='raw': continue
                for r in batch:
                    trace=[x for x in series[r['seed'],control] if int(x['frame'])<int(r['frames'])]
                    detail.append(dict(model=model,control=control,seed=r['seed'],guard=r['stop'],first_denied=int(r['attempts'])-1,
                        guard_mm=r['closest_mm'],guard_bilateral=r['bilateral'],first_delta_deg=trace[0]['delta_deg'] if trace else None,
                        first_sample_below_047=next((x['frame'] for x in trace if float(x['gap_rad'])<.47),None),
                        fsm_mm=fsm[r['seed']]['closest_mm'],fsm_complete=fsm[r['seed']]['complete']))
    write(OUT/'nine.csv',summary)
    write(OUT/'nine_paired.csv',detail)

def carry():
    proxy=read(OUT/'carry_offsets.csv')
    records=read(KG/'offsets.csv')
    exact=read(KG/'diagnosis.csv')
    assert len(proxy)==len(records)==len(exact)==234
    keys=lambda r:(r['track'],r['rank'],r['offset_mm'])
    assert len(set(map(keys,exact)))==234
    assert set(map(keys,exact))==set(map(keys,proxy))
    tight={keys(r):r for r in read(KG/'tight.csv')}
    assert len(tight)==18
    grouped=defaultdict(list)
    for r in exact:
        detail=tight.get(keys(r))
        if detail:
            assert detail['sha']==r['sha'] and int(detail['ambiguous'])==0
        lower=detail['tight_residual_mm'] if detail else r['geom_residual_lower_mm']
        r['final_bound_mm']=float(lower)
        r['scope']='virtual_payload_offline'
        r['location']='endpoint' if min(float(r['start_mm']),float(r['goal_mm']))<=0 else 'interior'
        r['classification']='conservative_envelope' if int(r['reproduced']) and float(lower)>0 and int(r['self_contacts'])==0 else 'unresolved'
        grouped[r['track']].append(r)
    write(OUT/'carry_diagnosis.csv',exact)
    summaries=[]
    for track,rows in sorted(grouped.items()):
        ref=[r for r in records if r['track']==track]
        assert len(rows)==len(ref) and {r['status'] for r in ref}=={'envelope'}
        good=[r for r in rows if int(r['reproduced'])]
        end=[r for r in good if min(float(r['start_mm']),float(r['goal_mm']))<=0]
        summaries.append(dict(track=track,candidates=len(rows)//3,offsets=len(rows),exact=len(good),
             unknown=len(rows)-len(good),endpoint=len(end),interior=len(good)-len(end),
             start_blocked=sum(float(r['start_mm'])<=0 for r in good),
             goal_blocked=sum(float(r['goal_mm'])<=0 for r in good),
             min_residual_mm=min((float(r['min_mm']) for r in good),default=None),
             final_geometry_pass=sum(r['classification']=='conservative_envelope' for r in rows),
             min_bound_mm=min(r['final_bound_mm'] for r in good),
             broad_geometry_pass=sum(float(r['geom_residual_lower_mm'])>0 and int(r['self_contacts'])==0 for r in good),
             links=dict(Counter(r['link'] for r in good)),issued=0,completed=0))
    write(OUT/'carry.csv',summaries)

def probes():
    schedules=read(KG/'schedules.csv')
    onset=read(KG/'onset.csv')
    for trial in schedules:
        steps=[r for r in onset if all(r[k]==trial[k] for k in ('seed','schedule')) and r['model']==trial['policy']]
        trial['first_gap_lt047']=next((r['frame'] for r in steps if float(r['gap_rad'])<.47),None)
        trial['first_1deg_arm']=next((r['frame'] for r in steps if r['expert_arm_rad'] and float(r['expert_arm_rad'])>np.pi/180),None)
        trial['wrist_deg']=np.rad2deg(float(steps[-1]['wrist_rad'])-float(steps[0]['wrist_rad']))
        trial['first_target_rad']=steps[0]['expert_arm_rad']
    write(OUT/'schedules.csv',schedules)
    results=[]
    for kind in ('bc','act','diffusion'):
        for cond in ('other','masked','stationary'):
            sub=[r for r in read(KG/'inputs.csv') if r['model']==kind and r['mode']==cond]
            results.append(dict(model=kind,condition=cond,n=len(sub),
              arm_mrad=1000*np.mean([float(r['arm_delta_rad']) for r in sub]),
              jaw_mrad=1000*np.mean([abs(float(r['jaw_delta_rad'])) for r in sub])))
    write(OUT/'sensitivity.csv',results)

if __name__=='__main__':
    paths()
    nine()
    if (KG/'diagnosis.csv').exists(): carry()
    if (KG/'schedules.csv').exists(): probes()
