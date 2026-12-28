"""Reconcile the generated path, actual issued commands, and matched task completions."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys, json
import numpy as np
import torch
from phase09_expert_pack import unpack
from phase110_explore import OUT, FIELDS, read, digest, write, save
from phase110_value import Predictor
from phase110_labels import audit, fixture, check_pair
from phase110_evaluate import endpoint

ARMS=('legacy','rule','alternate','linear','mlp','generated')
SAFETY=('robot_wall','wrong','unexpected','collision','drop','recontact')
FLAGS=('selected','plan','hold','verified','seated60','home15','complete','strict_complete','recovered',*SAFETY)


def verify_path(root,f,gen,opts):
    dst=root/f['split']/'trials'/f['seed']/'generated'
    rec,=read(dst/'receipts.csv')
    x=dict(unpack(dst/rec['path']))
    goal,w=endpoint([float(v['angle']) for v in opts],[float(v['p_success']) for v in opts])
    assert w==float(gen['blend']) and goal==float(gen['angle'])
    n=int(gen['path_frames'])
    info=dict(seed=f['seed'],rule_rad=opts[0]['angle'],other_rad=opts[1]['angle'],
              p_rule=opts[0]['p_success'],p_other=opts[1]['p_success'],angle_rad=goal,
              distinct=gen['distinct'],frames=n,issued=0,confirmed=0,reason=gen['reason'])
    if int(gen['steps'])==0:
        assert not int(gen['recovered'])
        return info
    cmd=x['plans/segment0.npz']['commands']
    assert len(cmd)==n and sha256(cmd.astype('<f8').tobytes()).hexdigest()==gen['path_sha']
    actual=x['sensor/physics.npz']['ctrl'][19:n*20:20]
    assert np.allclose(actual,cmd,rtol=0,atol=1e-12)
    assert abs(cmd[-1,0]-goal)<1e-10
    measured=x['sensor/physics.npz']['q'][n*20-1,0]
    info.update(issued=1,confirmed=1,final_pan_rad=measured,err_rad=abs(measured-goal))
    return info


def table(rows):
    summary,changes=[],[]
    for shape in ('all','round_bin','square_bin','eligible'):
        subset=[r for r in rows if shape=='all' or r['shape']==shape or shape=='eligible' and r['paired']]
        if not subset:
            continue
        for a in ARMS:
            s=[r for r in subset if r['method']==a]
            n=len(s)
            assert n and n*len(ARMS)==len(subset)
            # Some incident fields are inapplicable before contact. Preserve missingness.
            m={k:sum(int(v[k]) for v in s if v[k]!='') for k in FLAGS}
            assert all(v[k]!='' for v in s for k in FLAGS if k not in SAFETY)
            recorded={k+'_recorded':sum(v[k]!='' for v in s) for k in SAFETY}
            assert not any(m[k] for k in SAFETY)
            score=m['recovered']/n
            summary.append(dict(group=shape,method=a,n=n,moved=sum(int(v['steps'])>0 for v in s),
                                **m,**recorded,rate=score,source_runs=sum(v['method']==v['source'] for v in s)))
            if a=='legacy':
                continue
            against='legacy' if a=='rule' else 'rule'
            base={v['seed']:v for v in subset if v['method']==against}
            diff=Counter(int(v['recovered'])-int(base[v['seed']]['recovered']) for v in s)
            both=sum(int(v['recovered']) and int(base[v['seed']]['recovered']) for v in s)
            changes.append(dict(group=shape,base=against,method=a,n=n,gains=diff[1],losses=diff[-1],
               retained=both,common_failure=diff[0]-both,delta_pp=100*(diff[1]-diff[-1])/n,
               command_changed=sum(v['ctrl_sha']!=base[v['seed']]['ctrl_sha'] for v in s)))
    return summary,changes


def report(root):
    torch.set_num_threads(1)
    models={k:Predictor(root,k) for k in ('linear','mlp')}
    observed,full,wide,options,paths,events=[],[],[],[],[],[]
    for f in fixture('test'):
        r,s=audit(root,f,'rule')
        b,_=audit(root,f,'legacy')
        actual={'legacy':b,'rule':r}
        sources={a:'rule' for a in ARMS}
        sources['legacy']='legacy'
        if s:
            second,alt=audit(root,f,'alternate')
            generated,gen=audit(root,f,'generated')
            actual.update(alternate=second,generated=generated)
            for z in (alt,gen):
                check_pair(s,z)
            paths.append(verify_path(root,f,generated,gen))
            sources.update(alternate='alternate',generated='generated')
            features=np.array([[float(v[k]) for k in FIELDS] for v in s],np.float32)
            for method,model in models.items():
                pick,probs=model(features)
                sources[method]=('rule','alternate')[pick]
                if method=='mlp':
                    assert all(abs(float(v['p_success'])-p)<1e-6 for v,p in zip(gen,probs))
                for i,(arm,row) in enumerate([('rule',r),('alternate',second)]):
                    options.append(dict(seed=f['seed'],model=method,action=arm,selected=int(i==pick),
                          probability=probs[i],label=row['label'],angle=row['angle'],**dict(zip(FIELDS,features[i]))))
        for arm, record in actual.items():
            trial, = read(root/'test/trials'/f['seed']/arm/'trials.csv')
            for field in ('complete','strict','qualified','prelift_push_mm','recontacts'):
                record[field]=trial[field]
            assert int(record['recovered'])<=int(record['strict_complete'])<=int(record['complete'])
            if not record['reason'] and int(record['complete']) and not int(record['strict_complete']):
                record.update(reason='strict_failed',failure='QUALITY')
        observed.extend(actual.values())
        for arm in actual:
            src=root/'test/trials'/f['seed']/arm
            for v in read(src/'sensing.csv'):
                if v['kind'] in ('action_choice','generated_path','decision','first','precheck','roi_guard','target','bin'):
                    events.append(dict(v,execution=arm,seed=f['seed']))
        row=dict(seed=f['seed'],shape=f['shape'],initial=f['initial'],paired=int(bool(s)))
        for arm in ARMS:
            outcome=actual[sources[arm]]
            full.append(dict(outcome,method=arm,source=sources[arm],paired=int(bool(s))))
            row[arm+'_source']=sources[arm]
            for key in ('reason','complete','recovered','angle','hold'):
                row[arm+'_'+key]=outcome[key]
        row['either_complete']=max(int(row[a+'_complete']) for a in ('rule','alternate'))
        row['any_complete']=max(row['either_complete'],int(row['generated_complete']))
        row['oracle_pair']=max(int(row[a+'_recovered']) for a in ('rule','alternate'))
        row['oracle_with_generated']=max(row['oracle_pair'],int(row['generated_recovered']))
        wide.append(row)
    assert len(wide)==30 and len(full)==30*len(ARMS)
    summary,changes=table(full)
    stops=Counter((r['method'],r['shape'],r['failure'],r['reason'],int(int(r['steps'])>0)) for r in full)
    groups=dict(physical=observed,policies=full,paired=wide,paths=paths,probabilities=options,events=events,
                summary=summary,changes=changes,stops=[dict(method=m,shape=s,stage=k,reason=why,moved=t,n=n)
                    for (m,s,k,why,t),n in sorted(stops.items())])
    for key,objects in groups.items():
        write(OUT/(key+'.csv'),objects)
    save(OUT/'audit.json',dict(freeze=digest(OUT/'freeze.json'),physical_runs=len(observed),
         samples=sum(int(v['steps']) for v in observed),exact=sum(int(v['exact']) for v in observed),
         comparisons=sum(int(v['comparisons']) for v in observed),
         any_two=sum(v['oracle_pair'] for v in wide),any_three=sum(v['oracle_with_generated'] for v in wide),
         all_methods=sum(max(int(v[k+'_recovered']) for k in ARMS) for v in wide),
         ledger_sha={k:digest(OUT/(k+'.csv')) for k in groups}))
    print('test runs',len(observed),'choices',len(paths))
    print([(r['method'],r['recovered']) for r in summary if r['group']=='all'])


if __name__=='__main__':
    report(Path(sys.argv[1]))
