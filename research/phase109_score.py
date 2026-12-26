"""Join hash-verified outputs. Unknown outcomes remain separate from verified failures."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import csv,json,sys
import numpy as np
from phase109_collect import ROOT,PREV,OUT,ACTIONS,digest,verify,signature,identity
from phase109_audit import read,audit,CONSTANT

KG=OUT/'kaggle'
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def key(r): return int(r['seed']),r['action']
def mapping(rows):
    d={key(r):r for r in rows}
    assert len(d)==len(rows)
    return d
def old_bank():
    src=PREV/'zo-bank/choices.csv'
    frozen=json.loads((OUT/'frozen.json').read_bytes())
    assert frozen['file']==digest(src)
    old=mapping([r for r in read(src) if r['mode']=='original' and r['split'] in ('train','validation')])
    assert len(old)==4800
    count={a:sum(x['action']==a and x['split']=='train' and x['success']=='1' for x in old.values()) for a in CONSTANT}
    assert frozen['confirmed']==count and frozen['action']==max(count,key=count.get)
    return old,frozen['action']

def motion(base):
    spec=(base/'full/ok').read_text()
    alloc=json.loads((base/'full/0/allocation.json').read_bytes())
    assert spec==(base/'pilot/ok').read_text()==identity(alloc)
    old,_=old_bank()
    archived=mapping(read(KG/'archive.csv'))
    parents={int(s['seed']):s['parent'] for s in read(PREV/'zo-bank/scenes.csv')}
    rows=[]
    for f in sorted((base/'full').glob('*-forward.json')):
        data=json.loads(f.read_bytes())
        for x in verify(data,spec):
            before=old[key(x)]
            assert x['parent']==parents[x['seed']]
            assert all(str(x[k])==before[k] for k in ('split','group','before','gate','eligible'))
            assert np.allclose(json.loads(x['q_end']),json.loads(before['q_end']),rtol=0,atol=1e-14)
            if x['issued']:
                path=base/data['dir']/("turn-%s-%s.npz"%key(x))
                assert digest(path)==x['sha']
                with np.load(path,allow_pickle=False) as z:
                    cmd=z['commands'].reshape(-1,6)
                    assert len(cmd)*20==len(z['q'])==x['steps']==x['checks_600'] and x['arrived']
                    assert sha256(z['q'].tobytes()).hexdigest()==x['qsha']
                    assert np.array_equal(z['restore_after'][1:7],z['q'][-1])
                    x['cmd_sha']=sha256(cmd.tobytes()).hexdigest()
                    x['pose_sha']=sha256(z['restore_after'][:189].tobytes()).hexdigest()
                if key(x) in archived:
                    a=archived[key(x)]
                    x['old_q_exact']=int(x['qsha']==a['qsha'])
                    x['old_cmd_exact']=int(x['cmd_sha']==a['cmd_sha'])
            rows.append(x)
    assert set(mapping(rows))==set(old)
    assert sum(x['issued'] for x in rows)==sum(x['eligible'] for x in rows)==3337
    pilots=[]
    indexed=mapping(rows)
    for f in sorted((base/'pilot').glob('*.json')):
        data=json.loads(f.read_bytes())
        trial=verify(data,spec)
        assert signature([indexed[key(r)] for r in trial])==signature(trial)
        for x in trial:
            if x['issued']:
                path=base/data['dir']/("turn-%s-%s.npz"%key(x))
                assert digest(path)==x['sha']
                with np.load(path) as z:
                    assert sha256(z['restore_after'][:189].tobytes()).hexdigest()==indexed[key(x)]['pose_sha']
            pilots.append({k:x.get(k) for k in ('seed','action','order','gate','issued','steps','reason','qsha','parent','after_parent')})
    assert len(pilots)==72
    save(OUT/'collection.json',dict(spec=spec,**alloc['collection'],pilot_trials=len(pilots),
         old_q_exact=sum(x.get('old_q_exact',0) for x in rows),old_cmd_exact=sum(x.get('old_cmd_exact',0) for x in rows),
         aligned=sum(x['aligned'] for x in rows),veto=sum(x['veto'] for x in rows),
         reasons=Counter(x['reason'] for x in rows),steps=sum(x['steps'] for x in rows),
         diagnostic_scenes=sum(x['split']=='diagnostic' for x in alloc['jobs']['zo-bank']),diagnostic_issued=0))
    write(OUT/'pilot.csv',pilots)
    write(OUT/'motion.csv',rows)

def combine(r,e):
    out=dict(r,local_reason=r['reason'],local_success=r['success'])
    if not e: return out
    if key(r)!=key(e) or e['parent']!=r['parent'] or e['pose_sha']!=r.get('pose_sha') or r['issued']!='1':
        raise ValueError('endpoint identity')
    if r['success'] and r['success']!=e['success']: raise ValueError('inconsistent observation')
    for k in ('success','reason','destination','wrong'): out[k]=e[k]
    return out

def lock():
    # Freeze a second constant using *only* training scenes of the uncapped archive control.
    old,original=old_bank()
    replay=mapping(read(KG/'reobserved.csv'))
    counts={a:sum(x['split']=='train' and x['action']==a and k in replay and replay[k]['success']=='1'
                  for k,x in old.items()) for a in CONSTANT}
    chosen=max(CONSTANT,key=counts.get)
    save(OUT/'frozen_all.json',dict(criterion='uncapped archive replay, train only',confirmed=counts,
                                    old_action=original,action=chosen,sha=digest(KG/'reobserved.csv')))
    for k,x in old.items():
        if k in replay:
            assert x['eligible']=='1'
            x.update(issued='1',success=replay[k]['success'],steps=replay[k]['steps'])
    control,_=audit(list(old.values()))
    save(OUT/'archive_control.json',control)

def score():
    old,previous=old_bank()
    frozen=json.loads((OUT/'frozen_all.json').read_bytes())
    fixed=frozen['action']
    assert frozen['sha']==digest(KG/'reobserved.csv')
    evidence=mapping(read(KG/'endpoints.csv'))
    rows=[combine(x,evidence.get(key(x))) for x in read(OUT/'motion.csv')]
    assert {key(x) for x in rows if x['issued']=='1'}==set(evidence)
    report,matrix=audit(rows)
    indexed=mapping(rows)
    assert {a:report['train']['counts'][a]['ok'] for a in CONSTANT}==frozen['confirmed']
    report['results_by_reason']=Counter(x['reason'] for x in rows)
    report['old_paired']=Counter((x['success']+'->'+indexed[k]['success']) for k,x in old.items() if x['issued']=='1')
    comparison=[]
    for m in matrix:
        seed=int(m['seed'])
        used=[a for a in ACTIONS if old[seed,a]['issued']=='1']
        assert len(used)<=2
        record={a:m[a]=='1' for a in ACTIONS}
        assert all(m[a]!='?' for a in ACTIONS)
        comparison.append(dict(seed=seed,split=m['split'],fixed=fixed,fixed_ok=int(record[fixed]),old_fixed=int(record[previous]),
            first=used[0] if used else '',first_ok=int(bool(used and record[used[0]])),
            previous_issued='|'.join(used),previous_budget=int(any(record[a] for a in used)),
            adaptive=int(record['adapt_turn']),any_constant=int(any(record[a] for a in CONSTANT)),
            four=int(any(record[a] for a in ACTIONS[:4])),oracle=int(any(record.values())),
            winners='|'.join(a for a in ACTIONS if record[a])))
    val=[r for r in comparison if r['split']=='validation']
    report['policy']={k:dict(ok=sum(r[k] for r in val),added=sum(r[k] and not r['fixed_ok'] for r in val),
              lost=sum(r['fixed_ok'] and not r[k] for r in val))
              for k in ('fixed_ok','old_fixed','first_ok','previous_budget','adaptive','any_constant','four','oracle')}
    if (KG/'reobserved.csv').exists():
        replay=mapping(read(KG/'reobserved.csv'))
        assert replay.keys()==evidence.keys()
        report['archived_plan_control']={k:sum(x[k]==evidence[key(x)][k] for x in replay.values())
                                          for k in ('reason','success')}
        report['archived_plan_control'].update({k:sum(x[k]==indexed[key(x)][k] for x in replay.values())
                                                  for k in ('cmd_sha','qsha')})
    save(OUT/'audit.json',report)
    write(OUT/'choices.csv',rows)
    write(OUT/'matrix.csv',matrix)
    write(OUT/'comparison.csv',comparison)
    pilot=read(OUT/'pilot.csv')
    for x in pilot:
        y=indexed[key(x)]
        x.update(observation=y['success'],verdict=y['reason'])
    write(OUT/'pilot.csv',pilot)
    print(report['policy'])

if __name__=='__main__':
    if sys.argv[1:]==['lock']: lock()
    elif len(sys.argv)>1: motion(Path(sys.argv[1]))
    else: score()
