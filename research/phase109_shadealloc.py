"""Predeclare old diagnostic cohorts and untouched paired draws for the occlusion repair."""
import json
from hashlib import sha256
from pathlib import Path
import sys

from phase109_collect import init,local_rig,ROOT
from phase109_recovery_score import read,save,write
from phase109_sim import batch,initial,FINAL

OUT=ROOT/'results/phase10-shade-v1'
GAP=ROOT/'results/phase10-clearance-v1'
EYE=ROOT/'results/phase10-observation-audit-v1'
OLD=('shaderepair','shadekeepa','shadekeepb','shadekeepc')
FRESH=('shadebase','shadefresh')


def assignments(t):
    items,draws=batch(t,6251000,30)
    groups={'repair':[],'kept':[],'fresh':[]}
    olds=read(GAP/'paired.csv')
    fails=read(EYE/'failures.csv')
    for r in olds:
        group='repair' if r['seed'] in {f['seed'] for f in fails} else 'kept' if r['candidate_recovered']=='1' else None
        if not group:
            continue
        a=initial(t,int(r['seed']))
        assert a['accepted'] and a['scene']==r['scene'] and a['initial']==r['initial']
        groups[group].append(dict(seed=a['seed'],group='both',split='diagnostic',scene=a['scene'],initial=a['initial']))
    for x in items:
        a,=[r for r in draws if r['seed']==x['seed'] and r['accepted']]
        groups['fresh'].append(dict(**x,initial=a['initial']))
    assert list(map(len,groups.values()))==[23,37,30]
    assert not ({x['scene'] for x in groups['fresh']} & {x['scene'] for x in olds})
    for k in ('scene','seed'):
        assert len({x[k] for g in groups.values() for x in g})==90
    assert not any(x['seed'] in FINAL for g in groups.values() for x in g)
    return groups,draws


def plans(groups):
    for i,j in enumerate(OLD):
        yield j,groups['repair'] if i==0 else groups['kept'][i-1::3]
    for j in FRESH:
        yield j,groups['fresh']


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    z,_,_=init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,_,_,_):
        groups,draws=assignments(t)
        m=t.m
        sig=sha256(m.geom_bodyid.tobytes()).hexdigest()
        assert sig=='5d8aa4d37dc93b10e4487484a59f7cdb8545ec61ce227040446a939266724c3d'
        save(OUT/'mapping.json',dict(sha=sig,bodies={str(k):m.body(k).name for k in set(m.geom_bodyid.tolist())}))
    write(OUT/'draws.csv',draws)
    save(OUT/'groups.json',groups)
    save(OUT/"shadetrial.json",dict(job="shadetrial",items=groups["repair"]))
    for job,items in plans(groups):
        save(OUT/(job+'.json'),dict(job=job,items=items))
    print(len(draws),list(map(len,groups.values())))
