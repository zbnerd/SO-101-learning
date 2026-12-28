"""Non-actuating regression of the 120 old placements and the new simulation defaults."""
import sys
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from phase109_collect import ROOT,init,local_rig
from phase109_recovery_score import save,write
from phase109_pairset import read
import phase109_sim as sim

OUT=ROOT/'results/phase10-observation-audit-v1'
GAP=ROOT/'results/phase10-clearance-v1'


def default_check():
    import phase109_gaprun as run
    from phase109_firstgate import check
    b=SimpleNamespace(name='round_bin',center=np.array([.18,.18]),outer=np.full(2,.209),
                      height=.048,coverage=1.,count=100,confidence=1.,status='clear',
                      uncertainty=.004,floor=.004,yaw=0.)
    result=[]
    def inspect(jobs):
        for sigma in (.004,.006):
            b.uncertainty=sigma
            result.append(check(b,0.)['required_mm'])
        return []
    with patch.object(run,'span_worker',inspect):
        sim.worker([])
    b.uncertainty=.004
    restored=check(b,0.)['required_mm']
    assert result==[122.,124.] and restored==131.
    return dict(nominal_mm=result[0],sigma6_mm=result[1],legacy_mm=restored)


def verify(t):
    rows=read(GAP/'paired.csv')
    log=[]
    for part,base in (('dev',6231000),('test',6232000)):
        group=[r for r in rows if r['part']==part]
        items,draws=sim.generate(t,[int(r['seed']) for r in group],range(base,base+1000,2))
        first=[r for r in draws if r['attempt']==1]
        for r,orig in zip(first,group,strict=True):
            assert r['scene']==orig['scene'] and r['initial']==orig['initial']
            assert r['robot_bin']==int(orig['initial_contacts'])
        assert len(items)==60
        for item in items:
            state=sim.initial(t,item['seed'])
            assert state['contacts']==0 and state['scene']==item['scene']
        log.extend(dict(part=part,**r) for r in draws)
    assert len({r['scene'] for r in log})==len(log)==len({r['seed'] for r in log})
    return log


if __name__=='__main__':
    work=Path(sys.argv[1]).resolve()
    OUT.mkdir(exist_ok=True)
    z,_,_=init(work,ROOT/'.venv/so101-assets')
    shutil.copyfile(ROOT/'results/phase10-posture-v1/protocol.json',work/'posture.json')
    with local_rig(z,False) as (t,_,_,_):
        log=verify(t)
        cfg=default_check()
    write(OUT/'draws.csv',log)
    save(OUT/'generator.json',dict(**cfg,attempts=len(log),verified=120,commands=0,
          inspected='original 60 + 6211',reserved=[sim.FINAL.start,sim.FINAL.stop],stop_exclusive=True,
          generated_final=0,spares=[6231000,6232000],training=False))
    print(len(log),cfg)
