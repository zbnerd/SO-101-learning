"""Both-random mixed fixtures. Sensor inference and scoring run in separate processes."""
from pathlib import Path
import json
import shutil
from unittest.mock import patch

import numpy as np

from phase109_collect import ROOT, digest, init, local_rig
from phase109_recovery_score import read, save, write
from phase109_sim import FINAL
from phase110_data import OUT as MODELS

OUT = ROOT/'results/phase10-both-v1'
START = 6911000
N = 30


def open_rig(folder,detector):
    hashes = json.loads((ROOT/'results/phase10-shade-v1/shadebase/mounts.json').read_bytes())['region']
    assert digest(detector)==hashes['depth.joblib']
    for name in ('locations.csv','regions.json'):
        assert digest(ROOT/'results/phase09-multi-v1'/name)==hashes[name]
    z,_,_ = init(folder,ROOT/'.venv/so101-assets',detector)
    shutil.copyfile(ROOT/'results/phase10-posture-v1/protocol.json',folder/'posture.json')
    return z


def probe(t,seed):
    from phase09_gates_probe import cam,old,fingerprint
    from phase09_compare import stamp
    from phase09_multi_reach import robot_ids
    assert seed not in FINAL
    with patch.dict(old.START,both=seed):
        scene = old.layout('both',seed)
    t.configure(seed,False)
    t.place(scene.props(cam.scene.prop))
    m,d = t.m,t.d
    sha = stamp(t,scene.shape)
    t.mj.mj_forward(m,d)
    groups = dict(robot=set(robot_ids(m)),cube=set(t.geoms['block']),bin=set(t.geoms[scene.shape]))
    assert all(groups.values()) and d.time==0 and stamp(t,scene.shape)==sha
    numbers = {}
    for a,b in (('robot','bin'),('robot','cube'),('cube','bin')):
        numbers[a+'_'+b] = sum(1 for u,v in d.contact.geom
                                if (u in groups[a] and v in groups[b]) or
                                   (v in groups[a] and u in groups[b]))
    return dict(seed=seed,shape=scene.shape,scene=fingerprint(scene),initial=sha,draws=scene.attempts,
                cube_x=scene.cube[0],cube_y=scene.cube[1],dest_x=scene.dest[0],dest_y=scene.dest[1],
                **numbers,accepted=int(not any(numbers.values())),commands=0)


def allocate(t):
    seen = {k:set() for k in ('seed','scene','initial')}
    for path in [*MODELS.glob('*_draws.csv'),ROOT/'results/phase10-shade-v1/paired.csv',
                 ROOT/'results/phase10-clearance-v1/paired.csv',ROOT/'results/phase09-range-v1/trials.csv']:
        for r in read(path):
            for k in seen:
                if k in r:
                    seen[k].add(str(r[k]))
    items,draws = [],[]
    for slot in range(N):
        for retry in range(20):
            seed = START+slot+100*retry
            row = probe(t,seed)
            for k in seen:
                assert str(row[k]) not in seen[k]
                seen[k].add(str(row[k]))
            draws.append(dict(slot=slot,retry=retry,**row))
            if row['accepted']:
                items.append(dict(seed=seed,group='both',scene=row['scene'],initial=row['initial'],split='diagnostic'))
                break
        else:
            raise RuntimeError('contact resampling exhausted')
    valid = [x for x in draws if x['accepted']]
    assert sum(x['shape']=='round_bin' for x in valid)==N//2
    for role in ('cube','dest'):
        assert len({(x[role+'_x'],x[role+'_y']) for x in valid})==N
    return items,draws


if __name__=='__main__':
    import sys
    path = Path(sys.argv[1]).resolve()
    OUT.mkdir(exist_ok=True,parents=True)
    z = open_rig(path/'allocation',path/'weights/depth.joblib')
    with local_rig(z,True) as (t,_,_,_):
        items,draws = allocate(t)
    write(OUT/'draws.csv',draws)
    save(OUT/'fixtures.json',dict(items=items))
    print('valid',len(items),'draws',len(draws))
