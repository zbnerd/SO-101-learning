"""Generate a fixed factorial on the table. Render labels in a separate, motionless scorer."""
from pathlib import Path
import sys
from itertools import product
import numpy as np

from phase109_twinalloc import ROOT,OUT,prior
from phase109_observations import old
from phase09_range_layout import reject
from unittest.mock import patch

ANCHORS = (6073048,6073112,6071010,6073062,6101012,6101042,6101072,6071000,6091016,
           6121000,6121002,6121004)
GAPS = (30,45,75,120)
AXES = dict(east=(1,0),west=(-1,0),north=(0,1),south=(0,-1))


def design():
    rows = []
    for seed in ANCHORS:
        with patch.dict(old.START,both=seed):
            scene = old.layout('both',seed)
        xy = np.array(scene.cube[:2])
        assert scene.cube[2]==0. and scene.shape=='round_bin'
        for gap,axis in product(GAPS,AXES):
            point = xy+np.array(AXES[axis])*gap/1000.
            reason = reject(point,np.array(scene.dest[:2]),scene.shape)
            if not reason and np.linalg.norm(point)<.172:
                reason = 'near_base'
            rows.append(dict(id=f'{seed}-{axis}-{gap}',**prior.fixture(seed),axis=axis,
                distance=gap,gap=gap-28,x=float(point[0]),y=float(point[1]),excluded=reason))
    return rows


def score(args,rows):
    from phase09_gates_probe import layout,cam,ortho,hide_robot
    t,r,_,_ = args
    result=[]
    for row in rows:
        scene=layout(row)
        t.configure(row['seed'],False)
        t.place([*scene.props(cam.scene.prop),cam.scene.prop('second_block',[row['x'],row['y']],0)])
        before=t.d.qpos.copy()
        visible=ortho(t,r)
        with hide_robot(t):
            clear=ortho(t,r)
        rec=dict(id=row['id'],seed=row['seed'],distance=row['distance'],axis=row['axis'])
        for name in ('block','second_block'):
            idx=t.geoms[name]
            assert np.allclose(t.m.geom_size[idx],.014)
            mask=np.isin(clear,idx)
            seen=np.isin(visible,idx)
            assert mask.any() and not np.any(seen & ~mask)
            rec.update({name+'_px':int(seen.sum()),name+'_clear':int(mask.sum()),
                        name+'_hidden':1-float(seen.sum()/mask.sum())})
        assert t.d.time==0 and np.array_equal(t.d.qpos,before)
        result.append(rec)
    return result


if __name__=='__main__':
    grid=design()
    retained=[row for row in grid if not row['excluded']]
    prior.write(OUT/'grid.csv',grid)
    prior.save(OUT/'pairs.json',retained)
    print('grid',len(grid),'retained',len(retained),flush=True)
    z,_,_=prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        prior.write(OUT/'visibility.csv',score(args,retained))
