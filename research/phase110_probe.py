"""Reproduce the distance API discrepancy on a training placement only."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path

import numpy as np

from phase110_data import OUT, ROOT, PAN, init, initial, local_rig, teacher, write


def run(folder):
    seed = 6501000
    z,_,_ = init(folder/'compare',ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,_,_,_):
        assert initial(t,seed)['accepted']
        m,mj,d = t.m,t.mj,copy(t.d)
        gaps,contacts = teacher(t)
        box, = np.flatnonzero((m.geom_bodyid==m.body('shoulder').id)&(m.geom_contype!=0)&
                               np.all(np.isclose(m.geom_size,[.038,.025,.020]),axis=1))
        walls = t.geoms['round_bin'][1:]
        rows = []
        for i,q in enumerate(np.linspace(-1.8,1.8,121)):
            d.qpos[t.qa[0]] = q
            mj.mj_forward(m,d)
            api = 1000*min(mj.mj_geomDistance(m,d,box,w,1,None) for w in walls)
            hit = any(box in pair and (pair[0] in walls or pair[1] in walls) for pair in d.contact.geom)
            assert np.isclose(PAN[2*i],q) and hit==contacts[2*i] and hit==(gaps[2*i]==0)
            rows.append(dict(seed=seed,pan_rad=q,contact=int(hit),api_mm=api,box_gap_mm=gaps[2*i]))
        write(OUT/'probe.csv',rows)
        print('contacts, nonpositive API, disagreements',sum(v['contact'] for v in rows),
              sum(v['api_mm']<=0 for v in rows),sum((v['api_mm']<=0)!=v['contact'] for v in rows))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('folder',type=Path)
    run(parser.parse_args().folder.resolve())
