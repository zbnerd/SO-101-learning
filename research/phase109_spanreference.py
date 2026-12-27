"""Audit reference rays in the fixed HOME state, independently of all task outcomes."""
from pathlib import Path
import json
import sys
import numpy as np
from phase109_spanalloc import prior,ROOT,OUT,TWIN
from phase109_spanscreen import screen
from phase109_spanrays import blocked_pixels
from phase109_spanblind import cases,sample


def audit(args):
    from phase09_gates_probe import cam,layout
    from phase09_gates_control import view
    t,r,_,_ = args
    doubles = []
    for item in cases():
        with screen(t,item['width'],item['background']=='fixed'):
            info,packet = sample(args,item)
            row = dict(id=item['id'],blocked=blocked_pixels(packet),diameter_mm=info['diameter_mm'])
            if len(doubles)<5:
                print(row,flush=True)
            doubles.append(row)
    prior.write(OUT/'obstruction.csv',doubles)
    singles = []
    items = [prior.fixture(int(x['seed'])) for x in prior.read(TWIN/'paired.csv')]
    items += [v for source in json.loads((OUT/'fixtures.json').read_bytes()).values() for v in source]
    for item in items:
        seed = item['seed']
        scene = layout(item)
        for w in (0,30):
            with screen(t,w,True):
                t.configure(seed,False)
                t.place(scene.props(cam.scene.prop))
                state = t.d.qpos.copy()
                packet,_ = view.observe(t,r,seed,0)
                n = blocked_pixels(packet)
                singles.append(dict(seed=seed,width=w,blocked=n))
                assert np.array_equal(t.d.qpos,state) and t.d.time==0
    prior.write(OUT/'reference.csv',singles)


if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        audit(args)
