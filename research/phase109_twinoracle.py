"""Stationary oracle only. Can the sensor refute a singleton despite 10 mm XY error?"""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.spatial.distance import pdist
from phase109_twinalloc import prior,ROOT,OUT
from phase109_glimpsefront import outside,extent


def run(args,cases):
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view
    t,r,_,_ = args
    data = []
    for case in cases:
        scene = layout(case)
        seed = case['seed']
        t.configure(seed,False)
        xy = [case['x'],case['y']]
        t.place([*scene.props(cam.scene.prop),cam.scene.prop('second_block',xy,0)])
        initial = t.d.qpos.copy()
        sensed = prior.stationary(t,r,seed)
        row = dict(id=case['id'],seed=seed,status=sensed['status'],certified=sensed['certified'],
                   camera=sensed['selected'])
        if sensed['certified']:
            center = np.array([sensed['x'],sensed['y']])
            packets = view.acquire(t,r,seed,0,view.SETS['TSS'])
            pts = {k:outside(v[0],center) for k,v in packets.items()}
            front,top = pts[row['camera']]
            all_points = np.concatenate([p for packet in pts.values() for p in packet])
            for name,p in (('front',front),('top',top),('both',np.vstack((front,top))),
                           ('all',all_points)):
                offsets = [extent(p,truth)*1000 for truth in (scene.cube[:2],xy)]
                # Any selected centre within 10 mm of either true centre has at least
                # min(offsets)-10 mm residual by the reverse triangle inequality.
                diameter = float(pdist(p[:,:2]).max(initial=0.)*1000)
                row.update({name+'_diameter':diameter,name+'_unconditional':int(diameter>48),
                            name+'_a':offsets[0],name+'_b':offsets[1],
                            name+'_robust':int(min(offsets)>34)})
        assert t.d.time==0 and np.array_equal(initial,t.d.qpos)
        data.append(row)
    return data


if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    cases = json.loads((OUT/'pairs.json').read_bytes())
    with prior.local_rig(z,False) as args:
        prior.write(OUT/'oracle.csv',run(args,cases))
