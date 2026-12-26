"""Offline counterfactual on unchanged HOME readings, never installed on the task controller."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import pdist
from phase109_twinalloc import prior,OUT,ROOT
from phase109_glimpsefront import outside


def evaluate(args,items):
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view
    t,r,_,_ = args
    rows = []
    for item in items:
        seed = item['seed']
        scene = layout(item)
        t.configure(seed,False)
        t.place(scene.props(cam.scene.prop))
        state = t.d.qpos.copy()
        first = prior.stationary(t,r,seed)
        row = dict(seed=seed,scene=item['scene'],certified=first['certified'],
                   camera=first['selected'],status=first['status'])
        if first['certified']:
            data = view.acquire(t,r,seed,0,view.SETS['TSS'])
            packet = data[first['selected']][0]
            front,top = outside(packet,np.array([first['x'],first['y']]))
            diameter = pdist(np.vstack((front,top))[:,:2]).max(initial=0.)*1000
            row.update(diameter_mm=diameter,veto=int(diameter>48),front_n=len(front),top_n=len(top))
        assert np.array_equal(state,t.d.qpos) and t.d.time==0.
        rows.append(row)
    return rows


if __name__=='__main__':
    from phase109_twinscore import groups
    cases = [prior.fixture(int(seed)) for seed in sorted(groups())]
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        prior.write(OUT/'before.csv',evaluate(args,cases))
