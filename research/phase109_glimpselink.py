"""Reconstruct the first identity conflict using the recorded view and an isolated depth capture."""
from pathlib import Path
import sys
import numpy as np
from phase109_glimpsealloc import ROI,OUT,ROOT,read,write,init,local_rig,fixture
from phase109_glimpsefront import outside,witness,extent


def conflict(args):
    from phase09_gates_probe import layout,cam
    from phase09_compare import stamp
    from phase09_gates_control import view
    t,r,_,_ = args
    logs = read(OUT/'glimpseold/sensing.csv')
    rows = []
    for trial in read(OUT/'glimpseold/trials.csv'):
        if trial['reason']!='identity_conflict':
            continue
        seed = int(trial['seed'])
        trace = [x for x in logs if x['original']==trial['original']]
        last = [x for x in trace if x['kind']=='evidence'][-1]
        pre, = [x for x in trace if x['kind']=='glimpse']
        prior, = [x for x in trace if x['kind']=='first']
        assert pre['shift']=='0.0' and last['frame']=='2' and int(last['tick'])>0
        scene = layout(fixture(seed))
        t.configure(seed,False)
        t.place(scene.props(cam.scene.prop))
        assert stamp(t,scene.shape)==trial['initial']
        packet,_ = view.observe(t,r,seed,0)
        center = np.array([float(prior['center_x']),float(prior['center_y'])])
        front,top = outside(packet,center)
        assert [len(front),len(top)]==[int(pre['front_n']),int(pre['top_n'])]
        xy = witness(front,top)
        candidate = np.array([float(last['cube_x']),float(last['cube_y'])])
        rows.append(dict(seed=seed,shift=last['shift'],tick=last['tick'],front_x=xy[0],front_y=xy[1],
                         cube_x=candidate[0],cube_y=candidate[1],gap_mm=1000*np.linalg.norm(xy-candidate),
                         front_mm=1000*extent(front,candidate),top_mm=1000*extent(top,candidate)))
    return rows


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        write(OUT/'identity.csv',conflict(args))
