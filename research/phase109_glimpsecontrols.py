"""Stationary negative controls for the front-depth request. No classifier or motion."""
from pathlib import Path
import sys
import numpy as np
from phase109_glimpsealloc import ROI,OUT,ROOT,init,local_rig,read,write,fixture
from phase109_glimpsefront import outside,witness,extent


def median(front,top):
    cap = front[abs(front[:,2]-.028)<.003]
    if len(cap)<5:
        return None
    xy = np.median(cap[:,:2],axis=0)
    for pts in (front,top):
        if len(pts) and (np.any(pts[:,2]>.032) or extent(pts,xy)>.024):
            return None
    return xy


def controls(args,estimate):
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view
    from phase09_gates_shadow import make_scene
    t,r,_,_ = args
    logs = read(ROI/'roinew/sensing.csv')
    rows = []
    for row in read(ROI/'roinew/trials.csv'):
        if not row['reason'].startswith('target_'):
            continue
        seed = int(row['seed'])
        scene = layout(fixture(seed))
        trace = [v for v in logs if v['original']==row['original']]
        shift = float(next(x['shift'] for x in trace if x['kind']=='target'))
        for case in ('present','absent','multiple','unknown','obstacle','occupied'):
            if case=='absent':
                t.configure(seed,False)
                t.place(scene.props(cam.scene.prop)[1:])
            else:
                make_scene(t,scene,seed,case)
            with view.shift(t,shift):
                packet,(b,status) = view.observe(t,r,seed,0)
                result = dict(seed=seed,case=case,shift=shift,bin=status,proposal=0,steps=0)
                if status=='clear':
                    front,top = outside(packet,b.center)
                    xy = estimate(front,top)
                    result.update(front=len(front),top=len(top),proposal=int(xy is not None))
                    if xy is not None:
                        result.update(front_mm=extent(front,xy)*1000,top_mm=extent(top,xy)*1000,
                                     xy_error_mm=np.linalg.norm(xy-scene.cube[:2])*1000)
            rows.append(result)
            assert t.d.time==0
    return rows


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        write(OUT/'median.csv',controls(args,median))
        write(OUT/'controls.csv',controls(args,witness))
