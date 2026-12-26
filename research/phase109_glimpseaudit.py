"""Independent post-hoc robot occlusion and exact-centre HOME feasibility checks."""
from pathlib import Path
import sys
import numpy as np
from phase109_glimpsealloc import ROI,OUT,ROOT,init,local_rig,read,write,fixture
from phase109_firstgate import evaluate


def inspect(args):
    from phase09_gates_probe import layout,cam,frame_truth
    from phase09_compare import stamp
    from phase09_gates_control import view
    from phase09_carry_bin import cloud
    t,r,_,_ = args
    records = []
    logs = read(ROI/'roinew/sensing.csv')
    for row in read(ROI/'roinew/trials.csv'):
        if row['stop']=='COMPLETE':
            continue
        sample = [x for x in logs if x['original']==row['original'] and x['kind']=='target']
        shift = float(sample[0]['shift']) if sample and row['reason'].startswith('target_') else 0.
        seed = int(row['seed'])
        scene = layout(fixture(seed))
        t.configure(seed,False)
        t.place(scene.props(cam.scene.prop))
        assert stamp(t,scene.shape)==row['initial']
        with view.shift(t,shift):
            data,refs = t.snapshot(r,seed,2)
            pts = cam.servo.policy.cloud((None,data['front'][0],None,refs['front'],data['front'][1]))
            xyz,_,fg = cloud((data,refs))
            ids,labels = frame_truth(t,r,scene)
            visible,uncovered,hidden = labels['block']
            robot = (ids>=0)&(t.m.body_rootid[t.m.geom_bodyid[ids]]==t.m.body('base').id)
            body = t.d.body('block').xpos
            center = t.d.body(scene.shape).xpos[:2]
            assert np.allclose(center,[float(row['dest_x']),float(row['dest_y'])])
            extra = pts[np.linalg.norm(pts[:,:2]-center,axis=1)>.117]
            front = np.linalg.norm(pts[:,:2]-body[:2],axis=1)<=.023
            top = xyz[visible & fg]
            records.append(dict(seed=seed,reason=row['reason'],shift_mm=shift*1000,visible_px=visible.sum(),
                full_px=uncovered.sum(),robot_px=(robot & uncovered).sum(),hidden=hidden,
                remote_px=len(extra),remote_top=int((abs(extra[:,2]-.028)<.003).sum()),
                front_px=(front & (pts[:,2]>.003)).sum(),z_mm=1000*top[:,2].max() if len(top) else None,
                **evaluate(center,0.,117.,14.)))
        assert t.d.time==0 and stamp(t,scene.shape)==row['initial']
    return records


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        write(OUT/'audit.csv',inspect(args))
