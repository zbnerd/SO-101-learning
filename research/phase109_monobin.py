"""Explore the four lost first observations, with matched background and no movement authority."""
from copy import copy
from pathlib import Path
import sys
import numpy as np
from phase109_monoalloc import OUT,ROOT,prior,singles
from phase109_crossgrid import Camera,initial,capture,residual,bound
from phase109_spanscreen import screen
from phase109_diameter import decision
from phase109_glimpsefront import outside
from phase109_firstgate import check

LOST=(6071014,6121014,6161010,6161022)


def poses():
    # Calibrated origins on cones around the nominal table centre, aimed at its plane.
    for height in (.56,.70,.87,1.05):
        for tilt in (0,15,30,45):
            for bearing in (range(0,360,45) if tilt else (270,)):
                a,v=np.deg2rad([bearing,tilt])
                axis=np.array([np.cos(a)*np.sin(v),np.sin(a)*np.sin(v),np.cos(v)])
                right=np.array([-np.sin(a),np.cos(a),0.])
                origin=np.array([.13,0.,0.])+height*axis/axis[2]
                yield height,tilt,bearing,origin,np.column_stack((right,np.cross(axis,right),axis))


def render(table,renderer,state,origin,R):
    d,j=copy(state),table.top
    d.cam_xpos[j],d.cam_xmat[j]=origin,R.ravel()
    renderer.enable_depth_rendering()
    try:
        renderer.update_scene(d,camera='top',scene_option=table.opts)
        return renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()


def inspect(args,item):
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view
    t,r,_,_=args
    seed=item['seed']
    scene=layout(item)
    t.configure(seed,False)
    t.place(scene.props(cam.scene.prop))
    before=t.d.qpos.copy()
    old=view.acquire(t,r,seed,0,view.SETS['TSS'])
    assert not view.fuse(old,view.SETS['TSS'])[0]
    packet=old['top'][0]
    aux=capture(t,r,seed,270)
    for i,(h,tilt,bearing,origin,R) in enumerate(poses()):
        depth=render(t,r,t.d,origin,R)
        blank=render(t.background,t.blank_renderer,t.background.blank,origin,R)
        calibration=Camera(origin,R,float(t.m.cam_fovy[t.top]),depth.shape)
        noisy=depth+np.random.default_rng([seed,300,0,91]).normal(0,.00015,depth.shape)
        frame=({'top':(noisy,calibration)},{'top':blank})
        b,why=view.bins.destination(frame)
        more=dict(old,extra=(frame,(b,why),*view.points(frame)))
        fused,info=view.fuse(more,(*view.SETS['TSS'],'extra'))
        row=dict(seed=seed,pose=i,height_mm=round(1000*h),tilt=tilt,bearing=bearing,bin=why,
                 rim=b.coverage if b else None,floor=b.count if b else None,
                 fusion=info['why'],status=info['why'],ready=0)
        if fused:
            est=fused[1][0]
            gate=check(est,0.)
            row.update(status=gate['status'],sigma_mm=1000*est.uncertainty)
            if row['status']=='continue_checks':
                if est.uncertainty>.004:
                    row['status']='sigma_limit'
                else:
                    row.update(decision(*outside(packet,est.center)))
                    if row['status']=='continue_checks':
                        row.update(bound(residual(initial(packet,est.center),aux)))
                        row['ready']=int(row['status']=='continue_checks')
            row['error_mm']=1000*np.linalg.norm(est.center-scene.dest[:2]) # scoring only
        assert t.d.time==0. and np.array_equal(before,t.d.qpos)
        yield row


if __name__=='__main__':
    z,_,_=prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args,screen(args[0],30,True):
        data=[x for item in singles() if item['seed'] in LOST for x in inspect(args,item)]
    prior.write(OUT/'bin.csv',data)
