"""Extra stationary camera rigs. Pose is calibrated, no world labels or movement authority."""
from contextlib import contextmanager
from time import perf_counter
import numpy as np
from phase10_aff_views import view, cam, VETO
from phase09_pitch_xbounds import trusted

# Extra cameras at the same height and orientation. The table is not guaranteed in FOV.
OFFSETS = ((.27,-.13),(.27,.13),(.15,-.265),(.15,.265))


@contextmanager
def fixed(t,dx,dy):
    original=t.m.cam_pos[t.top].copy()
    try:
        t.m.cam_pos[t.top,0]+=dx
        with view.shift(t,dy):
            yield
    finally:
        t.m.cam_pos[t.top]=original
        t.mj.mj_forward(t.m,t.d)


def observe(t,r,seed,index,frame):
    dx,dy=OFFSETS[index]
    packet,(b,status)=view.observe(t,r,seed,frame)
    depth,c=packet[0]['top']
    if (not np.isfinite(depth).all() or np.linalg.norm(c.origin-[.13+dx,dy,.87])>=.001 or
            abs(c.fovy-48)>=1e-5 or abs(c.rotation[2,2]-1)>=1e-6):
        b,status=None,'calibration'
    cloud,hidden=view.points(packet)
    return packet,(b,status),cloud,hidden,0.


def inspect(t,r,model,seed,index,initial,arrays):
    dx,dy=OFFSETS[index]
    start=perf_counter()
    with fixed(t,dx,dy):
        pkt,(b,status),cloud,hidden,_=observe(t,r,seed,index,50+index)
        z,c=pkt[0]['top']
        r.update_scene(t.d,camera='top',scene_option=t.opts)
        arrays[f'side_rgb{index}']=r.render().copy()
        arrays[f'side_cal{index}']=np.r_[c.origin,c.rotation.ravel(),c.fovy]
        arrays[f'side_depth{index}']=z
        arrays[f'side_ref{index}']=pkt[1]['top']
        xy=None
        reason='bin_'+status
        if initial in VETO:
            reason='bin_'+initial
        elif b is not None and trusted(b):
            obj,items,code=cam.servo.initial(t,r,model,seed,'block')
            reason='target_'+code
            if obj is not None and len(items)==2 and any(o.class_name==b.name for o in items):
                xy=obj.item.position.copy()
                reason='ok'
        elif status=='clear':
            reason='untrusted'
    return dict(index=index,dx=dx,dy=dy,reason=reason,hidden=hidden,points=len(cloud),status=status,
                target=xy,bin_xy=b.center if b else None,bin_class=b.name if b else None,
                ms=(perf_counter()-start)*1000)
