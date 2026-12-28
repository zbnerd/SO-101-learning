"""A second fixed ring, aimed into the workspace. Keep the validated two-view rule."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import phase109_shade as inner


# Wider baseline for the wrist shadow. Aim at the work area rather than cropping out the bin.
OUTER=tuple((x,y) for x in (.13,.35,-.09,.48) for y in (.34,-.34))


def axes(xy):
    if xy in INNER:
        return np.eye(3)
    axis=np.r_[np.asarray(xy)-[.13,0],.87]
    axis/=np.linalg.norm(axis)
    right=np.cross([0.,1.,0.],axis)
    right/=np.linalg.norm(right)
    return np.column_stack((right,np.cross(axis,right),axis))


INNER=inner.STATIONS


def calibrated(packet,xy):
    data,refs=packet
    z,c=data['top']
    want=axes(xy)
    if (np.linalg.norm(c.rotation-want)>1e-6 or
            np.linalg.norm(c.origin-np.r_[xy,.87])>=.001 or abs(c.fovy-48)>=1e-5):
        return False
    return (np.isfinite(c.origin).all() and np.isfinite(c.rotation).all() and np.isfinite(c.fovy)
            and all(data[k][0].shape==refs[k].shape==tuple(data[k][1].shape)
                    and np.isfinite(data[k][0]).all() and np.isfinite(refs[k]).all()
                    and (data[k][0]>0).all() and (refs[k]>0).all() for k in ('top','front')))


@contextmanager
def station(t,xy):
    rigs=(t,t.background)
    prior=[(a.m.cam_pos[a.top].copy(),a.m.cam_quat[a.top].copy()) for a in rigs]
    try:
        q=np.roll(Rotation.from_matrix(axes(xy)).as_quat(),1)
        for a in rigs:
            a.m.cam_pos[a.top,:2]=xy
            a.m.cam_quat[a.top]=q
        t.mj.mj_forward(t.m,t.d)
        yield
    finally:
        for a,(p,q) in zip(rigs,prior):
            a.m.cam_pos[a.top]=p
            a.m.cam_quat[a.top]=q
        t.mj.mj_forward(t.m,t.d)


class Wide(inner.Shade):
    def confirm_views(self,*args):
        with patch.multiple(inner,station=station,calibrated=calibrated,STATIONS=INNER+OUTER):
            return super().confirm_views(*args)
