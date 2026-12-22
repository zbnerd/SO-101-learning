"""Calibrated sensor bounds for the closed single-bin fixture. No scene metadata or execution."""
import numpy as np
from scipy.ndimage import distance_transform_edt

CELL = .008
SHAPE = (84, 106, 8)
GRID = np.indices(SHAPE).reshape(3,-1).T*CELL + [-.244,-.420,.004]


def support(clouds):
    """Unknown bin class. Union over feasible shape/yaw intervals, never a best-fit box."""
    xy = []
    for cloud in clouds:
        if not np.isfinite(cloud).all() or np.any(cloud[:,2]>.055):
            raise ValueError('unknown_height')
        rim=cloud[(cloud[:,2]>.043)&(cloud[:,2]<.055),:2]
        if len(rim)<30:
            raise ValueError('rim_unknown')
        xy.append(rim)
    theta=np.arange(64)*np.pi/32
    axes=np.array([np.cos(theta),np.sin(theta)])
    dot=np.vstack(xy)@axes
    low,high=dot.min(0),dot.max(0)
    # Registered radii and a Lipschitz upper bound on support within a yaw cell.
    yaw=np.arange(-.115,.12,.01)
    a=theta[None,:]-yaw[:,None]
    half=np.vstack([np.full(len(theta),.105),
                    .104*abs(np.cos(a))+.091*abs(np.sin(a))+.005*np.hypot(.104,.091)])
    feasible=((high-low)<=2*(half+.004)).all(1)
    if not feasible.any():
        raise ValueError('extent_mismatch')
    return axes,low+2*half[feasible].max(0)+.004


def rays(packet):
    """Project voxel centres. Empty-arm returns occlude rays and are not external obstacles."""
    depth,cal=packet[0]['top']
    reference=packet[1]['top']
    h,w=depth.shape
    x,y,z=((GRID-cal.origin)@cal.rotation).T
    f=.5*h/np.tan(np.deg2rad(cal.fovy*.5))
    j=np.rint((w-1)*.5-f*x/z).astype(int)
    i=np.rint((h-1)*.5+f*y/z).astype(int)
    valid=(z<0)&(j>=0)&(j<w)&(i>=0)&(i<h)
    j,i=np.clip(j,0,w-1),np.clip(i,0,h-1)
    d,b=depth[i,j],reference[i,j]
    valid&=np.isfinite(d)&np.isfinite(b)&(d>0)&(b>0)
    signed=np.minimum(d,b)+z
    external=valid&(b-d>.002)
    hit=external&(abs(signed)<=CELL*.65)
    free=valid&(signed>CELL)
    return hit,free,external,signed


def grids(readings):
    """Measurement maps only. -1 unknown, 0 observed free, +1 surface. Never authorize."""
    hits,free,external,signed=[np.stack(x) for x in zip(*readings)]
    h=hits.sum(0)
    f=free.sum(0)
    prob=1/(1+np.exp(-1.5*h+.75*f))
    ts_weight=external&(signed>=-2*CELL)
    tsdf=(np.clip(signed/(2*CELL),-1,1)*ts_weight).sum(0)/ts_weight.sum(0).clip(min=1)
    def encode(occupied,clear):
        return np.where(occupied,1,np.where(clear&~(h>0),0,-1)).astype('i1').reshape(SHAPE)
    voxel=encode(h>0,f>0)
    probabilistic=encode((h>0)&(prob>.65),(f>0)&(prob<.35))
    surface=encode(ts_weight.any(0)&(abs(tsdf)<=.325)&(h>0),f>0)
    history=encode(h>=2,f>=2)
    distance=distance_transform_edt(surface==0)*CELL
    return dict(voxel=voxel,probabilistic=probabilistic,surface=surface,history=history,
                esdf=distance.astype('f'),tsdf=tsdf.reshape(SHAPE).astype('f'),
                weight=ts_weight.sum(0).reshape(SHAPE).astype('u1'),prob=prob.reshape(SHAPE).astype('f'))


def footprint(envelope):
    axes,bound=envelope
    xy=GRID[::SHAPE[2],:2]
    # Conservative bin exclusion prism, including its interior, not a physical wall mesh.
    return ((xy@axes<=bound).all(1)[:,None]&(GRID[:SHAPE[2],2]<=.050)).reshape(SHAPE)


def score(mask,truth):
    occ=mask==1
    return dict(iou=np.sum(occ&truth)/max(1,np.sum(occ|truth)),recall=np.sum(occ&truth)/max(1,truth.sum()),
                false_free=np.sum((mask==0)&truth)/max(1,truth.sum()),unknown=np.mean(mask<0),
                occupied=int(occ.sum()),teacher=int(truth.sum()),over=int(np.sum(occ&~truth)),
                under=int(np.sum(~occ&truth)))
