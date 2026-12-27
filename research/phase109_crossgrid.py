"""Depth-only exclusion of cells that could contain a registered 28 mm cube on the table."""
from copy import copy
import numpy as np
from phase09_instances import Camera

STEP = .004
HALF = STEP/np.sqrt(2)
EDGE = .028
PAD = .002
# Cover the table with a 20 mm boundary margin, including extreme valid centre cells.
xy = np.mgrid[-73:134,-97:98].reshape(2,-1).T*STEP
GRID = xy[np.linalg.norm(xy,axis=1)>=.172-HALF]
VIEWS = (180,90,270,135,225,45,315)


def pose(angle):
    a = np.deg2rad(angle)
    right = np.array([-np.sin(a),np.cos(a),0.])
    v = np.array([.57*np.cos(a),.57*np.sin(a),1.20])
    z = v/np.linalg.norm(v)
    return np.array([.120,0.,0.])+v,np.column_stack((right,np.cross(z,right),z))


def capture(t,r,seed,angle):
    # A separately calibrated fixed sensor. Only the renderer sees simulator state.
    origin,R = pose(angle)
    d,j = copy(t.d),t.top
    d.cam_xpos[j],d.cam_xmat[j] = origin,R.ravel()
    r.enable_depth_rendering()
    try:
        r.update_scene(d,camera='top',scene_option=t.opts)
        depth = r.render().copy()
    finally:
        r.disable_depth_rendering()
    camera = Camera(origin,R,float(t.m.cam_fovy[j]),depth.shape)
    rng = np.random.default_rng([seed,0,angle,619])
    return depth+rng.normal(0,.00015,depth.shape),camera


def candidates(center):
    # The centre of a second legal cube cannot overlap the measured registered bin.
    # 110 mm plus cell radius and 4 mm uncertainty is less than 105+14 mm.
    if np.shape(center)!=(2,) or not np.isfinite(center).all():
        raise ValueError('invalid_bin')
    return GRID[np.linalg.norm(GRID-center,axis=1)>.110]


def residual(cells,sensor):
    """Remove a cell only if an actual pixel ray traverses the common interior of every cube in it."""
    depth,cam = sensor
    h,w = cam.shape
    if (depth.shape!=(h,w) or not np.isfinite(depth).all() or np.any(depth<=0)
            or not np.isfinite(cam.origin).all() or not np.isfinite(cam.rotation).all()
            or not np.allclose(cam.rotation.T@cam.rotation,np.eye(3),atol=1e-6)
            or not 0<cam.fovy<180 or cam.origin[2]<=.028):
        raise ValueError('invalid_depth')
    f = .5*h/np.tan(np.deg2rad(cam.fovy/2))
    remaining = cells
    for height in (.014,.024,.005):
        if not len(remaining):
            break
        # After the centre ray pass, test adjacent rays as well for silhouette boundaries.
        offsets = [(0,0)] if height==.014 else [(u,v) for u in range(-2,3) for v in range(-2,3)]
        relative = np.column_stack((remaining-cam.origin[:2],np.full(len(remaining),height-cam.origin[2])))
        local = relative@cam.rotation
        u,v = np.rint(local[:,:2]*[-f,f]/np.minimum(local[:,2:3],-1e-6)
                      +[(w-1)/2,(h-1)/2]).astype(int).T
        free = np.zeros(len(remaining),dtype=bool)
        for du,dv in offsets:
            x,y = u+du,v+dv
            ids = np.flatnonzero(~free & (local[:,2]<0) & (x>=0) & (x<w) & (y>=0) & (y<h))
            if not len(ids):
                continue
            rays = cam.rays(np.column_stack((x[ids],y[ids])))
            t = (height-cam.origin[2])/np.minimum(rays[:,2],-1e-9)
            delta = rays[:,:2]*t[:,None]-relative[ids,:2]
            inside = (delta**2).sum(axis=1)<(.014-HALF)**2
            free[ids] |= inside & (t+PAD<depth[y[ids],x[ids]]) & (rays[:,2]<0)
        remaining = remaining[~free]
    return remaining


def bound(cells):
    # An enclosing rectangle diagonal is an upper bound, including both half-cells.
    if not len(cells):
        return dict(cells=0,status='no_support')
    upper = np.linalg.norm(np.ptp(cells,axis=0)+STEP)
    return dict(cells=len(cells),upper_mm=1000*upper,
                status='continue_checks' if upper<EDGE else 'unseen_space')


def initial(packet,center):
    cells = candidates(center)
    for name in ('top','front'):
        cells = residual(cells,packet[0][name])
    return cells
