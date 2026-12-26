"""Stationary, calibrated, additive depth scans at the existing free-space retry."""
from copy import copy
from dataclasses import replace
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from phase09_instances import Camera
import phase09_place_scan as scan

# Order fixed before evaluating either cohort. Angles in the +Y installation.
ANGLES = (90,0,180,270,45,135,315,225)
GRID = np.mgrid[-8:9,-8:9].reshape(2,-1).T*.005
LIMIT = .0045


def pose(angle,side):
    """Two mirrored banks of fixed virtual cameras. No tracking of simulator objects."""
    a = np.deg2rad(angle)*side
    right = np.array([-np.sin(a),np.cos(a),0.])
    v = np.array([.43*np.cos(a),.43*np.sin(a),.50])
    z = v/np.linalg.norm(v)
    return np.array([.140,.170*side,0.])+v,np.column_stack((right,np.cross(z,right),z))


def capture(t,r,seed,index,center):
    # Same calibration, sensor noise and ROI as phase09_sight.crop. Each auxiliary
    # camera has its own noise stream, separate from original camera ids 0..4.
    side = 1 if center[1]>=0 else -1
    d,j = copy(t.d),t.top
    result = []
    r.enable_depth_rendering()
    try:
        for k,angle in enumerate(ANGLES,5):
            origin,R = pose(angle,side)
            d.cam_xpos[j],d.cam_xmat[j] = origin,R.ravel()
            r.update_scene(d,camera='top',scene_option=t.opts)
            depth = r.render()
            y,x = np.indices(depth.shape)
            camera = Camera(origin,R,float(t.m.cam_fovy[j]),depth.shape)
            rays = camera.rays(np.c_[x.ravel(),y.ravel()])
            rng = np.random.default_rng([seed,index,k,261])
            pts = origin+rays*(depth.ravel()+rng.normal(0,.00015,depth.size))[:,None]
            near = np.linalg.norm(pts[:,:2]-center,axis=1)<.20
            result.append(pts[near & (pts[:,2]>0)&(pts[:,2]<.16)])
    finally:
        r.disable_depth_rendering()
    return result


def valid(info,prior):
    """All non-hole thresholds of the original round-bin scan must already pass."""
    fields = ('hole_mm','raised','coverage','delta_mm','ox','oy','x','y','floor','rim_z')
    return (prior.name=='round_bin' and all(np.isfinite(info.get(k,np.nan)) for k in fields)
            and info['coverage']>=.93 and info['delta_mm']<=4 and info['raised']<=1
            and np.max(abs(np.array([info['ox'],info['oy']])-prior.outer))<=.006)


def only_hole(info,prior):
    return valid(info,prior) and info['hole_mm']>4.5 and info['free']==0


def distances(clouds,prior,ref):
    """Independent check on an unchanged grid. Keep original edges and height bands."""
    b = replace(prior,center=np.array([ref['x'],ref['y']]),yaw=ref['yaw'],
                inner=np.array([ref['ox'],ref['oy']])-.008)
    p = np.vstack(clouds)
    inside = p[scan.edge(p,b)>.009]
    floor = inside[abs(inside[:,2]-prior.floor)<.0015]
    raised = (inside[:,2]>ref['floor']+.003)&(inside[:,2]<ref['rim_z']+.004)
    grid = GRID+b.center
    return cKDTree(floor[:,:2]).query(grid)[0],int(raised.sum()),len(floor)


def summary(d):
    worst = GRID[d.argmax()]*1000
    return dict(locked_mm=d.max()*1000,unseen=int((d>LIMIT).sum()),
                worst_x_mm=worst[0],worst_y_mm=worst[1],
                grid_um=' '.join(str(v) for v in np.rint(d*1e6).astype(int)))


def choose(clouds,prior,ref,extra):
    """Evaluate all at one instant, keep all original points. No pose or label inputs."""
    assert only_hole(ref,prior) and len(extra)==len(ANGLES) and len(clouds)==5
    initial,raised,n = distances(clouds,prior,ref)
    assert abs(initial.max()*1000-ref['hole_mm'])<1e-8 and raised==ref['raised']
    rows = [dict(camera='original',eligible=0,points=n,raised_locked=raised,**summary(initial),**ref)]
    conflict = False
    possible = []
    for name,added in [*( (str(a),[x]) for a,x in zip(ANGLES,extra) ),('all',extra)]:
        combined = clouds+added
        info,b = scan.measure(combined,prior)
        d,raised,n = distances(combined,prior,ref)
        assert np.all(d<=initial+1e-12)
        compatible = valid(info,prior) and raised<=1
        conflict |= not compatible
        passed = compatible and b is not None and d.max()<=LIMIT
        rows.append(dict(camera=name,eligible=int(passed),points=n,raised_locked=raised,**summary(d),**info))
        if passed:
            possible.append((name,combined))
    if conflict:
        return None,clouds,rows,'conflict'
    if not possible:
        return None,clouds,rows,'unresolved'
    name,chosen = possible[0]
    return name,chosen,rows,'clear'


def attach(agent,stack):
    from phase109_shell import certified
    original = scan.depths
    first_miss = False

    def depths(t,r,seed,index):
        nonlocal first_miss
        clouds = original(t,r,seed,index)
        if index not in (2,12) or agent.c.state!='VERIFY_FREE_SPACE':
            return clouds
        pl = agent.guard.instance
        if pl is None or not certified(pl.bin) or agent.s.latched:
            return clouds
        prior = pl.bin
        info,b = scan.measure(clouds,prior)
        if index==2:
            first_miss = b is None and only_hole(info,prior)
            return clouds
        if not first_miss or b is not None or not only_hole(info,prior):
            return clouds
        start = perf_counter()
        before = tuple(x.copy() for x in agent.robot()[:3])
        tick = agent.tape.steps
        added = capture(t,r,seed,index,prior.center)
        name,answer,rows,status = choose(clouds,prior,info,added)
        if tick!=agent.tape.steps or not all(np.array_equal(x,y) for x,y in zip(before,agent.robot()[:3])):
            agent.s.veto('changed_state')
        for row in rows:
            agent.record('floor_grid',index=index,used=int(row['camera']==name),**row)
        agent.record('floor_decision',index=index,action=name,status=status,
                     side=1 if prior.center[1]>=0 else -1,wall_ms=1000*(perf_counter()-start))
        # The existing inspect() must call scan.measure again and authorize the
        # subsequent descent as usual. A veto here returns the original failed retry.
        return answer

    stack.enter_context(patch.object(scan,'depths',depths))
