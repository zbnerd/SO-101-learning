"""Pixel-aligned high resolution readout for the existing 8-view veto.

The active branch keeps the original projection. A smaller off-axis frustum
is evaluated separately, after the task. Neither observes object poses.
"""
from copy import copy
from time import perf_counter
from unittest.mock import patch
import numpy as np
from phase09_instances import Camera
from phase109_rayguard import HIGH,bank,check

H,W = HIGH


def limits(b):
    # The rim fitter uses prior.inner/2 + 11 mm. After an accepted fit the
    # centre can shift by 4 mm and the outer diameter by 6 mm. Bound both
    # before dropping points. A fit outside these bounds is itself a veto.
    if b.name!='round_bin' or not np.isfinite(np.r_[b.center,b.outer,b.inner,b.height,b.floor]).all():
        raise ValueError('untrusted geometry')
    radius = max(max(b.inner)/2+.011,max(b.outer)/2+.003+.004)+.003
    # A measured rim can rise 1.5 mm. The upper obstacle cut is rim + 4 mm.
    cap = max(b.height+.0015+.004,b.floor+.0015)+.002
    if not (0<radius<.2 and 0<cap<.16):
        raise ValueError('unsupported volume')
    return radius,cap


def useful(p,b):
    rad,cap = limits(b)
    return (np.linalg.norm(p[:,:2]-b.center,axis=1)<=rad)&(p[:,2]>0)&(p[:,2]<=cap)


def window(b,origin,R,fovy):
    """Project a circumscribing 16-sided prism. Half-open top-left pixel bounds."""
    rad,cap = limits(b)
    angle = (np.arange(16)+.5)*(2*np.pi/16)
    rim = b.center+rad/np.cos(np.pi/16)*np.c_[np.cos(angle),np.sin(angle)]
    xyz = np.c_[np.tile(rim,(2,1)),np.repeat([0.,cap],16)]
    cam = (xyz-origin)@R
    if np.any(cam[:,2]>=0) or not 0<fovy<180:
        raise ValueError('invalid projection')
    scale = H/(2*np.tan(np.deg2rad(fovy/2)))
    uv = cam[:,:2]*[scale,-scale]/(-cam[:,2:])+[W/2,H/2]
    lo = np.maximum(0,np.floor(uv.min(axis=0)).astype(int)-2)
    hi = np.minimum([W,H],np.ceil(uv.max(axis=0)).astype(int)+2)
    if np.any(lo>=hi):
        raise ValueError('no sensor overlap')
    return tuple(map(int,(*lo,*hi)))


def metric(z,model):
    """MuJoCo 3.3.7 reverse-Z depth conversion, preserving float32 conventions."""
    n = np.float32(model.vis.map.znear*model.stat.extent)
    f = np.float32(model.vis.map.zfar*model.stat.extent)
    c = np.float32(-.5)*(-(f+n)/(f-n))-np.float32(.5)
    d = np.float32(-.5)*(-(np.float32(2)*f*n)/(f-n))
    return (d/(z[::-1].astype(np.float64)+c)).astype(np.float32)


def read(t,r,bounds,tile=False):
    """Read just the needed rectangle, with the same 512x384 pixel grid."""
    mj,sc,ctx = t.mj,r.scene,r._mjr_context
    x,y,u,v = bounds
    w,h = u-x,v-y
    if ctx is None or ctx.offWidth<W or ctx.offHeight<H:
        raise ValueError('undersized buffer')
    if r._gl_context:
        r._gl_context.make_current()
    flags = sc.flags.copy()
    old = []
    try:
        sc.flags[mj.mjtRndFlag.mjRND_SEGMENT] = True
        sc.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = True
        viewport = mj.MjrRect(0,0,W,H)
        area = mj.MjrRect(x,H-v,w,h)
        if tile:
            # Exploratory off-axis rendering, never called by attach().
            for c in sc.camera:
                old.append((c.frustum_top,c.frustum_bottom,c.frustum_center))
                step = (c.frustum_top-c.frustum_bottom)/H
                c.frustum_bottom = c.frustum_top-v*step
                c.frustum_top -= y*step
                c.frustum_center += (x+u-W)*step/2
            viewport = area = mj.MjrRect(0,0,w,h)
        z = np.empty((h,w),np.float32)
        mj.mjr_render(viewport,sc,ctx)
        mj.mjr_readPixels(None,z,area,ctx)
        return metric(z,t.m)
    finally:
        for c,state in zip(sc.camera,old):
            c.frustum_top,c.frustum_bottom,c.frustum_center = state
        np.copyto(sc.flags,flags)


def project(origin,R,fovy,bounds,depth,seed,index,k):
    x,y,u,v = bounds
    if depth.shape!=(v-y,u-x) or not np.isfinite(depth).all():
        raise ValueError('invalid depth')
    yy,xx = np.mgrid[y:v,x:u]
    rays = Camera(origin,R,fovy,HIGH).rays(np.c_[xx.ravel(),yy.ravel()])
    # Consume the same noise sequence even for pixels outside the rectangle.
    noise = np.random.default_rng([seed,index+100,k,261]).normal(0,.00015,HIGH)
    return origin+rays*(depth.ravel()+noise[y:v,x:u].ravel())[:,None]


def capture(t,r,seed,index,b,render=None):
    j,d = t.top,copy(t.d)
    side = 1 if b.center[1]>=0 else -1
    fovy = float(t.m.cam_fovy[j])
    clouds = []
    pixels = 0
    for k,angle in enumerate(bank.ANGLES,5):
        origin,R = bank.pose(angle,side)
        bounds = window(b,origin,R,fovy)
        d.cam_xpos[j],d.cam_xmat[j] = origin,R.ravel()
        r.update_scene(d,camera='top',scene_option=t.opts)
        z = read(t,r,bounds) if render is None else render(k,bounds)
        p = project(origin,R,fovy,bounds,z,seed,index,k)
        clouds.append(p[useful(p,b)])
        pixels += z.size
    return clouds,pixels


def attach(agent,stack):
    original = bank.scan.depths

    def depths(t,r,seed,index):
        clouds = original(t,r,seed,index)
        if index not in (2,12) or agent.c.state!='VERIFY_FREE_SPACE':
            return clouds
        b = agent.guard.instance.bin
        if bank.scan.measure(clouds,b)[1] is None:
            return clouds
        if agent.s.latched or len(clouds)<5:
            agent.s.veto('roi_invalid')
        tick = agent.tape.steps
        before = tuple(x.copy() for x in agent.robot()[:3])
        tic = perf_counter()
        try:
            extra,pixels = capture(t,r,seed,index,b)
            result = check(clouds[:5],b,extra)
        except (ValueError,RuntimeError):
            agent.s.veto('roi_invalid')
        if tick!=agent.tape.steps or not all(np.array_equal(x,y) for x,y in zip(before,agent.robot()[:3])):
            agent.s.veto('changed_state')
        elapsed = 1000*(perf_counter()-tic)
        agent.record('roi_guard',index=index,wall_ms=elapsed,scan_ms=elapsed,pixels=pixels,**result)
        if result['guard']!='clear':
            agent.s.veto('roi_'+result['guard'])
        return clouds
    stack.enter_context(patch.object(bank.scan,'depths',depths))
