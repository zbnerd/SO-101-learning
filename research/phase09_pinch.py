"""9i. Gripper control and guarded Cartesian motion using robot state and estimated targets."""
from dataclasses import dataclass

import numpy as np

from phase09_jaw import pose, solve, geo, h, paths
from phase09_routes import fb, limits

FORCE_MAX = 12.0  # simulation abort per pad, N; no hardware rating implied
TOUCH = .15
MAX_RATE = np.array([2.01, 6.1, 80.0])  # rad/s, rad/s^2, rad/s^3


@dataclass(frozen=True)
class Target:
    xy: np.ndarray
    yaw: float
    width: float
    top: float


def angle_for(p, width):
    """Invert the minimum pad separation on the monotone calibrated interval."""
    if not .010 <= width <= .03945:
        raise ValueError("outside calibrated aperture")
    lo, hi = 0., .48
    for _ in range(14):
        mid = (lo+hi)/2
        pose(p,np.r_[h.HOME[:5],mid])
        if h.gap_distance(p.m,p.d,p.pads) < width:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def ramp(n):
    x=np.arange(1,n+1)/n
    return x**3*(10.-15.*x+6.*x*x)


def rates(q,commands):
    history=np.vstack([np.tile(q,(3,1)),commands,np.tile(commands[-1],(2,1))])
    return np.array(list(limits(history).values()))


def verdict(history, initial_gap_mm, width_mm):
    """Observation only. Never gets contacted body IDs, pose labels or a material."""
    if len(history)<3:
        return "insufficient"
    gap,left,right=np.asarray(history[-3:]).T
    if not np.isfinite([gap,left,right]).all() or max(left.max(),right.max())>FORCE_MAX:
        return "unsafe"
    if (np.all(np.minimum(left,right)>=TOUCH) and initial_gap_mm-gap[-1]>=2
            and np.ptp(gap)<.7 and abs(gap[-1]-width_mm)<=6):
        return "bilateral_candidate"
    if (np.maximum(left,right)<TOUCH).all() and gap[-1]<width_mm-1:
        return "empty"
    return "unconfirmed"


def path(p, start, target, z, jaw, frames, bias=.0014):
    """Quintic interpolation in Cartesian space, warm-started at previous command after settling."""
    x0, axis = pose(p,start)
    sign = 1 if np.cos(axis-target.yaw)>0 else -1
    end = np.r_[target.xy + sign*bias*geo.direction(target.yaw), z]
    q = start.copy()
    commands = []
    for a in ramp(frames):
        xyz = x0 + a*(end-x0)
        desired = axis + a*geo.wrap(target.yaw-axis)
        q = solve(p,q,xyz,desired,start[5]+a*(jaw-start[5]),
                  (1-a)*(np.pi/2-sum(start[1:4])))
        if q is None:
            return None
        commands.append(q)
    return np.vstack([commands, np.tile(q,(8,1))])


def closure(p, start, target, mode):
    """Same approach height throughout closure. Optionally shift arm to recenter the fixed jaw."""
    fixed = (.028-.0092-.0024)/.071  # 9c cube prescription
    if mode=='fixed':
        u = np.tile(start,(40,1))
        u[:28,5] += (fixed-start[5])*ramp(28)
        u[28:,5] = fixed
        return u
    width=target.width if mode=='adaptive' else .028
    intercept = angle_for(p,width)
    goal = angle_for(p,width-.0016)
    # Only compensate up to the expected first contact. The last phase squeezes in place.
    u = path(p,start,target,pose(p,start)[0][2],intercept,24,bias=.00115)
    if u is None:
        return None
    if mode=="gentle":
        # Jaw commands identical to the centered arm; isolate the translation effect.
        u[:,:5]=start[:5]
    finish = np.tile(u[-1],(18,1))
    finish[:10,5] += (goal-intercept)*ramp(10)
    finish[10:,5] = goal
    return np.vstack([u,finish])


def preview(p, state, u, target, closing):
    """Check each physics substep against the table, arm and an observed cube proxy.

    No dynamic target state is imported. During closure only the two pads may touch the proxy.
    """
    if u is None:
        return "ik"
    if not np.all((p.lo<=u)&(u<=p.hi)):
        return "range"
    if (rates(state.ctrl,u)>MAX_RATE).any():
        return "rate"
    mj,m,d,_,(qa,ua,*_)=p.empty
    paths.scenes.reset(mj,m,d,qa,ua,h.sample(0,"empty"))
    va=m.jnt_dofadr[m.actuator_trnid[ua,0]]
    d.qpos[qa],d.qvel[va],d.ctrl[ua]=state.q,state.velocity,state.ctrl
    d.qacc_warmstart[va]=state.warm
    mj.mj_forward(m,d)
    # Independent collision-only copy. Place a box reconstructed from the measurement.
    proxy=mj.MjData(m)
    proxy.qpos[:]=d.qpos
    g=m.geom("block_shape").id
    a=target.yaw*.5
    proxy.joint("block_free").qpos[:]=[*target.xy,target.top*.5,np.cos(a),0,0,np.sin(a)]
    # Keep the calibrated primitive and BVH unchanged. Check its enclosing volume against
    # observed extents before using this single-cube approximation.
    size=m.geom_size[g]*2
    if abs(target.width-size[0])>.004 or abs(target.top-size[2])>.004:
        return "proxy_size"
    robot=paths.old.robot_ids(m)
    if closing:
        # At closure, account for contact compliance. Use only a nominal isolated
        # model configured from camera geometry, never import scene state/IDs.
        proxy.qvel[va]=state.velocity
        proxy.ctrl[ua]=state.ctrl
        proxy.qacc_warmstart[va]=state.warm
        mj.mj_forward(m,proxy)
    for cmd in u:
        d.ctrl[ua]=cmd
        for _ in range(h.obj.SUBSTEPS):
            mj.mj_step(m,d)
            if d.ncon or d.warning.number.any():
                return "table_or_self"
            if closing:
                proxy.ctrl[ua]=cmd
                mj.mj_step(m,proxy)
                if proxy.warning.number.any():
                    return "proxy_warning"
            else:
                proxy.qpos[qa]=d.qpos[qa]
                mj.mj_fwdPosition(m,proxy)
            for i,j in proxy.contact.geom:
                if i not in robot and j not in robot:
                    continue
                if closing and ((i==g and j in p.pads) or (j==g and i in p.pads)):
                    continue
                return "proxy"
    return "clear"
