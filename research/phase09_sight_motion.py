"""9q. Preview a finite look in the empty calibrated arm. Preserve the 9m actuator gate."""
from time import perf_counter
from unittest.mock import patch
import numpy as np
from scipy.optimize import least_squares
import phase09_fsm_core as core
from phase09_fsm_task import arm, cam, fb, Stop
from phase09_withdraw_policy import MultiStart
import phase09_carry_plan as carry


def yaw_path(state, angle):
    if max(abs(state.velocity)) > .02:
        raise Stop("unsettled_start")
    delta = abs(angle-state.ctrl[0])
    n = max(20, int(np.ceil(30*max(1.875*delta/1.98, (5.78*delta/5.9)**.5,
                                   (60*delta/75)**(1/3)))))
    u = np.tile(state.ctrl, (n+7, 1))
    u[:n,0] += arm.ramp(n)*(angle-state.ctrl[0])
    u[n:,0] = angle
    return u


def envelope(packet):
    # A single registered bin. Any unseen point on it is within one full
    # projected diameter of every observed rim return, including the hidden side.
    from phase09_sight import points
    pts,_ = points(packet)
    rim = pts[(pts[:,2]>.043)&(pts[:,2]<.055),:2]
    if len(rim)<30 or np.any(pts[:,2]>.055):
        raise Stop("unknown_height")
    theta = np.arange(16)*np.pi/8
    axes = np.stack([np.cos(theta),np.sin(theta)])
    # Square yaw +/- .12, or round, plus 4 mm measurement allowance.
    half = np.maximum(.105,.104*(abs(axes[0])+.12*abs(axes[1]))+
                            .091*(abs(axes[1])+.12*abs(axes[0])))
    bound = (rim@axes).min(0)+2*half+.004
    if ((rim@axes).max(0)>bound).any():
        raise Stop("extent_mismatch")
    return axes,bound


def preview(p, state, u, log, packet):
    axes,bound = envelope(packet)
    mj,m,d,_,(qa,ua,lo,hi) = p.empty
    rates = arm.rates(state.ctrl,u)
    log.update(zip(("v","acc","jerk"),rates))
    if not np.all((lo<=u)&(u<=hi)) or (rates>arm.MAX_RATE).any():
        return "look_rate"
    fb.scenes.reset(mj,m,d,qa,ua,arm.h.sample(0,"empty"))
    va = m.jnt_dofadr[m.actuator_trnid[ua,0]]
    d.qpos[qa],d.qvel[va],d.ctrl[ua] = state.q,state.velocity,state.ctrl
    d.qacc_warmstart[va] = state.warm
    mj.mj_forward(m,d)
    ids = fb.old.robot_ids(m)
    ids = ids[m.geom_bodyid[ids]!=m.body("base").id]
    box = m.geom_aabb[ids]
    # Include a cube anywhere in the entire task annulus, irrespective of visibility.
    def clear():
        rot = d.geom_xmat[ids].reshape(-1,3,3)[:,2]
        lower = d.geom_xpos[ids,2]+(rot*box[:,:3]-abs(rot)*box[:,3:]).sum(1)
        rot3 = d.geom_xmat[ids].reshape(-1,3,3)
        xy = (d.geom_xpos[ids]+np.einsum("ijk,ik->ij",rot3,box[:,:3]))[:,:2]
        ext = np.einsum("ijk,ik->ij",abs(rot3),box[:,3:])[:,:2]
        sep = (xy@axes-ext@abs(axes)-bound).max(1)
        cube = .172-.020-np.linalg.norm(abs(xy)+ext,axis=1)
        margins = np.minimum(np.maximum(sep,lower-.050),np.maximum(cube,lower-.029))
        margin = margins.min()
        if margin*1000 < log.get("min_mm",1e5):
            log.update(min_mm=margin*1000,limiting=m.body(m.geom_bodyid[ids[margins.argmin()]]).name)
        return (margin>.008 and not d.ncon and not d.warning.number.any()
                and np.all((d.qpos[qa]>=lo)&(d.qpos[qa]<=hi)))
    if not clear():
        return "blind_zone"
    for cmd in u:
        prev = d.ctrl[ua].copy()
        for j in range(20):
            d.ctrl[ua] = prev+(cmd-prev)*((j+1)/20)
            mj.mj_step(m,d)
            if not clear():
                return "blind_sweep"
    mj.mj_forward(m,d)
    return "clear" if clear() and max(abs(d.qvel[va]))<=.02 else "look_unstable"


def turn(a, angle, packet):
    t = a.t
    begin = perf_counter()
    state = fb.Robot.read(t)
    u = yaw_path(state,angle)
    row = dict(angle=angle,rad=abs(state.ctrl[0]-angle),planned_s=len(u)/30,arrived=0)
    a.looks.append(row)
    row["status"] = preview(a.p,state,u,row,packet)
    row["compute_ms"] = (perf_counter()-begin)*1000
    if row["status"]!="clear":
        raise Stop(row["status"])
    if any(not np.array_equal(x,y) for x,y in zip((state.q,state.velocity,state.ctrl),a.robot()[:3])):
        raise Stop("look_stale")
    assert a.c.state=="OBSERVE"
    with patch.dict(core.NEXT,OBSERVE="LOOK",LOOK="OBSERVE"), patch.object(core,"MOVES",core.MOVES|{"LOOK"}):
        a.go("LOOK")
        a.authorize(u)
        for cmd in u:
            prev = t.d.ctrl[t.ua].copy()
            for j in range(20):
                t.d.ctrl[t.ua] = prev+(cmd-prev)*((j+1)/20)
                t.mj.mj_step(t.m,t.d)
                if max(a.tape.last_force)>=arm.TOUCH or a.tape.load>.02:
                    raise Stop("look_contact")
            t.mj.mj_forward(t.m,t.d)
        a.go("OBSERVE")
    a.c.observation.clear()
    a.c.stamp = -1
    if max(abs(t.d.qvel[t.va]))>.02 or abs(t.d.qpos[t.qa[0]]-angle)>.01:
        raise Stop("look_unstable")
    row["arrived"] = 1


def alternative(p,state,c,tilt):
    def err(x):
        p.d.qpos[p.qa] = np.r_[x,arm.h.obj.OPEN]
        p.mj.mj_forward(p.m,p.d)
        tcp,yaw = cam.geo.pad_pose(p.d,p.pads)
        return np.r_[tcp-c.pre,.1*(sum(x[1:4])-np.pi/2+tilt),.07*cam.geo.wrap(yaw-c.yaw)]
    lo,hi = p.lo[:5]+.001,p.hi[:5]-.001
    az = -np.arctan2(c.pre[1],c.pre[0])
    for start in (state.q[:5],[az,-.6,.6,1.,-1.6],[az,-.6,.6,1.,1.6]):
        sol = least_squares(err,np.clip(start,lo,hi),bounds=(lo,hi),max_nfev=32)
        e = err(sol.x)
        if np.linalg.norm(e[:3])<.0005 and max(abs(e[3:]))<.0005:
            c.q = np.r_[sol.x,arm.h.obj.OPEN]
            c.approach = -p.d.body("gripper").xmat.reshape(3,3)[:,2].copy()
            return True
    return False


def approach(original,log,bin_est,p,state,items,options):
    start = perf_counter()
    out = original(p,state,items,options)
    log.append(dict(method="baseline",status=out[-1],planned=int(out[0] is not None),
                    plan_ms=1000*(perf_counter()-start)))
    if out[0] is None and out[-1] in ("path","initial_interference"):
        tic = perf_counter()
        with patch.object(fb,"safe",lambda *args: refined_gate(bin_est,*args)):
            out = original(p,state,items,options)
        log.append(dict(method="convex",status=out[-1],planned=int(out[0] is not None),
                        plan_ms=1000*(perf_counter()-tic)))
    if out[0] is not None or out[-1]=="initial_interference":
        return out
    for tilt in (.16,.26,.36):
        for c in [x for x in options if x.reason=="ready"]:
            tic = perf_counter()
            valid = alternative(p,state,c,tilt)
            if valid:
                out = original(p,state,items,[c])
            log.append(dict(method="restart",tilt=tilt,status=out[-1] if valid else "ik",
                            planned=int(out[0] is not None),plan_ms=1000*(perf_counter()-tic)))
            if out[0] is not None:
                return out
    return out


class Search(MultiStart):
    def generate(self,method,seed,rise=0):
        if method=="R192":
            with patch.object(carry,"connect",lambda *x: connect(*x,budget=192)):
                path,u,pts = super().generate("D",seed,rise)
        else:
            path,u,pts = super().generate(method,seed,rise)
        self.log.append(dict(path,method=method))
        return path,u,pts


connect = carry.connect


def support(bin_est):
    """Upper bound on horizontal support, in the normal of each of 16 half-spaces."""
    angle = np.arange(16)*np.pi/8
    axes = np.stack((np.cos(angle),np.sin(angle)))
    if bin_est.name=="round_bin":
        r = np.full(16,max(bin_est.outer)/2)
    else:
        a = angle-bin_est.yaw
        r = abs(np.cos(a))*bin_est.outer[0]/2+abs(np.sin(a))*bin_est.outer[1]/2
    # Allow for edge sampling and yaw error even beyond the standard clearance.
    return axes, r+bin_est.uncertainty+.004


def link_clear(pts,b,margin):
    """All vertices must lie beyond one common inflated supporting plane."""
    axes,width = support(b)
    return np.max(((pts[:,:2]-b.center)@axes).min(axis=0)-width)>margin


def refined_gate(bin_est,p,state,u,items):
    """Second-pass convex support check with the same 12 mm XY and 8 mm Z margins."""
    mj,m,d,_,(qa,ua,lo,hi) = p.empty
    if not len(u) or not np.all((lo<=u)&(u<=hi)):
        return "joint_limit"
    cube, = [x for x in items if x.class_name=="block"]
    axes,width = support(bin_est)
    target, = [x for x in items if x.class_name==bin_est.name]
    if np.linalg.norm(target.position[:2]-bin_est.center)>.005:
        return "inconsistent"
    fb.scenes.reset(mj,m,d,qa,ua,arm.h.sample(0,"empty"))
    va = m.jnt_dofadr[m.actuator_trnid[ua,0]]
    d.qpos[qa],d.qvel[va],d.ctrl[ua],d.qacc_warmstart[va] = state.q,state.velocity,state.ctrl,state.warm
    mj.mj_forward(m,d)
    ids = fb.old.robot_ids(m)
    aabb = m.geom_aabb[ids]
    radius = np.linalg.norm(cube.dimensions[:2])/2+.012

    def blocked():
        rot = d.geom_xmat[ids].reshape(-1,3,3)
        c = d.geom_xpos[ids]+np.einsum("ijk,ik->ij",rot,aabb[:,:3])
        e = np.einsum("ijk,ik->ij",abs(rot),aabb[:,3:])
        lower = c[:,2]-e[:,2]
        near = np.all(abs(c[:,:2]-cube.position[:2])<=e[:,:2]+radius,axis=1)
        sep = ((c[:,:2]-bin_est.center)@axes-e[:,:2]@abs(axes)-width).max(1)
        return (d.ncon or d.warning.number.any() or np.any(near & (lower<=cube.top[2]+.008))
                or np.any((sep<=.012)&(lower<=bin_est.height+.008)))
    if blocked():
        return "initial_interference"
    for command in u:
        d.ctrl[ua] = command
        for _ in range(20):
            mj.mj_step(m,d)
            if blocked():
                return "path"
    mj.mj_forward(m,d)
    return "path" if blocked() else "clear"
