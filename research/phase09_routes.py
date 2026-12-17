"""Finite path search for open poses. Preview every edge using the unchanged substep guard."""
from time import perf_counter

import numpy as np
import phase09_feedback as fb
from phase09_prepose import solve_pose, h


def segment(a, velocity, b, frames, quintic):
    """Hermite interpolation, t in seconds, zero terminal velocity."""
    s = np.arange(1,frames+1)[:,None]/frames
    if quintic:
        f = s**3*(10-15*s+6*s*s)
        g = s*(1-s)**3*(1+3*s)
    else:
        f = s*s*(3-2*s)
        g = s*(1-s)**2
    x = a+(b-a)*f+velocity*g*(frames/30)
    x[:,5] = h.obj.OPEN
    return x


def limits(q):
    arrays = []
    for _ in range(3):
        q = np.diff(q,axis=0)*30
        arrays.append(float(np.max(abs(q[:,:5]))))
    return dict(zip(("v","a","jerk"),arrays))


def curve(state, points, quintic):
    a,vel = state.q, state.velocity
    parts = []
    for b in points:
        span = np.max(abs(a[:5]-b[:5]))
        n = int(max(25, np.ceil(30*max(1.88*span/2.,np.sqrt(5.78*span/6.)))))
        parts.append(segment(a,vel,b,n,quintic))
        a,vel = b,np.zeros(6)
    return np.vstack([*parts,np.tile(a,(22,1))])


def choices(state, goal, detour):
    yield "direct",[goal]
    if detour:
        for offset in (.32,.57):
            high = (state.q+goal)/2
            high[1] -= offset
            high[5] = h.obj.OPEN
            yield f"raised{offset}",[high,goal]


def route(planner,state,items,candidates,mode="search",audit=None):
    tick=perf_counter()
    reason="no_pose"
    for rank,c in enumerate([x for x in candidates if x.reason=="ready"][:3]):
        if c.q is None and not solve_pose(planner,c):
            reason="ik"
            continue
        for style,points in choices(state,c.q,mode=="search"):
            u=curve(state,points,mode!="cubic")
            cost=limits(np.vstack([state.q,u]))
            if mode!="cubic" and (cost["v"]>2.01 or cost["a"]>6.1):
                reason="rate"
            else:
                reason=fb.safe(planner,state,u,items)
            c.collision=reason
            if audit is not None:
                audit.append(dict(rank=rank,key=c.key,style=style,status=reason,frames=len(u),
                                  ms=1000*(perf_counter()-tick),**cost))
            if reason=="clear":
                return u,c,style
        if mode!="search":
            break
    return None,None,reason


def clearance(t,items,robot):
    """Conservative distance to the same camera bounds at the control timestamps."""
    s = t.m.geom_aabb[robot]
    rot = t.d.geom_xmat[robot].reshape(-1,3,3)
    center = t.d.geom_xpos[robot]+np.einsum("ijk,ik->ij",rot,s[:,:3])
    half = np.einsum("ijk,ik->ij",abs(rot),s[:,3:])
    best=np.inf
    for it in items:
        radius = np.linalg.norm(it.dimensions[:2])/2+.012
        delta = abs(center-it.position)-half-[radius,radius,0.]
        delta[:,2] = center[:,2]-half[:,2]-it.top[2]-.008
        best=min(best,np.linalg.norm(np.maximum(delta,0),axis=1).min())
    return best*1000
