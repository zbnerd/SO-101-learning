"""9l robot-side trajectory construction. Base frame, metres, radians and 30 Hz."""
import numpy as np
from phase09_lift import arm
from phase09_place_scan import edge

OPEN=.48
SIGNS=np.array(np.meshgrid(*[[-1,1]]*3)).reshape(3,-1).T


def points_for(p,g):
    m=p.m
    if m.geom_type[g]==p.mj.mjtGeom.mjGEOM_MESH:
        k=m.geom_dataid[g]
        a=m.mesh_vertadr[k]
        return m.mesh_vert[a:a+m.mesh_vertnum[k]]
    return m.geom_aabb[g,:3]+SIGNS*m.geom_aabb[g,3:]


def descent(p,state,end,frames=84):
    q=state.q.copy()
    start,yaw=arm.pose(p,q)
    tilt=np.pi/2-sum(q[1:4])
    u=[]
    for s in arm.ramp(frames):
        q=arm.solve(p,q,start+s*(end-start),yaw,state.q[5],tilt*(1-s))
        if q is None:
            return None
        u.append(np.r_[q[:5]+(state.ctrl-state.q)[:5],state.ctrl[5]])
    return np.vstack([u,np.tile(u[-1],(8,1))])


def opening(p,state,mode):
    q=state.q.copy()
    count=15 if mode=="A" else 36
    tcp,yaw=arm.pose(p,q)
    tilt=np.pi/2-sum(q[1:4])
    u=[]
    for s in arm.ramp(count):
        jaw=state.ctrl[5]+s*(OPEN-state.ctrl[5])
        if mode=="C":
            # Keep the midpoint fixed. The arm begins compensating after the preload unloads.
            q=arm.solve(p,q,tcp,yaw,max(jaw,state.q[5]),tilt)
            if q is None:
                return None
        u.append(np.r_[q[:5]+(state.ctrl-state.q)[:5],jaw])
    return np.vstack([u,np.tile(u[-1],(18,1))])


def retract(p,q):
    tcp,yaw=arm.pose(p,q)
    tilt=np.pi/2-sum(q[1:4])
    u=[]
    for s in arm.ramp(75):
        q=arm.solve(p,q,tcp+[0,0,.080*s],yaw,OPEN,tilt+(.30-tilt)*s)
        if q is None:
            return None
        u.append(q)
    return np.vstack([u,np.tile(u[-1],(12,1))])


def check(pl,b,state,u,stage):
    """Check bin walls and floor separately, including both jaws during aperture change."""
    if u is None:
        return "ik",np.nan
    p=pl.p
    if not np.isfinite(u).all() or np.any(u<p.lo) or np.any(u>p.hi):
        return "range",np.nan
    if (arm.rates(state.ctrl,u)>arm.MAX_RATE).any():
        return "rate",np.nan
    hand={g:points_for(p,g) for g in pl.robot}
    margin=.008+b.uncertainty
    minimum=1.
    for cmd in u:
        q=cmd.copy()
        if stage=="lower":
            q+=state.q-state.ctrl
        tcp,c,e,n=pl.boxes(q)
        if n:
            return "self_or_table",minimum
        # A non-hand link may stay entirely outside the destination.
        near=(abs(c[:-1,:2]-b.center)<e[:-1,:2]+np.linalg.norm(b.outer)/2+margin).all(1)
        examine=pl.mount | (near & (c[:-1,2]-e[:-1,2]<b.height+margin))
        for g in pl.robot[examine]:
            v=hand[g]
            pts=p.d.geom_xpos[g]+v@p.d.geom_xmat[g].reshape(3,3).T
            if g not in pl.robot[pl.mount]:
                if pts[:,2].min()<b.height+margin:
                    bounds=np.maximum(pts[:,:2].min(0)-b.center,b.center-pts[:,:2].max(0))
                    if np.linalg.norm(np.maximum(bounds,0))<np.linalg.norm(b.outer)/2+margin:
                        # Optional 9q-e narrow phase. Legacy planners keep the sphere veto.
                        separate = getattr(pl,"link_clear",None)
                        if separate is None or not separate(pts,b,margin):
                            return "link",minimum
                continue
            floor=pts[:,2].min()-b.floor
            minimum=min(minimum,floor)
            if floor<.001:
                return "tool_floor",minimum
            low=pts[pts[:,2]<b.height+margin]
            if len(low) and np.min(edge(low,b))<margin:
                return "tool_wall",minimum
        if stage=="lower":
            if edge(c[-1],b)<np.linalg.norm(e[-1,:2])+pl.payload_margin:
                return "payload_wall",minimum
            if c[-1,2]-e[-1,2]<b.floor-.003:
                return "overtravel",minimum
    return "clear",minimum
