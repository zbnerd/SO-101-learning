"""Guarded stop-and-look PBVS. No segmentation labels or object state in this module."""
from copy import copy
from time import perf_counter

import numpy as np
import phase09_watch as watch
import phase09_prepose as geo
from phase09_routes import route, fb
from phase09_reobserve import h, policy


def initial(t,r,model,seed,name):
    history=policy.Tracker()
    for f in range(3):
        now,orphan,data,refs,_=watch.sample(t,r,model,seed,f)
        items=history.update([x.item for x in now])
    selected,status=policy.choose(items,name)
    if orphan or any(x.status!="visible" for x in items):
        return None,items,"scene"
    if selected is None:
        return None,items,status
    found=next(a for a in now if a.item is selected)
    found.stamp=0.
    return found,items,"ready"


def refresh(t,r,model,seed,frame,anchor,objects):
    """At most two views. Require the old class, chromaticity, height and footprint."""
    reasons=[]
    for shift in ([0.,0.,0.],[.285,.29,0.]):
        try:
            t.m.cam_pos[t.top]=t.pos+shift
            t.mj.mj_forward(t.m,t.d)
            now,orphan,data,refs,_=watch.sample(t,r,model,seed,frame)
        finally:
            t.m.cam_pos[t.top]=t.pos
            t.mj.mj_forward(t.m,t.d)
        rest=[o for o in objects if o.object_id!=anchor.item.object_id]
        if shift[0]==0:
            # Validate the other objects in the original field of view before narrowing the view.
            for o in rest:
                if not any(x.item.class_id==o.class_id and np.linalg.norm(x.item.position-o.position)<.01
                           for x in now):
                    return None,"scene_changed"
            if any(min(np.linalg.norm(x.item.position[:2]-o.position[:2]) for o in objects)>.045
                   for x in now):
                return None,"foreign"
        close=[x for x in now if np.linalg.norm(x.item.position[:2]-anchor.item.position[:2])<.04]
        status=watch.match([anchor],close,orphan)
        if status=="ok":
            return close[0],"top" if not shift[0] else "alternate"
        reasons.append(status)
    return None,"+".join(reasons)


def revise(planner,state,control,obs,objects):
    options=geo.proposals(obs)
    # Remain on the same symmetric solution where possible.
    ready=[x for x in options if x.reason=="ready"]
    if not ready:
        return None,None,"no_pose"
    same=min(ready,key=lambda c:np.linalg.norm(c.pre-control.pre)+.02*abs(geo.wrap(c.yaw-control.yaw)))
    if (np.linalg.norm(same.pre-control.pre)<.004 and
            abs(geo.wrap(same.yaw-control.yaw))<np.deg2rad(7)):
        return None,same,"keep"
    return route(planner,state,objects,[same]+[x for x in ready if x is not same])


def brake(planner,t,items):
    state=fb.Robot.read(t)
    u=np.tile(state.q,(8,1))
    u[:,5]=h.obj.OPEN
    return u if fb.safe(planner,state,u,items)=="clear" else None
