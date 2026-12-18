"""Separating planes over the convex hull of each link. All distances in metres."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np

from phase09_sight_motion import support,link_clear
import phase09_place_motion as motion


def certificate(points,b,margin):
    # For n_xy of unit length, test (n_xy,k) against the prism inflated separately
    # by the full horizontal and vertical cushions. All vertices use the SAME plane.
    axes,r = support(b)
    horizontal = (points[:,:2]-b.center)@axes-r-margin
    vertical = points[:,2]-b.height-margin
    slack = np.array([(horizontal+k*vertical[:,None]).min(0).max()/np.hypot(1,k)
                      for k in (0,.125,.25,.5,.75,1,1.5,2,3,4,6,8)])
    return slack[0],slack.max()


def clear(points,b,margin):
    return link_clear(points,b,margin) or certificate(points,b,margin)[1]>0


def forecast(pl,u,offset=(0.,0.),yaw=0.,height=0.):
    """Necessary condition only. Never replaces post-arrival checks."""
    state = pl.state
    p,b = pl.p,pl.bin
    q = u[-1]+state.q-state.ctrl
    tcp,axis = motion.arm.pose(p,q)
    if yaw or height:
        dest = tcp+[0,0,height]
        q = motion.arm.solve(p,q,dest,axis+yaw,q[5],np.pi/2-sum(q[1:4]))
        if q is None:
            return "arrival_ik"
    state = replace(state,q=q,ctrl=q+(state.ctrl-state.q))
    path = motion.descent(p,state,np.r_[b.center+offset,b.floor+.0183])
    status,_ = motion.check(pl,b,state,path,"lower")
    if status!="clear":
        return "lower_"+status
    closed = replace(state,q=path[-1]+state.q-state.ctrl,ctrl=path[-1])
    opening = motion.opening(p,closed,"B")
    status,_ = motion.check(pl,b,closed,opening,"open")
    if status!="clear":
        return "open_"+status
    back = motion.retract(p,opening[-1].copy())
    status,_ = motion.check(pl,b,SimpleNamespace(ctrl=opening[-1]),back,"withdraw")
    return "clear" if status=="clear" else "exit_"+status
