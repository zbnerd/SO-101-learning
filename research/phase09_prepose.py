"""Metric visible-surface grasp proposals. Never command a contact pose or a jaw angle."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from phase09_feedback import h

OPEN_M = .03945367844888679  # v4, measured on the two open pad boxes
CLEARANCE = .05


def wrap(a, period=np.pi):
    return (a+period/2)%period-period/2


@dataclass
class Instance:
    item: object
    xyz: np.ndarray
    stamp: float
    visibility: str
    color: np.ndarray
    frame: str = "base"


@dataclass
class Candidate:
    track: int
    key: int
    stamp: float
    grasp: np.ndarray
    yaw: float
    approach: np.ndarray
    pre: np.ndarray
    width: float
    contacts: np.ndarray
    score: float
    sigma_mm: float | None
    reason: str
    frame: str = "base"
    q: np.ndarray | None = None
    collision: str = "unchecked"


def instance(o,z,cam,stamp,rgb):
    y,x = np.nonzero(o.mask)
    xyz = cam.origin+cam.rays(np.c_[x,y])*z[y,x,None]
    color = np.median(rgb[o.mask],0) if rgb is not None else np.zeros(3)
    return Instance(o,xyz,stamp,"PRESENT" if o.status=="visible" else "UNCERTAIN",color)


def axes(xy):
    """PCA and minimum-area rectangle angles from points in the base plane."""
    _,vec = np.linalg.eigh(np.cov(xy.T))
    pca = np.arctan2(*vec[::-1,1])
    rect = cv2.minAreaRect(np.float32(xy*1000))
    (_, _), (w,hgt), deg = rect
    return pca, np.deg2rad(deg+90*(hgt>w)), np.array(rect[0])/1000


def direction(angle):
    return np.array([np.cos(angle),np.sin(angle)])


def proposals(obs):
    it, xyz = obs.item, obs.xyz
    name, high = it.class_name,it.top[2]
    points = xyz[xyz[:,2]>high*.55,:2]
    if len(points)<5 or high<=0 or it.role=="destination":
        return []
    pca, rect, center = axes(points)
    long = pca if name in ("glasses","pliers") else rect
    if name in ("can","ball","pipe","bottle","cup"):
        long = math.atan2(center[1],center[0])+np.pi/2
    candidates = []
    for a in ([long,long+np.pi/2] if name=="block" else [long]):
        u, v = direction(a), direction(a+np.pi/2)
        local = (points-center)@np.stack([u,v],axis=1)
        span = np.ptp(local[:,0])
        for fraction in (0.,-.22,.22):
            offset = fraction*span
            slab = local[abs(local[:,0]-offset)<.007]
            if len(slab)<3:
                continue
            # Two silhouette envelopes. Estimate the two outward normals by endpoint slopes.
            l,r = slab[:,1].min()-.0018, slab[:,1].max()+.0018
            left = slab[slab[:,0]<offset]
            right = slab[slab[:,0]>=offset]
            slopes = np.full(2, np.inf)
            if len(left) and len(right):
                slopes = (np.percentile(right[:,1],[0,100])-np.percentile(left[:,1],[0,100]))/max(
                    .003,right[:,0].mean()-left[:,0].mean())
            quality = float(np.min(1/np.sqrt(1+slopes**2)))
            width = r-l
            mid = center+offset*u+(r+l)*v/2
            p = np.r_[mid,.5*high]
            gap = np.max(np.diff(np.sort(slab[:,1])),initial=0.)
            reason = "ready"
            if not np.isfinite(points).all() or it.uncertainty_mm is None or it.uncertainty_mm>5:
                reason = "uncertain"
            elif name=="glasses" and fraction!=0:
                reason = "lens"
            elif name in ("cup","pipe","bottle","ball","soft_bundle","pliers","clip"):
                reason = "unseen_section"
            elif name=="unknown" or gap>.007:
                reason = "void"
            elif width<.006 or width+.006>OPEN_M:
                reason = "aperture"
            elif quality<.76:
                reason = "normal"
            elif name=="glasses" and width>.024:
                reason = "bridge_ambiguous"
            contacts = p+np.outer([-.5*width,.5*width],np.r_[v,0.])
            candidates.append(Candidate(it.object_id,len(candidates),obs.stamp,p,wrap(a+np.pi/2),
                np.array([0.,0.,-1.]),np.r_[mid,high+CLEARANCE],width+.006,contacts,
                quality*(1-abs(fraction))*it.confidence,it.uncertainty_mm,reason))
    return sorted(candidates,key=lambda c:-c.score)


def pad_pose(data,pads):
    left,right = data.geom_xpos[pads]
    return (left+right)/2, np.arctan2(*(right-left)[1::-1])


def solve_pose(planner, candidate):
    """Bounded five-axis IK in the empty arm. The gripper remains open."""
    p = planner
    def residual(x):
        p.d.qpos[p.qa] = np.r_[x,h.obj.OPEN]
        p.mj.mj_forward(p.m,p.d)
        tcp,yaw = pad_pose(p.d,p.pads)
        return np.r_[tcp-candidate.pre,.1*(sum(x[1:4])-np.pi/2+.16),
                     .07*wrap(yaw-candidate.yaw)]
    xy = candidate.pre[:2]
    shoulder = -np.arctan2(xy[1],xy[0])
    low,high = p.lo[:5]+.001,p.hi[:5]-.001
    for wrist in (0.,1.55,-1.55):
        x0=np.clip([shoulder,-.35,.35,1.25,wrist],low,high)
        sol=least_squares(residual,x0,bounds=(low,high),max_nfev=28,gtol=1e-9)
        err = residual(sol.x)
        if np.linalg.norm(err[:3])<.0005 and max(abs(err[3:]))<.0005:
            candidate.q = np.r_[sol.x,h.obj.OPEN]
            candidate.approach = -p.d.body("gripper").xmat.reshape(3,3)[:,2].copy()
            return True
    return False
