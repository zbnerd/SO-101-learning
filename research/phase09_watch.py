"""Track calibrated depth surfaces. No scene labels, body IDs, manual rectangles or poses."""
from copy import copy
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import phase09_prepose as geo
from phase09_reobserve import detect, scene, policy


def sample(t,r,model,seed,frame):
    start=perf_counter()
    data,refs=t.snapshot(r,seed,frame)
    items,orphan=detect(data,refs,model)
    r.update_scene(t.d,camera="top",scene_option=t.opts)
    rgb=r.render()
    z,cam=data["top"]
    obs=[geo.instance(o,z,cam,frame/30,rgb) for o in items]
    return obs,orphan,data,refs,(perf_counter()-start)*1000


def signature(obs):
    color=obs.color
    return color/max(np.linalg.norm(color),1)


def match(previous,now,orphan,lost=False,gate=.025):
    """A distance gate alone cannot re-identify a newly placed object."""
    if orphan or len(previous)!=len(now) or not now:
        return "scene_change"
    dist=cdist([a.item.position for a in previous],[a.item.position for a in now])
    chroma=cdist([signature(a) for a in previous],[signature(a) for a in now])
    valid=np.array([[a.item.class_id==b.item.class_id and a.item.class_id>=0
                     and abs(a.item.top[2]-b.item.top[2])<.004
                     and np.linalg.norm(np.sort(a.item.dimensions)-np.sort(b.item.dimensions))<.012
                     for b in now] for a in previous])
    valid &= (dist<=gate)&(chroma<.21)
    if not (np.all(valid.sum(1)==1) and np.all(valid.sum(0)==1)):
        return "ambiguous"
    if lost and (len(previous)>1 or np.max(chroma)>.09):
        return "uncertain_return"
    for i,j in zip(*linear_sum_assignment(np.where(valid,dist+.025*chroma,1e3))):
        a,b=previous[i],now[j]
        if b.item.status!="visible" or not b.item.confirmed or b.stamp<=a.stamp:
            return "unconfirmed"
        b.item.object_id=a.item.object_id
        b.item.streak=a.item.streak+1
    return "ok"


def patch(data,refs,anchor):
    """An independent front-view top surface in base coordinates."""
    z,cam=data["front"]
    cloud=policy.cloud((None,z,None,refs["front"],cam))
    p=anchor.item.top
    radius=.5*np.linalg.norm(anchor.item.dimensions[:2])+.023
    near=(np.linalg.norm(cloud[:,:2]-p[:2],axis=1)<radius)&(abs(cloud[:,2]-p[2])<.003)
    return cloud[near]


def verify_front(anchor,original,now,stamp):
    # Only a single flat top whose size and elevation still match a prior two-view observation.
    if min(len(now),len(original))<10 or not .7<=len(now)/len(original)<=1.35:
        return None
    _,a,ca=geo.axes(original[:,:2])
    _,b,cb=geo.axes(now[:,:2])
    delta=cb-ca
    rot=geo.wrap(b-a,np.pi/2 if anchor.item.class_name=="block" else np.pi)
    if np.linalg.norm(delta)>.019 or abs(rot)>.65:
        return None
    matrix=np.array([[np.cos(rot),-np.sin(rot)],[np.sin(rot),np.cos(rot)]])
    moved=(original[:,:2]-ca)@matrix.T+cb
    dist=cdist(moved,now[:,:2])
    if max(np.percentile(dist.min(axis=k),95) for k in (0,1))>.005:
        return None
    obs=copy(anchor)
    obs.item=copy(anchor.item)
    obs.xyz=anchor.xyz.copy()
    obs.xyz[:,:2]=(obs.xyz[:,:2]-ca)@matrix.T+cb
    obs.item.position=anchor.item.position+np.r_[delta,0.]
    obs.item.top=anchor.item.top+np.r_[delta,0.]
    obs.stamp=stamp
    return obs


def timely(stamp,previous,now,wall_age):
    if stamp<=previous or stamp>now:
        return "order"
    if now-stamp>6 or wall_age>.2:
        return "stale"
    return "ok"


def ready(plan_stamp,frame,wall_age,before,now,revision,planned):
    if revision!=planned:
        return "replaced"
    if wall_age>.5 or frame-plan_stamp>15 or plan_stamp>frame:
        return "timeout"
    if (np.max(abs(before.q-now.q))>.0001 or np.max(abs(before.velocity-now.velocity))>.001):
        return "moved"
    return "ok"
