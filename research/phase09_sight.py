"""9q-d. Calibrated, synchronous depth evidence. The packet never contains object labels."""
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter

import numpy as np

from phase09_carry_visibility import hidden_rays
import phase09_carry_bin as bins

observe = bins.observe
CAMERAS = {"top":0., "minus":-.17, "plus":.17}
SETS = {"T":("top",), "TF":("top","front"), "TW":("top","wrist"),
        "TFW":("top","front","wrist"), "TSS":tuple(CAMERAS)}


@contextmanager
def shift(t,dy):
    """Share the renderer between fixed extrinsics at a frozen instant."""
    pos = t.m.cam_pos[t.top].copy()
    try:
        t.m.cam_pos[t.top,1] += dy
        t.mj.mj_forward(t.m,t.d)
        yield
    finally:
        t.m.cam_pos[t.top] = pos
        t.mj.mj_forward(t.m,t.d)


def packet_from(packet,key):
    return ({"top":packet[0][key]},{"top":packet[1][key]})


def wrist(t,r,seed,frame):
    _,depth,cam = t.capture(r,camera="wrist_cam")
    bg,blank = t.background,t.blank_renderer
    bg.blank.qpos[bg.qa] = t.d.qpos[t.qa]
    bg.mj.mj_forward(bg.m,bg.blank)
    blank.enable_depth_rendering()
    try:
        blank.update_scene(bg.blank,camera="wrist_cam",scene_option=bg.opts)
        reference = blank.render().copy()
    finally:
        blank.disable_depth_rendering()
    z = depth+np.random.default_rng([seed,frame,3]).normal(0,.00015,depth.shape)
    return {"top":(z,cam)},{"top":reference}


def points(packet):
    xyz,blank,fg = bins.cloud(packet)
    return xyz[fg & (xyz[:,:,2]>.002)], int((blank[:,:,2]>.060).sum())


def choose(packet,angles,current=0.):
    """Positive pan rotates towards -Y. Prefer to clear observed rim rays with less travel."""
    pts,_ = points(packet)
    rim = pts[(pts[:,2]>.043)&(pts[:,2]<.055)]
    theta = np.arctan2(rim[:,1],rim[:,0])
    def cost(yaw):
        overlap = np.mean(abs(np.angle(np.exp(1j*(theta+yaw))))<.47) if len(theta) else 1.
        return overlap+.16*abs(yaw-current)
    return min(angles,key=cost)


def fuse(packets,keys):
    """Explicit vetoes, then pool compatible rim points. Never fill a hidden floor."""
    names = [k for k in keys if packets[k][1][1]=="clear"]
    status = [packets[k][1][1] for k in keys]
    info = dict(simple=int(bool(names)),fused=0,spread_mm=None,selected="",why=status[0])
    if any(s in ("occupied","ambiguous") for s in status):
        info["why"] = "conflict"
        return None,info
    if not names:
        return None,info
    k = min(names,key=lambda n:(hidden_rays(packets[n][0],packets[n][1][0]) or 0,
                                 -packets[n][1][0].confidence))
    est = packets[k][1][0]
    views = [packets[n][1][0] for n in names]
    centers = np.stack([v.center for v in views])
    info["spread_mm"] = 1000*max(np.linalg.norm(centers-v.center,axis=1).max() for v in views)
    if info["spread_mm"]>4 or any(v.name!=est.name or abs(v.height-est.height)>.004 or
                                 np.max(abs(v.outer-est.outer))>.010 for v in views):
        info["why"] = "disagreement"
        return None,info
    cloud = np.vstack([packets[n][2] for n in keys])
    center = np.average(centers,axis=0,weights=[v.confidence/v.uncertainty**2 for v in views])
    r = np.linalg.norm(cloud[:,:2]-center,axis=1)
    if ((r<.033)&(cloud[:,2]>.009)).sum()>=2:
        info["why"] = "occupied_ray"
        return None,info
    rim = cloud[(r<.155)&(abs(cloud[:,2]-est.height)<.0015)]
    info.update(rim_points=len(rim),support=len(views))
    if len(rim):
        angle = np.arctan2(*(rim[:,:2]-center).T[::-1])
        info["coverage"] = float(np.mean(np.histogram(angle,32,(-np.pi,np.pi))[0]>0))
    info.update(selected=k,why="clear",fused=1,x=center[0],y=center[1],conf=est.confidence)
    b = replace(est,center=center,uncertainty=max(v.uncertainty+np.linalg.norm(v.center-center)
                                                for v in views))
    return (packets[k][0],(b,"clear")),info


def acquire(t,r,seed,frame,keys,base=None,condition="empty"):
    start = t.d.time
    packets = {}
    top = base or observe(t,r,seed,frame,condition)
    for i,key in enumerate(keys):
        tic = perf_counter()
        if key=="top":
            result = top
        elif key in CAMERAS:
            with shift(t,CAMERAS[key]):
                result = observe(t,r,seed,frame+100*i,condition)
        else:
            packet = (wrist(t,r,seed,frame) if key=="wrist" else packet_from(top[0],"front"))
            # The oblique views supply foreground and vetoes. The floor test is overhead only.
            result = packet,(None,"support_view")
        pts,hidden = points(result[0])
        packets[key] = (*result,pts,hidden,1000*(perf_counter()-tic))
    assert t.d.time==start
    return packets


def pooled_fit(packets,keys):
    """Development-only orthographic Z-buffer. Empty cells stay unobserved."""
    from unittest.mock import patch
    grid = np.zeros((210,220,3))
    y,x = np.indices(grid.shape[:2])
    grid[:,:,0] = x*.004-.32
    grid[:,:,1] = y*.004-.42
    cloud = np.vstack([packets[k][2] for k in keys])
    col,row = np.rint((cloud[:,:2]+[.32,.42])/.004).astype(int).T
    good = (row>=0)&(row<210)&(col>=0)&(col<220)
    np.maximum.at(grid[:,:,2],(row[good],col[good]),cloud[good,2])
    with patch.object(bins,"cloud",return_value=(grid,None,grid[:,:,2]>.002)):
        return bins.destination(None)


def crop(t,r,seed,index,center):
    """9l five fixed cameras. Select points around a measured bin rather than the nominal ROI."""
    from copy import copy
    from phase09_instances import Camera
    d = copy(t.d)
    j = t.top
    cameras = [(d.cam_xpos[j].copy(), d.cam_xmat[j].reshape(3,3).copy())]
    for a in np.arange(4)*np.pi/2+.38:
        right = np.array([-np.sin(a),np.cos(a),0.])
        v = np.array([.43*np.cos(a),.43*np.sin(a),.50])
        z = v/np.linalg.norm(v)
        cameras.append((v+[.11,-.23,0.],np.column_stack((right,np.cross(z,right),z))))
    clouds = []
    r.enable_depth_rendering()
    try:
        for k,(origin,R) in enumerate(cameras):
            d.cam_xpos[j],d.cam_xmat[j] = origin,R.ravel()
            r.update_scene(d,camera="top",scene_option=t.opts)
            depth = r.render()
            y,x = np.indices(depth.shape)
            camera = Camera(origin,R,float(t.m.cam_fovy[j]),depth.shape)
            rays = camera.rays(np.c_[x.ravel(),y.ravel()])
            rng = np.random.default_rng([seed,index,k,261])
            pts = origin+rays*(depth.ravel()+rng.normal(0,.00015,depth.size))[:,None]
            near = np.linalg.norm(pts[:,:2]-center,axis=1)<.20
            clouds.append(pts[near & (pts[:,2]>0)&(pts[:,2]<.16)])
    finally:
        r.disable_depth_rendering()
    return clouds
