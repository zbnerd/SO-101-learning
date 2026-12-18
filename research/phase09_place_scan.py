"""9l depth-only recess measurements. Rendering cameras are fixed in base coordinates."""
from copy import copy
from dataclasses import replace
import cv2
import numpy as np
from scipy.spatial import cKDTree
from phase09_instances import Camera


def depths(t,r,seed,index):
    """Return calibrated top cloud and four oblique clouds. No object poses or labels."""
    d=copy(t.d)
    j=t.top
    aim=np.array([.11,-.23,0.])
    cameras=[(d.cam_xpos[j].copy(),d.cam_xmat[j].reshape(3,3).copy())]
    for a in np.arange(4)*np.pi/2+.38:
        right=np.array([-np.sin(a),np.cos(a),0.])
        v=np.array([.43*np.cos(a),.43*np.sin(a),.50])
        z=v/np.linalg.norm(v)
        cameras.append((aim+v,np.column_stack((right,np.cross(z,right),z))))
    clouds=[]
    r.enable_depth_rendering()
    try:
        for k,(origin,R) in enumerate(cameras):
            d.cam_xpos[j]=origin
            d.cam_xmat[j]=R.ravel()
            r.update_scene(d,camera="top",scene_option=t.opts)
            depth=r.render()
            y,x=np.indices(depth.shape)
            cam=Camera(origin,R,float(t.m.cam_fovy[j]),depth.shape)
            rays=cam.rays(np.c_[x.ravel(),y.ravel()])
            rng=np.random.default_rng([seed,index,k,261])
            points=origin+rays*(depth.ravel()+rng.normal(0,.00015,depth.size))[:,None]
            near=np.linalg.norm(points[:,:2]-aim[:2],axis=1)<.20
            clouds.append(points[near & (points[:,2]>0) & (points[:,2]<.16)])
    finally:
        r.disable_depth_rendering()
    return clouds


def rotation(yaw):
    return np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])


def edge(points,b):
    v=(points[...,:2]-b.center)@rotation(b.yaw)
    if b.name=="round_bin":
        return b.inner.min()/2-np.linalg.norm(v,axis=-1)
    return np.min(b.inner/2-abs(v),axis=-1)


def measure(clouds,prior,expect_cube=False):
    points=np.vstack(clouds)
    z=points[:,2]
    rim=points[(abs(z-prior.height)<.0015)&(abs(edge(points,prior))<.011)]
    info=dict(rim=len(rim),free=0)
    if len(rim)<80:
        return info,None
    x,y=rim[:,:2].T
    if prior.name=="round_bin":
        a,b,c=np.linalg.lstsq(np.c_[2*x,2*y,np.ones(len(x))],x*x+y*y,rcond=None)[0]
        center=np.array([a,b])
        outer=np.full(2,2*(np.sqrt(c+a*a+b*b)+.002))
        yaw=0.
    else:
        box=cv2.minAreaRect(rim[:,:2].astype(np.float32))
        center=np.array(box[0])
        outer=np.array(box[1])
        yaw=np.deg2rad(box[2])
        if outer[1]>outer[0]:
            outer=outer[::-1]
            yaw+=np.pi/2
        yaw=(yaw+np.pi/2)%np.pi-np.pi/2
    coverage=np.mean(np.histogram(np.arctan2(y-center[1],x-center[0]),32,range=(-np.pi,np.pi))[0]>0)
    b=replace(prior,center=center,outer=outer,inner=outer-.008,yaw=yaw,
              height=np.median(rim[:,2]),coverage=coverage)
    inside=points[edge(points,b)>.009]
    floor=inside[abs(inside[:,2]-prior.floor)<.0015]
    info.update(x=center[0],y=center[1],yaw=yaw,rim_z=b.height,coverage=coverage,
                ox=outer[0],oy=outer[1],delta_mm=1000*np.linalg.norm(center-prior.center))
    if len(floor)<30:
        return info,None
    b.floor=np.median(floor[:,2])
    grid=np.mgrid[-8:9,-8:9].reshape(2,-1).T*.005+center
    dist=cKDTree(floor[:,:2]).query(grid)[0]
    raised=inside[(inside[:,2]>b.floor+.003)&(inside[:,2]<b.height+.004)]
    info.update(floor=b.floor,seen=np.mean(dist<.0045),hole_mm=dist.max()*1000,
                raised=len(raised))
    if coverage<.93 or info["delta_mm"]>4 or np.max(abs(b.outer-prior.outer))>.006:
        return info,None
    if expect_cube:
        return info,b
    if dist.max()>.0045 or len(raised)>1:
        return info,None
    info["free"]=1
    return info,b


def seated(clouds,prior,width):
    """Visible top of a single cube in the previously observed empty workspace."""
    info,b=measure(clouds,prior,True)
    if b is None:
        return None
    points=np.vstack(clouds)
    inside=points[edge(points,b)>.009]
    top=inside[abs(inside[:,2]-b.floor-width)<.0018]
    if len(top)<18:
        return None
    center,sides,yaw=cv2.minAreaRect(top[:,:2].astype(np.float32))
    center=np.asarray(center)
    if max(abs(np.asarray(sides)-width))>.005 or edge(center,b)<width/np.sqrt(2)+.006:
        return None
    rest=inside[(inside[:,2]>b.floor+.003)&(inside[:,2]<b.height+.004)]
    if np.any(np.linalg.norm(rest[:,:2]-center,axis=1)>width/np.sqrt(2)+.004):
        return None
    return np.r_[center,np.median(top[:,2])-width/2]
