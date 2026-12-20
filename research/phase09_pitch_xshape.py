"""9x shadow-only object shape estimates. No simulated body IDs enter this module."""
from time import perf_counter
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from phase09_pitch_xbounds import regular
from phase09_catalog import SIZES

THETA=np.arange(72)*np.pi/36
AX=np.stack((np.cos(THETA),np.sin(THETA)),1)
METHODS="ABCDEFGHIJK"


def surface(pts):
    return (pts[:,:2]@AX.T).max(0)


def estimates(x,top,front):
    """Support measured from the tracked center. Each construction owns its timing."""
    c=np.asarray(x.position)
    pts=top
    known=x.kind in SIZES
    prior=SIZES[x.kind][1]*.001 if known else x.radius
    start=perf_counter()
    features=regular(x,top,front,prior)
    raw=pts[:,:2]-c
    both=np.vstack([pts,front])
    fused=both[:,:2]-c
    origin,r=cv2.minEnclosingCircle(raw.astype("f"))
    r+=np.linalg.norm(origin)
    common=perf_counter()-start
    for name in METHODS:
        tic=perf_counter()
        extra=0
        if name=="A":
            radii=x.radius
        elif name=="B":
            radii=r
        elif name=="C":
            radii=r+features["extra"]
        elif name=="D":
            radii=prior
        elif name=="E":
            radii=abs(AX)@np.abs(raw).max(0)
        elif name=="F":
            radii=surface(cv2.boxPoints(cv2.minAreaRect(raw.astype("f"))))
        elif name=="G":
            radii=surface(cv2.convexHull(raw.astype("f")).reshape(-1,2))
        elif name=="H":
            radii=surface(fused)
            extra=both.nbytes
        elif name in ("I","J"):
            # Tri-state voxel evidence. An unoccupied voxel is unobserved, never certified free.
            step=.004
            vox=np.unique(np.floor((both-np.r_[c,0.])/step).astype(int),axis=0)
            outer=surface((vox+.5)*step)+abs(AX).sum(1)*step/2
            radii=outer
            extra=vox.nbytes
            if name=="J":
                offset=vox.min(0)-2
                mask=np.zeros(tuple(vox.max(0)-offset+3),bool)
                mask[tuple((vox-offset).T)]=True
                field=distance_transform_edt(~mask)*step
                # Expand by one cell. Report the conservative approximation to the ESDF isosurface.
                radii=surface((np.argwhere(field<=step)+offset+.5)*step)+abs(AX).sum(1)*step/2
                extra+=field.nbytes+mask.nbytes
        else:
            radii=max(prior,features["adaptive"],np.linalg.norm(fused,axis=1).max()+.00145)
        values=np.maximum(0,np.broadcast_to(radii,(len(AX),))).copy()
        yield name,values,dict(**features,known=int(known),radius_mm=1000*values.max(),
            common_us=1e6*common,compute_us=1e6*(perf_counter()-tic),bytes=values.nbytes+extra)


def approach(src,yaw,x,other,support):
    """A positive separating-plane witness is sufficient only for this simplified projection."""
    rel=np.subtract(other.position,src)
    unit=np.array([np.cos(yaw),np.sin(yaw)])
    span=AX@unit
    projected=(AX@rel)-support
    finger=(projected-np.maximum(-.028*span,.038*span)).max()-.010
    payload=projected.max()-x.radius
    return min(finger,payload)-.012-x.uncertainty-other.uncertainty


def screen(original,estimates,base,method):
    """Retain the original placement and transport predicates, change the entry test alone."""
    def check(items,index,src,end,axis,via=None):
        target=items[index]
        for j,other in enumerate(items):
            if index==j or other.support=="hand":
                continue
            pair=[target,other]
            k=other.key
            if k not in estimates or other.position!=base[k] or method in "ABCDK":
                yield from original(pair,0,src,end,axis,via)
                continue
            if approach(src,axis,target,other,np.roll(estimates[k],36))<0:
                yield k,"entry"
                continue
            # Check place and carry even if the standard method had stopped at entry.
            from phase09_tamp import distance,segment_distance
            bound=other.radius+other.uncertainty+target.uncertainty+.012+target.radius
            if distance(other.position,end)<bound:
                yield k,"place"
            elif other.height+.008>.05:
                waypoint=via or end
                if min(segment_distance(other.position,src,waypoint),segment_distance(other.position,waypoint,end))<bound:
                    yield k,"carry"
    return check
