"""Counterfactual envelopes for archived first edges. No dispatch or occupancy clearing."""
import cv2
import numpy as np
from phase09_tamp import segment_distance


def envelopes(scene,edge,clouds):
    """One row per tested obstacle. Retain the same margin, uncertainty and payload test."""
    target=next(x for x in scene.objects if x.key==edge["key"])
    origin=np.asarray(target.position)
    theta=edge["angle"]
    unit=np.array([np.cos(theta),np.sin(theta)])
    pads=origin+np.linspace(-.028,.038,67)[:,None]*unit
    # Independent 1 mm samples. Subtract half a stride to lower-bound segment clearance.
    for obj in scene.objects:
        if obj.key==target.key or obj.support=="hand":
            continue
        pts=clouds[obj.key]
        margin=obj.uncertainty+target.uncertainty+.012
        dist=min(segment_distance(obj.position,pads[0],pads[-1])-.010,
                 np.linalg.norm(origin-obj.position)-target.radius)-margin-obj.radius
        row=dict(key=target.key,other=obj.key,axis=edge["axis"],angle=theta,points=len(pts),
                 bound_mm=obj.radius*1000,margin_mm=margin*1000,disc_mm=dist*1000)
        if len(pts)>=5 and np.isfinite(pts).all():
            xy=pts[:,:2].astype("f")
            lo,hi=xy.min(0),xy.max(0)
            shapes={"aabb":np.array([lo,[lo[0],hi[1]],hi,[hi[0],lo[1]]],dtype="f"),
                    "obb":cv2.boxPoints(cv2.minAreaRect(xy)),"hull":cv2.convexHull(xy)}
            for name,contour in shapes.items():
                def gap(p):
                    return -cv2.pointPolygonTest(contour,tuple(map(float,p)),True)
                row[name+"_mm"]=1000*(min(min(map(gap,pads))-.0105,gap(origin)-target.radius)-margin)
            # Observed surface, not a solid reconstruction. Do not infer free space behind points.
            from scipy.spatial import cKDTree
            for name,x,r in [("cloud",pts,0.),("voxel",(np.unique(np.floor(pts/.004),axis=0)+.5)*.004,.002*np.sqrt(3))]:
                tree=cKDTree(x)
                z=target.height/2+.004
                finger=tree.query(np.c_[pads,np.full(len(pads),z)])[0].min()-.0105
                held=tree.query(np.r_[origin,target.height/2])[0]-target.radius
                row[name+"_mm"]=1000*(min(finger,held)-r-margin)
        yield row
