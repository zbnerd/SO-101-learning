"""Build a world model only from the tracker and camera data. No actuator imports."""
import numpy as np
from phase09_tamp import Body, Scene

BUFFERS=((.205,.04),(.135,.165),(.076,.193),(.19,-.035),(.112,.125))
SUPPORTED=("block","can","brick")


def world(items,history,bin_est,points,orphan,request,permissions):
    seen=[]
    for x in items:
        if x.class_name.endswith("_bin"):
            continue
        known=x.uncertainty_mm is not None and x.status=="visible" and x.streak>=3 and x.confirmed
        seen.append(Body(str(x.object_id),x.class_name,tuple(x.position[:2]),
               float(np.linalg.norm(x.dimensions[:2]))/2,float(x.top[2]),float(x.orientation or 0),
               float(x.confidence),float(x.uncertainty_mm or 0)/1000,known,x.class_name in permissions,
               x.class_name in SUPPORTED,x.class_name in request,history=tuple(history.get(x.object_id,()))))
    required=all(sum(x.kind==k for x in seen)==request.count(k) for k in set(request))
    valid=bin_est is not None and bin_est.status=="clear" and required and not orphan and len(seen)==len(items)-1
    slots=[]
    for pos in BUFFERS:
        on=points[np.linalg.norm(points[:,:,:2]-pos,axis=2)<.046]
        if len(on)>=280 and np.isfinite(on).all() and abs(on[:,2]).max()<.002:
            slots.append(pos)
    return Scene(tuple(seen),tuple(bin_est.center) if bin_est is not None else (),tuple(slots),bool(valid))
