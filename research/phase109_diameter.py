"""Planar diameter of observed points only. It can disprove a single 24 mm support disc."""
import numpy as np
from scipy.spatial.distance import pdist, cdist

RADIUS = .024
BATCH = 256


def diameter(front,top):
    if any(p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() for p in (front,top)):
        raise ValueError('invalid_depth')
    xy = np.concatenate((front[:,:2],top[:,:2]))
    # Limit temporary storage even if an unexpected object fills the frame.
    longest = 0.
    for i in range(0,len(xy),BATCH):
        a = xy[i:i+BATCH]
        longest = max(longest,float(pdist(a).max(initial=0.)))
        for j in range(0,i,BATCH):
            longest = max(longest,float(cdist(a,xy[j:j+BATCH]).max()))
    return longest


def decision(front,top):
    d = diameter(front,top)
    return dict(front_n=len(front),top_n=len(top),diameter_mm=d*1000,
                status='wide_foreground' if d>2*RADIUS else 'continue_checks')
