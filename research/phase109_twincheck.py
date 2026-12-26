"""Pure geometric veto. Empty or invalid support cannot confirm a singleton."""
import numpy as np
from phase109_glimpsefront import extent


def residual(front,top,xy):
    if (np.shape(xy)!=(2,) or not np.isfinite(xy).all() or
            any(p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() for p in (front,top))):
        raise ValueError('invalid_depth')
    if not len(front) and not len(top):
        raise ValueError('no_foreground')
    f,t = extent(front,xy),extent(top,xy)
    return dict(front_mm=1000*f,top_mm=1000*t,front_n=len(front),top_n=len(top),
                status='clear' if max(f,t)<=.024 else 'unexplained_foreground')
