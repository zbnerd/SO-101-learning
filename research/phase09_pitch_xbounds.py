"""9x. Sensor-only support functions. No simulator, fixture or episode keys."""
import numpy as np


def trusted(b):
    values=np.r_[b.center,b.outer,b.yaw,b.height,b.uncertainty,b.coverage]
    return bool(np.isfinite(values).all() and b.status=="clear" and b.coverage>=.96
                and b.name in ("round_bin","square_bin") and .043<b.height<.055
                and np.all(np.asarray(b.outer)>.17) and max(b.outer)<.223 and .004<=b.uncertainty<=.01)


def support(b):
    # Enclose BOTH registered destinations for every allowed rotation, including unseen walls.
    # |cos(theta)| <= 1 and |sin(theta)| <= sin(.12), regardless of a classifier mistake.
    angle=np.arange(16)*np.pi/8
    axes=np.stack((np.cos(angle),np.sin(angle)))
    a,c=np.abs(axes)
    square=.104*a+.091*c+np.sin(.12)*(.104*c+.091*a)
    nominal=np.maximum(square,.105)
    phi=angle-b.yaw
    observed=(np.abs(np.cos(phi))*b.outer[0]+np.abs(np.sin(phi))*b.outer[1])/2
    if b.name=="round_bin":
        observed=np.full(16,max(b.outer)/2)
    return axes,np.maximum(nominal,observed)+b.uncertainty+.004


def regular(x,points,front,prior):
    """Non-dispatch multibody features. Keep the catalog and sampled envelope separately."""
    center=np.asarray(x.position)
    xyz=np.asarray(points)
    other=np.asarray(front)
    scatter=np.asarray(x.history,dtype=float)
    drift=np.linalg.norm(scatter[:,:2]-center,axis=1).max() if len(scatter) else 0.
    measured=np.linalg.norm(xyz[:,:2]-center,axis=1).max() if len(xyz) else x.radius
    density=min(1.,len(xyz)*.004**2/max(np.pi*prior**2,1e-9))
    spread=np.linalg.norm(np.median(other[:,:2],axis=0)-center) if len(other) else prior
    extra=.00045+.001+drift+prior*(1-x.confidence)+.002*(1-density)+min(.004,spread)
    complete=x.visible and len(scatter)>=3 and density>=.5 and len(other)>=2 and drift<=.004
    adaptive=max(prior,measured)+extra
    if not complete:
        adaptive=max(adaptive,x.radius+extra)
    return dict(density=density,front_points=len(front),points=len(points),drift=drift,
                spread=spread,extra=extra,complete=bool(complete),adaptive=adaptive)


def reliable(width,center,estimate,origin,known=True):
    vals=np.r_[width,center,estimate,origin]
    return bool(known and np.isfinite(vals).all() and abs(width-.028)<=.004 and
                .024<=estimate<=.032 and np.linalg.norm(np.subtract(center,origin))<=.004)
