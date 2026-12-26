"""Front-depth corroboration for a request to reobserve. Never a pose or class for grasping."""
import numpy as np


def signature(items,name,reason,orphan):
    if orphan or reason not in ('scene','not_observed'):
        return None
    bins = [o for o in items if o.class_name==name and o.status in ('visible','occluded')]
    if len(bins)!=1:
        return None
    if len(items)==1 and reason=='not_observed':
        return 'absent_top'
    if len(items)!=2 or reason!='scene':
        return None
    other, = [o for o in items if o is not bins[0]]
    if other.class_name=='unknown' and other.status=='occluded':
        return 'fragment'
    if other.class_name=='block' and other.status=='uncertain':
        return 'uncertain'
    return None


def outside(packet,center):
    from phase09_scene_view import cloud
    data,refs = packet
    def points(key):
        z,cam = data[key]
        if not np.isfinite(z).all() or not np.isfinite(refs[key]).all():
            raise ValueError('invalid_depth')
        pts = cloud((None,z,None,refs[key],cam))
        return pts[np.linalg.norm(pts[:,:2]-center,axis=1)>.117]
    return points('front'),points('top')


def extent(points,xy):
    if not len(points):
        return 0.
    return float(np.linalg.norm(points[:,:2]-xy,axis=1).max())


def witness(front,top):
    # The entire observed foreground outside the registered bin must fit one small cluster.
    # Use only a geometric proposal. The frozen classifier must still confirm it in both views.
    if any(a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all() for a in (front,top)):
        return None
    cap = front[abs(front[:,2]-.028)<.003]
    if len(cap)<5:
        return None
    xy = (cap[:,:2].min(0)+cap[:,:2].max(0))/2
    for pts in (front,top):
        if len(pts) and (np.any(pts[:,2]>.032) or extent(pts,xy)>.024):
            return None
    return xy


def associated(target,xy,points):
    return (target.class_name=='block' and target.status=='visible' and target.confirmed
            and np.linalg.norm(target.position[:2]-xy)<=.004
            and all(extent(p,target.position[:2])<=.024 for p in points))
