"""Obstruction in the calibrated empty front view, between the camera and table edge."""
import numpy as np

# Fixed table on the camera calibration drawing, in base-frame metres.
XMIN,XMAX,YMAX = -.31,.55,.405


def blocked_pixels(packet):
    data,refs = packet
    z,cam = data['front']
    ref = refs['front']
    if (z.shape!=ref.shape or z.shape!=tuple(cam.shape) or not np.isfinite(ref).all()
            or not np.isfinite(z).all() or np.any(ref<=0) or np.any(z<=0)
            or not np.isfinite(cam.origin).all() or cam.origin[0]<=XMAX or cam.origin[2]<=0):
        raise ValueError('invalid_front')
    y,x = np.indices(ref.shape)
    rays = cam.rays(np.column_stack((x.ravel(),y.ravel())))
    if not np.isfinite(rays).all():
        raise ValueError('invalid_front')
    down = rays[:,2]<0
    rays = rays[down]
    plane = cam.origin-rays*(cam.origin[2]/rays[:,2,None])
    table = (plane[:,0]>=XMIN)&(plane[:,0]<=XMAX)&(abs(plane[:,1])<=YMAX)
    if not table.any():
        raise ValueError('invalid_front')
    points = cam.origin+rays*ref.ravel()[down,None]
    # Empty rays hitting the table face or base are not a screen ahead of the table.
    return int((table & (points[:,0]>XMAX) & (points[:,2]>.05)).sum())
