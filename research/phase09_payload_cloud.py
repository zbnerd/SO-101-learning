"""Exact legacy foreground candidates with pixel lineage, no scene labels."""
import numpy as np
import phase09_carry_bin as bins


def regions(packet,b):
    xyz,blank,mask = bins.cloud(packet)
    z = xyz[...,2]
    for band in (mask & (z>.058),mask & (z>.009) & (z<=.058)):
        for region in bins.cam.policy.ins.components(band):
            pts = xyz[region]
            if len(pts)<8:
                continue
            h = np.percentile(pts[:,2],98)
            top = pts[pts[:,2]>=h-.002]
            if len(top)<5:
                continue
            low,high = top[:,:2].min(0),top[:,:2].max(0)
            if np.max(high-low)<.017:
                continue
            xy,r = (high+low)/2,(high-low)/2+.004
            if h>b.height+.003 or np.any(abs(xy-b.center)+r>b.outer.max()*.78):
                yield region,pts,(xy,r,h)


def held(pl):
    _,c,_,_ = pl.boxes(pl.state.q)
    return c[-1],pl.p.d.body("gripper").xmat.reshape(3,3)@pl.rotation,pl.half

# 1.67 mm worst development surface error, 0.15 mm depth noise. No arm-centred deletion.
TOL = .0025


def explain(xyz,fg,reference,center,R,half):
    surface = (xyz-center)@R
    error = abs(surface)-half
    # A point must be consistent with the surface of the grasp estimate, not just nearby.
    payload = fg & (abs(error.max(axis=-1))<=TOL)
    # The legacy foreground already requires a 2 mm lead over the empty arm.
    # Only non-foreground returns can agree with the tighter calibrated FK envelope.
    arm = (reference[...,2]>.002) & (np.linalg.norm(xyz-reference,axis=2)<=.0008)
    return arm,payload


def screen(packet,b,estimate,valid=True):
    """Retain ambiguous components intact. Unknown and missing rays never clear a warning."""
    z,_ = packet[0]["top"]
    if not valid or not np.isfinite(z).all() or (z<=0).any():
        return None
    xyz,ref,fg = bins.cloud(packet)
    arm,payload = explain(xyz,fg,ref,*estimate)
    raw,kept = [],[]
    removed = np.zeros_like(fg)
    for region,_,box in regions(packet,b):
        raw.append(box)
        if payload[region].all():
            removed |= region
        else:
            kept.append(box)
    # Veto unexplained foreground even below the original component-size threshold.
    from phase09_place_scan import edge
    rim = (abs(edge(xyz,b))<.011)&(xyz[...,2]<=b.height+.003)
    unknown = fg & (xyz[...,2]>.009) & ~payload & ~arm & ~rim
    return dict(raw=raw,kept=kept,removed=removed,arm=arm,mask=payload,fg=fg,xyz=xyz,
                unexplained=unknown,px=int(unknown.sum()))


def decide(views,selected,combined):
    """Each view has veto rights. A single view cannot contradict an external observation."""
    if not views or any(x is None for x in views.values()) or selected not in views:
        return "invalid",[]
    boxes = [box for v in views.values() for box in v["kept"]]
    if boxes or any(v["px"] for v in views.values()):
        return "residual",boxes
    if not combined and any(v["raw"] for k,v in views.items() if k!=selected):
        return "other_warning",[]
    return "clear",boxes
