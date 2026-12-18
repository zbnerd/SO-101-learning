"""Post-hoc physics labels. Never used to select a command or stop the live arm."""
import numpy as np

from phase09_lift_control import HOLD, HZ, RISE, arm

MM = 1000.
MIN_HEIGHT, MAX_SLIP, MAX_TURN = 45., 2., 5.


def angle(a, b):
    return np.degrees(np.arccos(np.clip((np.sum(a*b)-1)/2, -1, 1)))


def relative(d):
    obj, wrist = d.body("block"), d.body("gripper")
    world = wrist.xmat.reshape(3, 3).copy()
    return (world.T @ (obj.xpos-wrist.xpos), world.T @ obj.xmat.reshape(3, 3), world)


def label(t, origin):
    """Read positions and contact solution for the same instant (before integration)."""
    m, d = t.m, t.d
    cube = m.body("block").id
    supported = wrong = False
    normal = np.zeros(2)
    tangential = np.zeros(2)
    vertical_n = vertical_f = capacity = 0.
    wrench = np.empty(6)
    for i, pair in enumerate(d.contact.geom):
        bodies = m.geom_bodyid[pair]
        if cube not in bodies:
            wrong |= any(g in t.pads for g in pair)
            continue
        side = int(bodies[1] == cube)
        other = pair[1-side]
        if other not in t.pads:
            supported = True
            continue
        k = t.pads.index(other)
        t.mj.mj_contactForce(m, d, i, wrench)
        c = d.contact[i]
        z = c.frame.reshape(3, 3)[:, 2] * (1 if side else -1)
        normal[k] += wrench[0]
        tangential[k] += np.linalg.norm(wrench[1:3])
        vertical_n += z[0]*wrench[0]
        vertical_f += z[1:] @ wrench[1:3]
        capacity += c.friction[0]*wrench[0]
    start, tcp, (p0, r0, w0) = origin
    p, r, w = relative(d)
    height = d.body("block").xpos[2] - start
    dz = t.tcp()-tcp
    az = d.qacc[m.jnt_dofadr[m.joint("block_free").id]+2]
    return dict(height_mm=MM*height, tcp_mm=MM*dz[2], lateral_mm=MM*np.linalg.norm(dz[:2]),
                tilt_deg=angle(w, w0), slip_mm=MM*np.linalg.norm(p-p0), turn_deg=angle(r, r0),
                left_n=normal[0], right_n=normal[1], left_t=tangential[0], right_t=tangential[1],
                normal_z=vertical_n, tangent_z=vertical_f, limit_n=capacity, az=az,
                load_n=m.body_mass[cube]*(az-m.opt.gravity[2]), free=int(not supported),
                both=int(min(normal)>0), other=int(wrong), v_peak=max(abs(d.qvel[t.va[:5]])),
                a_peak=max(abs(d.qacc[t.va[:5]])))


def classify(data, n, stop, dt, start_mm):
    """data contains every integration state and the endpoint, time zero included."""
    s = {k: np.array([x[k] for x in data]) for k in data[0]}
    h, z = s["height_mm"], s["tcp_mm"]
    boundary = n*arm.h.obj.SUBSTEPS
    eligible = (s["free"] == 1) & (s["both"] == 1) & (h >= MIN_HEIGHT) & (s["other"] == 0)
    lost = s["both"] == 0
    slip = s["slip_mm"] > MAX_SLIP
    turn = s["turn_deg"] > MAX_TURN
    end = min(boundary, len(h)-1)
    air = np.flatnonzero(s["free"])
    returns = np.flatnonzero(np.diff(s["free"]) == -1)+1
    drawdown = (np.maximum.accumulate(h)-h).max()
    drop = bool(air.size and drawdown >= 5)
    # Same strict rejection as validation v1. Keep support bounce distinct from a 5 mm fall.
    fall = bool(returns.size or drop)
    lift = end == boundary and eligible[end] and not (lost[:end+1].any() or
            s["other"][:end+1].any() or (stop and len(h)-1 <= boundary))
    hold_time = max(0, len(h)-1-boundary)*dt
    held = bool(lift and not stop and hold_time >= 2 and eligible[boundary:].all()
                and not (slip.any() or turn.any() or fall))
    # A 9c-style diagnostic at 30Hz, using absolute height via rise plus initial centre.
    k = np.arange(arm.h.obj.SUBSTEPS, len(h), arm.h.obj.SUBSTEPS)
    high = (h[k]+start_mm > 39) & (s["both"][k] == 1)
    legacy = (high[:-2] & high[1:-1] & high[2:]).any()
    a = dict(lift=int(lift), hold=int(held), hold_s=hold_time, legacy25=int(legacy),
             steps=len(h)-1, final_mm=h[-1], ascent_mm=h[end], tcp_end_mm=z[end],
             lateral_max=s["lateral_mm"].max(), tilt_max=s["tilt_deg"].max(),
             tcp_error_mm=np.hypot(s["lateral_mm"][end], z[end]-MM*RISE),
             slip_max=s["slip_mm"].max(), turn_max=s["turn_deg"].max(),
             slip=int(slip.any()), rotated=int(turn.any()), drop=int(drop),
             recontacts=len(returns), drawdown_mm=drawdown,
             lost_samples=int(lost.sum()), wrong_contact=int(s["other"].any()),
             max_n=max(s["left_n"].max(), s["right_n"].max()),
             min_n=min(s["left_n"].min(), s["right_n"].min()),
             max_v=s["v_peak"].max(), max_a=s["a_peak"].max(),
             max_load_n=s["load_n"].max(), max_az=s["az"].max())
    if air.size:
        a["release_tcp_mm"] = z[air[0]]
        if returns.size:
            a.update(recontact_mm=h[returns[0]], recontact_s=dt*returns[0])
        residual = abs(s["normal_z"]+s["tangent_z"]-s["load_n"])
        a["balance_max_n"] = residual[air].max()
    for target in (5, 10):
        where = np.flatnonzero(z >= target)
        if where.size:
            i = where[0]
            a[f"free{target}"] = int(s["free"][i])
            a[f"rise{target}_mm"] = h[i]
    if hold_time:
        a["hold_min_mm"] = h[boundary:].min()
        for key in ("left_n", "right_n", "left_t", "right_t", "normal_z",
                    "tangent_z", "limit_n", "load_n"):
            a["mean_"+key] = s[key][boundary:].mean()
    a["result"] = stop or ("drop" if drop else "recontact" if fall else "lift_failure" if not lift else
                           "slip" if slip.any() else "rotation" if turn.any() else
                           "held" if held else "hold_failure")
    return a
