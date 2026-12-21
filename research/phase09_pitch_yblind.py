"""Phase 9y-b/g. Kaggle CPU, HOME diagnosis. Never dispatch a LOOK or return a command."""

from copy import copy
import hashlib
import json
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def margins(pos, rot, box, axes, bound):
    """Reproduce clear()'s AABB supports, then tighten only the bin projection in shadow."""
    lower = pos[:, 2] + (rot[:, 2]*box[:, :3] - abs(rot[:, 2])*box[:, 3:]).sum(1)
    xy = (pos + np.einsum("ijk,ik->ij", rot, box[:, :3]))[:, :2]
    ext = np.einsum("ijk,ik->ij", abs(rot), box[:, 3:])[:, :2]
    sep = (xy @ axes - ext @ abs(axes) - bound).max(1)
    cube = .172 - .020 - np.linalg.norm(abs(xy) + ext, axis=1)
    # Support of each oriented geom box along each of the same sixteen sensor axes.
    support = np.einsum("gjk,gj->gk", abs(np.einsum("gij,ik->gjk", rot[:, :2], axes)), box[:, 3:])
    narrow = (xy @ axes - support - bound).max(1)
    return np.maximum(sep, lower-.050), np.maximum(cube, lower-.029), np.maximum(narrow, lower-.050)


def projected_extent(rotation, size, axes, kind):
    """Teacher only. Half support of a rotated bin panel or cylindrical floor."""
    projection = rotation[:2].T @ axes
    if kind == "box":
        return size @ abs(projection)
    if kind == "cylinder":
        return size[0]*np.linalg.norm(projection[:2], axis=0) + size[1]*abs(projection[2])
    raise ValueError("Unsupported destination geometry")


def visibility(cam, ref, xyz):
    """Visibility proxy limited to FOV and occlusion by the calibrated empty rig."""
    h, w = ref.shape
    x, y, z = ((xyz - cam.origin) @ cam.rotation).T
    focal = .5*h/np.tan(np.deg2rad(cam.fovy/2))
    v = np.zeros(len(z), bool)
    ix = np.flatnonzero(z < -1e-6)
    col = np.rint(.5*(w-1) - x[ix]*focal/z[ix]).astype(int)
    row = np.rint(.5*(h-1) + y[ix]*focal/z[ix]).astype(int)
    ok = (0 <= col) & (col < w) & (0 <= row) & (row < h)
    idx = ix[ok]
    v[idx] = ref[row[ok], col[ok]] > -z[idx]
    return v


def coverage(before, after, target, rim, radians, seconds):
    # Separate added from lost cells. No presumed occupancy or permission from empty renders.
    added = after & ~before
    def share(area, mask):
        return float((area & mask).sum()/max(1, area.sum()))
    gain = share(target, added) + share(rim, added)
    return dict(cells=len(after), visible_before=int(before.sum()), visible_after=int(after.sum()),
                added=int(added.sum()), lost=int((before & ~after).sum()),
                cube_visible=share(target, after), bin_visible=share(rim, after),
                gain=gain, score=gain/(1 + seconds + radians))


def nominate(rows):
    """One positive-gain option per modality. No authorization of robot movements."""
    for row in rows:
        row["proposed"] = 0
    for kind in ("arm", "virtual"):
        options = [x for x in rows if x["kind"] == kind and x["eligible"] and x["score"] > 0]
        if options:
            max(options, key=lambda x: x["score"])["proposed"] = 1


def arm_paths(motion, state):
    for yaw in (-1.4, 1.4, -.35, .35, -.7, .7):
        yield f"yaw_{yaw:+g}", motion.yaw_path(state, yaw)
    for name, ds, de in (("shoulder", -.15, 0.), ("elbow", 0., .15), ("retract", -.15, .15)):
        n = len(motion.yaw_path(state, state.ctrl[0]+.15)) - 7
        alpha = np.r_[motion.arm.ramp(n), np.ones(7)]
        yield name, state.ctrl + alpha[:, None]*[0., ds, de, 0., 0., 0.]


class _Observer:
    """Keep the unmodified preview, intercept calls on a private empty data copy only."""
    def __init__(self, mj, data, qa):
        self.mj, self.data, self.qa = mj, data, qa
        self.ticks = 0

    def __getattr__(self, name):
        return getattr(self.mj, name)

    def mj_step(self, model, data):
        assert data is self.data
        self.ticks += 1
        self.pose = data.qpos[self.qa].copy()
        self.mj.mj_step(model, data)

    def mj_forward(self, model, data):
        assert data is self.data
        self.pose = data.qpos[self.qa].copy()
        self.mj.mj_forward(model, data)


def _evaluate(p, motion, state, commands, packet, support, row):
    mj, m, src, opts, indices = p.empty
    qa, _, lo, hi = indices
    d = copy(src)
    api = _Observer(mj, d, qa)
    detached = SimpleNamespace(empty=(api, m, d, opts, indices))
    begin = perf_counter()
    try:
        gate = motion.preview(detached, state, commands, row, packet)
    except motion.Stop as exc:
        gate = str(exc)
    row.update(gate=gate, checks_600=api.ticks, preview_ms=1000*(perf_counter()-begin),
               eligible=0, supervisor="not_reached")
    if gate not in ("blind_zone", "blind_sweep", "clear", "look_unstable"):
        row["cause"] = gate
        return None
    ids = motion.fb.old.robot_ids(m)
    ids = ids[m.geom_bodyid[ids] != m.body("base").id]
    a, c, n = margins(d.geom_xpos[ids], d.geom_xmat[ids].reshape(-1, 3, 3), m.geom_aabb[ids], *support)
    i = np.minimum(a, c).argmin()
    gap = min(a[i], c[i])
    bad = []
    if not np.isfinite(gap) or d.warning.number.any():
        bad.append("numeric")
    if d.ncon:
        bad.append("empty_contact")
    if not np.all((lo <= d.qpos[qa]) & (d.qpos[qa] <= hi)):
        bad.append("joint_limit")
    if gap <= .008:
        bad.extend(name for name, v in (("bin", a), ("cube_annulus", c)) if v.min() <= .008)
    if not bad and gate == "look_unstable":
        bad.append("unsettled")
    row.update(cause="|".join(bad), blocking_link=m.body(int(m.geom_bodyid[ids[i]])).name,
               blocking_geom=int(ids[i]), blocking_envelope="bin" if a[i] <= c[i] else "cube_annulus",
               gap_mm=1000*gap, residual_mm=1000*gap-8, bin_gap_mm=1000*a.min(),
               annulus_gap_mm=1000*c.min(), obb_gap_mm=1000*np.minimum(n, c).min(),
               bin_allowance_mm=4, inspected_q=json.dumps(api.pose.tolist()),
               elapsed_preview_s=api.ticks*m.opt.timestep,
               warnings=int(d.warning.number.sum()), empty_contact=int(d.ncon))
    if gate == "clear":
        core = motion.core
        robot = (state.q, state.velocity, state.ctrl)
        context = core.Context(task="shadow", state="LOOK", observation={"frame": 0}, robot=robot, stamp=0.)
        # Discard the local token. No live FSM or dispatcher receives this object.
        with patch.object(core, "MOVES", core.MOVES | {"LOOK"}):
            try:
                core.Supervisor(lo, hi).approve(context, commands, True, 0., robot)
                row.update(supervisor="dry_pass", eligible=1)
            except core.Stop as exc:
                row["supervisor"] = str(exc)
    # mj_step advances qpos after evaluating geometry. Use the pose evaluated by the preview.
    return api.pose, (d.geom_xpos[ids], d.geom_xmat[ids].reshape(-1, 3, 3), m.geom_aabb[ids])


def _distance(t, shape, pose=None):
    """Teacher only. Query actual task geometry against the inspected pose, without stepping."""
    from phase09_sight_motion import fb
    m = t.m
    d = copy(t.d)
    ids = fb.old.robot_ids(m)
    ids = ids[m.geom_bodyid[ids] != m.body("base").id]
    if pose is not None:
        d.qpos[t.qa] = pose
        t.mj.mj_fwdPosition(t.m, d)
    pairs = []
    for name in ("block", shape):
        for b in t.geoms[name]:
            if m.geom_contype[b] or m.geom_conaffinity[b]:
                for a in ids:
                    dist = t.mj.mj_geomDistance(m, d, int(a), int(b), 2., None)
                    pairs.append((dist, int(a), int(b), name))
    distance, a, b, name = min(pairs)
    return dict(actual_mm=1000*distance, actual_link=m.body(int(m.geom_bodyid[a])).name,
                actual_geom=a, actual_obstacle=name, actual_obstacle_geom=b,
                actual_bin_mm=1000*min(x[0] for x in pairs if x[3] == shape),
                actual_cube_mm=1000*min(x[0] for x in pairs if x[3] == "block"))


def _bin_bound(t, shape, axes):
    bounds = []
    kind = {int(t.mj.mjtGeom.mjGEOM_BOX): "box", int(t.mj.mjtGeom.mjGEOM_CYLINDER): "cylinder"}
    for j in t.geoms[shape]:
        key = kind.get(int(t.m.geom_type[j]))
        if key is None:
            return None
        ext = projected_extent(t.d.geom_xmat[j].reshape(3, 3), t.m.geom_size[j], axes, key)
        bounds.append(t.d.geom_xpos[j, :2] @ axes + ext)
    return np.max(bounds, axis=0)


def _teacher(t, r, scene, seed, audit, rows, poses, support):
    # This stage runs only after all proposals have been fixed.
    ids, truth = audit.frame_truth(t, r, scene)
    dest = audit.h.OUT/"yblind_teacher"
    dest.mkdir(exist_ok=True)
    path = dest/f"{seed}.npz"
    masks = {"geom_id": ids}
    for k, (seen, full, _) in truth.items():
        masks[k] = seen
        masks[k+"_without_arm"] = full
    with path.open("xb") as f:
        np.savez_compressed(f, **masks)
    home = _distance(t, scene.shape)
    exact = _bin_bound(t, scene.shape, support[0]) if support else None
    for row in rows:
        if row["candidate"] == "top":
            row.update(mask_path=f"yblind_teacher/{path.name}", mask_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for label, name in (("cube", "block"), ("bin", scene.shape)):
                seen, full, lost = truth[name]
                row[label+"_hidden_pixels"] = int((full & ~seen).sum())
                row[label+"_self_occ"] = lost if full.any() else None
        row.update(home_mm=home["actual_mm"], home_link=home["actual_link"],
                   home_obstacle=home["actual_obstacle"], initial_contacts=int(t.d.ncon))
        key = row["candidate"]
        if row["gate"] == "blind_zone":
            row.update(home)
        elif poses.get(key) is not None:
            row.update(_distance(t, scene.shape, poses[key][0]))
        if row["gate"] in ("blind_zone", "blind_sweep"):
            # Teacher-only attribution. All shadow margins retain the full 8 mm threshold.
            geometry = poses[key][1]
            axes, bound = support
            no_pad, cube, _ = margins(*geometry, axes, bound-.004)
            row["shadow_without_4mm"] = 1000*np.minimum(no_pad, cube).min()
            if exact is not None:
                a, _, o = margins(*geometry, axes, exact+.004)
                row.update(rim_excess_mm=1000*(bound-.004-exact).max(),
                           rim_deficit_mm=1000*max(0., (exact-bound).max()),
                           teacher_bin_aabb_mm=1000*np.minimum(a, cube).min(),
                           teacher_bin_obb_mm=1000*np.minimum(o, cube).min())
            d = row["actual_mm"]
            row["reference"] = ("interference" if d <= 0 else "within_margin" if d <= 8 else
                                "conservative_at_pose" if set(row["cause"].split("|")) <= {"bin", "cube_annulus"}
                                else "other_veto")


def probe(args, item):
    """One frozen HOME. Return per-view diagnostic rows including post-hoc teacher fields."""
    import phase09_gates_probe as audit
    from phase09_gates_control import aligned, motion, view, VETO

    t, r, p, _ = args
    scene = audit.layout(item)
    seed = int(item["seed"])
    t.configure(seed, False)
    t.place(scene.props(audit.cam.scene.prop))
    initial = t.d.qpos.copy(), t.d.qvel.copy(), t.d.ctrl.copy()
    state = motion.fb.Robot.read(t)
    keys = view.SETS["TSS"]
    packs = view.acquire(t, r, seed, 0, (*keys, "front", "wrist"))
    packet, (_, reason), pts, hidden, _ = packs["top"]
    status = reason
    if not aligned(packet):
        status = "calibration"
    elif status not in VETO:
        if all(aligned(packs[k][0], view.CAMERAS[k]) for k in keys):
            fused, info = view.fuse(packs, keys)
            status = "clear" if fused else info["why"]
        else:
            status = "calibration"
    need = status not in VETO and status not in ("clear", "calibration")
    yaw = view.choose(packet, (-1.4, 1.4))
    rim = pts[(pts[:, 2] > .043) & (pts[:, 2] < .055)]
    try:
        support = motion.envelope(packet)
    except motion.Stop:
        support = None
    # Uniform candidate cells, no fixture coordinates. Heights use the two existing safety caps.
    xy = np.mgrid[-.32:.33:.01, -.42:.43:.01].reshape(2, -1).T
    radial = np.linalg.norm(xy, axis=1)
    target = xy[(.172 <= radial) & (radial <= .30)]
    region = xy[(xy @ support[0] <= support[1]).all(1)] if support else xy
    xyz = np.vstack((np.c_[target, np.full(len(target), .029)], np.c_[region, np.full(len(region), .050)]))
    cube = np.arange(len(xyz)) < len(target)
    top = packet[0]["top"][1]
    before = visibility(top, packet[1]["top"], xyz)
    base = dict(seed=seed, group=item["group"], scene=item["scene"], shape=scene.shape,
                top_status=reason, fused_status=status, need_turn=int(need), legacy_first=0,
                home_q=json.dumps(state.q.tolist()), rim_returns=len(rim), hidden_pixels=hidden,
                hidden_fraction=hidden/packet[1]["top"].size, required_mm=8, dispatched=0)
    rows, poses = [], {}
    for key, (data, (_, why), _, _, dt) in packs.items():
        after = visibility(data[0]["top"][1], data[1]["top"], xyz)
        row = dict(base, candidate=key, kind="virtual" if key != "top" else "home", gate=why,
                   eligible=int(key != "top" and status != "calibration" and status not in VETO
                                and why not in VETO), capture_ms=dt)
        row.update(coverage(before, after, cube, ~cube, 0., 0.))
        rows.append(row)
    for name, path in arm_paths(motion, state):
        rad = float(np.abs(path[-1]-state.ctrl).sum())
        sec = len(path)/30
        row = dict(base, candidate=name, kind="arm", target_q=json.dumps(path[-1].tolist()),
                   legacy_first=int(need and name == f"yaw_{yaw:+g}"), rad=rad, planned_s=sec)
        poses[name] = _evaluate(p, motion, state, path, packet, support, row)
        ref = t.references(r, path[-1])["top"]
        row.update(coverage(before, visibility(top, ref, xyz), cube, ~cube, rad, sec))
        row["eligible"] = int(row["eligible"] and need)
        rows.append(row)
    nominate(rows)
    _teacher(t, r, scene, seed, audit, rows, poses, support)
    assert t.d.time == 0 and all(np.array_equal(a, b) for a, b in zip(initial, (t.d.qpos, t.d.qvel, t.d.ctrl)))
    return rows
