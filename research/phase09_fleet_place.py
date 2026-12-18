"""Independent registered flat-top profiles. Keep 9l/9m load, contact and command limits."""

from copy import copy
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial import ConvexHull

import phase09_place_task as task
from phase09_place_task import arm, fb, motion, scan, bins
from phase09_fsm_core import Stop
from phase09_fsm_home import return_home
from phase09_withdraw_policy import Integrated, MultiStart
from phase09_withdraw_fusion import fusion
from phase09_withdraw_motion import path
from phase09_withdraw_sweep import safe, sat
from phase09_fleet_policy import Label
from phase09_payload_motion import clear


def refine(t, r, anchor, seed):
    # Independent high-resolution return over the already tracked, isolated footprint.
    _, depth, cam = bins.cam.scene.four.sense(t.mj, t.m, t.d, t.opts, r)
    z = depth + np.random.default_rng([seed, 741]).normal(0, 0.00015, depth.shape)
    top = anchor.item.top
    y, x = np.nonzero(abs(z - (cam.origin[2] - top[2])) < 0.002)
    pts = cam.origin + cam.rays(np.c_[x, y]) * z[y, x, None]
    pts = pts[np.linalg.norm(pts[:, :2] - top[:2], axis=1) < 0.032]
    if len(pts) < 90:
        raise Stop("sparse_top")
    _, _, center = arm.geo.axes(pts[:, :2])
    if np.linalg.norm(center - top[:2]) > 0.004:
        raise Stop("profile_disagrees")
    anchor.xyz = pts
    anchor.pixel_pitch = 2 * (cam.origin[2] - top[2]) * np.tan(np.deg2rad(cam.fovy / 2)) / depth.shape[0]


def footprint(obs, goal):
    pts = obs.xyz[:, :2]
    local = pts @ scan.rotation(goal.yaw)
    long = np.ptp(local[:, 1]) + obs.pixel_pitch
    return np.array([goal.width, long, goal.top])


class ShapePlanner(MultiStart):
    def __init__(self, p, state, closed, goal, b, boxes, dims):
        super().__init__(p, state, closed, goal, b, boxes)
        arm.pose(p, closed.q)
        grip = p.d.body("gripper")
        self.local = grip.xmat.reshape(3, 3).T @ (np.r_[goal.xy, dims[2] / 2] - grip.xpos)
        self.half = dims / 2
        self.payload_margin = self.pad_margin + 0.002 + np.linalg.norm(self.half) * np.sin(np.deg2rad(5))
        _, c, e, _ = self.boxes(state.q)
        self.goal_xy = b.center - (c[-1] - self.tcp)[:2]
        self.below = max(
            self.tcp[2] - c[-1, 2] + e[-1, 2] + self.payload_margin,
            self.tcp[2] - np.min((c[:-1, 2] - e[:-1, 2])[self.mount]) + self.pad_margin,
        )
        self.z_safe = max(b.height, self.sizes[:, 2].max() * 2) + self.below
        self.link_clear = clear


def fit(clouds, prior, dims, cylinder):
    # A round disk and a rectangular top have different area and radial support.
    _, b = scan.measure(clouds, prior, True)
    if b is None:
        return None
    points = np.vstack(clouds)
    p = points[scan.edge(points, b) > 0.009]
    surface = p[abs(p[:, 2] - b.floor - dims[2]) < 0.0018]
    if len(surface) < 18:
        return None
    xy = surface[:, :2]
    center, sides, angle = cv2.minAreaRect(xy.astype(np.float32))
    center = np.asarray(center)
    if cylinder:
        center, radius = cv2.minEnclosingCircle(xy.astype(np.float32))
        center = np.asarray(center)
        if abs(2 * radius - dims[0]) > 0.005:
            return None
    if np.max(abs(np.sort(sides) - np.sort(dims[:2]))) > 0.005:
        return None
    area = np.prod(dims[:2]) * (np.pi / 4 if cylinder else 1.0)
    if not 0.65 * area <= ConvexHull(xy).volume <= 1.25 * area:
        return None
    bound = np.linalg.norm(dims[:2]) / 2
    if scan.edge(center, b) < bound + 0.006:
        return None
    raised = p[(p[:, 2] > b.floor + 0.003) & (p[:, 2] < b.height + 0.004)]
    if np.any(np.linalg.norm(raised[:, :2] - center, axis=1) > bound + 0.004):
        return None
    return np.r_[center, np.median(surface[:, 2]) - dims[2] / 2]


def seen_top(t, r, pl, b, seed):
    wrist, yaw = arm.pose(pl.p, t.d.qpos[t.qa])
    n = t.d.geom_xmat[t.pads[0]].reshape(3, 3)[:2, 0].copy()
    n *= np.sign(n @ arm.geo.direction(yaw)) / np.linalg.norm(n)
    R = scan.rotation(np.arctan2(n[1], n[0]))
    initial = t.d.geom_xpos[t.pads[0], :2] + n * (t.m.geom_size[t.pads[0], 0] + pl.half[0] + 0.00025)
    points = np.vstack(scan.depths(t, r, seed, 8))
    local = (points[:, :2] - initial) @ R
    near = (abs(local) < pl.half[:2] + 0.003).all(1)
    near &= abs(points[:, 2] - b.floor - 2 * pl.half[2]) < 0.0013
    if near.sum() < 12:
        raise Stop("withdraw_sparse")
    bounds = np.percentile(local[near], [1, 99], axis=0)
    if not (np.diff(bounds, axis=0) > 0.015).all() or np.linalg.norm(bounds.mean(0)) >= 0.005:
        raise Stop("withdraw_views")
    xy = initial + R @ np.clip(bounds.mean(0), [-0.00025, -0.002], [0.001, 0.002])
    return dict(n=n, R=R, xy=xy)


def shape_sweep(pl, b, state, u, scene):
    """Reuse the 9l safety inequalities over measured OBB dimensions at 600 Hz."""
    p = pl.p
    m, mj = p.m, p.mj
    d = copy(p.d)
    ua = p.empty[-1][1]
    va = m.jnt_dofadr[m.actuator_trnid[ua, 0]]
    d.qpos[p.qa], d.qvel[va], d.qacc_warmstart[va], d.ctrl[ua] = (
        state.q,
        state.velocity,
        state.warm,
        state.ctrl,
    )
    mj.mj_forward(m, d)
    xyz = np.r_[scene["xy"], b.floor + pl.half[2]]
    R = np.eye(3)
    R[:2, :2] = scene["R"]
    ids = p.pads + [int(x) for x in pl.robot[pl.mount] if x not in p.pads]
    frames = []
    for cmd in u:
        prev = d.ctrl[ua].copy()
        for j in range(20):
            d.ctrl[ua] = prev + (cmd - prev) * ((j + 1) / 20)
            mj.mj_step(m, d)
            if d.ncon or d.warning.number.any():
                raise Stop("withdraw_self")
            frames.append(np.column_stack((d.geom_xpos[ids], d.geom_xmat[ids])))
    v = np.array(frames)
    speed = np.linalg.norm(np.diff(v[:, :2, :3], axis=0), axis=2)
    bound = speed + max(np.linalg.norm(m.geom_size[k]) for k in p.pads) * np.linalg.norm(
        np.diff(v[:, :2, 3:], axis=0), axis=2
    )
    left, right = [
        sat(v[:, i, :3], v[:, i, 3:].reshape(-1, 3, 3), m.geom_size[k], xyz, R, pl.half) * 1000
        for i, k in enumerate(p.pads)
    ]
    wall = floor = shell = np.inf
    for i, k in enumerate(ids):
        vertices = motion.points_for(p, k)
        if len(vertices) > 16:
            vertices = vertices[ConvexHull(vertices).vertices]
        for a in range(0, len(v), 100):
            part = v[a : a + 100, i]
            points = vertices @ part[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1) + part[:, None, :3]
            z = points[:, :, 2]
            floor = min(floor, z.min() - b.floor)
            low = points[z < b.height + 0.008 + b.uncertainty]
            if len(low):
                wall = min(wall, scan.edge(low, b).min())
            if i >= 2:
                local = (points - xyz) @ R
                gap = (np.maximum(local.min(1), -local.max(1)) - pl.half).max(1)
                shell = min(shell, gap.min())
    return dict(
        proxy_alarm=0,
        loss=left[0] - left.min(),
        pred_right=right.min(),
        pred_body=shell * 1000,
        late_gap=left[420:].min(),
        step_bound=bound.max() * 1000,
        floor_mm=floor * 1000,
        wall_mm=1000 * (wall - 0.008 - b.uncertainty),
    )


class Guard(Integrated):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def planner(self, *args):
        self.instance = ShapePlanner(*args, self.dims)
        return self.instance

    def exit(self, t, r, pl, b, original, record):
        state = fb.Robot.read(t)
        scene = seen_top(t, r, pl, b, record["seed"])
        u, why = path(pl.p, state, "D", scene, original)
        if u is None:
            return None, why
        why, _ = motion.check(pl, b, state, u, "withdraw")
        if why != "clear":
            return None, why
        gaps = shape_sweep(pl, b, state, u, scene)
        record.update(gaps)
        if not safe(gaps):
            return None, "margin"
        return u, "ready"


class GeometryJudge(task.Judge):
    """Only this scorer knows the task body's ID and exact post-hoc shape."""

    def __init__(self, t, kind, request):
        self.tag = Label(t, request)
        super().__init__(self.tag, kind)
        self.index = t.m.geom(request + "_shape").id
        for i, label in enumerate(self.ids):
            if label == "payload":
                self.ids[i] = "obstacle"
        self.ids[self.index] = "payload"
        size = t.m.geom_size[self.index]
        self.bounds = size if request != "can" else size[[0, 0, 1]]

    def sample(self, t, stage, f, load, final):
        super().sample(self.tag, stage, f, load, final)

    def finish(self, rec):
        # The circumscribed prism bounds the entire cylinder for all orientations.
        import phase09_place_audit as audit_place

        with patch.object(audit_place, "CORNERS", motion.SIGNS * self.bounds):
            self.score(self.tag, rec)


def seating(a, dims):
    tape, rec = a.tape, a.rec
    before = [f["floor_n"] for f in tape.frames if f["stage"] == "transfer"]
    after = [f for f in tape.frames if f["stage"] == "settle"]
    if len(after) != 60:
        raise Stop("missing_samples")
    rec.update(
        fusion(
            before[-30:],
            np.array([f["floor_n"] for f in after]),
            rec["vision"],
            min(x["jaw"] for x in after),
            [max(x[k] for x in after) for k in ("left", "right")],
        )
    )
    # Keep the 9l height tolerance. Use the observed pre-grasp top, compensated
    # for the fixture's documented 0.5 mm spawn clearance and reference bias.
    error = rec.get("vision_z", np.nan) - rec["arr_floor"] + dims[2] / 2 - (dims[2] - 0.0005 - 0.00007)
    rec["height_err_mm"] = 1000 * error
    if not rec["stable"] or not abs(error) <= 0.00025:
        raise Stop("support_uncertain")
    a.c.occupancy, a.c.grasp = "one_confirmed", "detached"
    a.observed(placed=rec["vision_z"], delta=rec["delta"])


def finish(a, goal, closed):
    t, r, p, rec = a.t, a.r, a.p, a.rec
    a.go("VERIFY_DESTINATION")
    while True:
        packet, (b, why) = bins.observe(t, r, a.seed, 401 + a.c.retries["VERIFY_DESTINATION"])
        if bins.consistent(a.first, b):
            if np.linalg.norm(a.first.center - b.center) > 0.004:
                raise Stop("destination_changed")
            break
        a.again("destination_lost")
    a.observed(bin=b)
    a.second = b
    a.judge = GeometryJudge(t, b.name, a.request)
    dims = a.dims
    shape = a.request != "block"
    if shape:
        a.guard = Guard(dims)
    descend = motion.descent
    seated = scan.seated

    def lower(p, state, end, frames=84):
        if frames == 84 and shape:
            end = end.copy()
            end[2] += (dims[2] - 0.0285) / 2
        # Prevent any trim moving deeper than the original tolerance.
        elif shape and end[2] < rec["arr_floor"] + 0.0178 + (dims[2] - 0.0285) / 2:
            return None
        return descend(p, state, end, frames)

    def scan_top(clouds, prior, width):
        if shape:
            return fit(clouds, prior, dims, a.request == "can")
        return seated(clouds, prior, width)

    rec.update(method="B", release="B", floor_mode="depth", seed=a.seed)
    with patch.object(motion, "descent", lower), patch.object(scan, "seated", scan_top):
        why = task.execute(t, r, p, (a.first, b, packet, goal, closed), rec, a.judge, a.guard, manager=a)
    if why not in ("confirmed", "uncertain_view"):
        raise Stop(why)
    if shape:
        seating(a, dims)
    else:
        a.confirm()
    rec["verified"] = 1
    a.go("RETURN_HOME")
    return_home(a)
    a.go("CHECK_REMAINING_TASKS")
    a.c.completed.append(a.c.task)
    a.enter("COMPLETE", a.sim, "single_job")
