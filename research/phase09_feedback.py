"""Position feedback for the Phase 9h open-gripper experiment. No world labels."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from phase09_clearance import h, interpolate, old, scenes


@dataclass
class Robot:
    q: np.ndarray
    velocity: np.ndarray
    ctrl: np.ndarray
    warm: np.ndarray
    tcp: np.ndarray

    @classmethod
    def read(cls, t):
        d = t.d
        return cls(d.qpos[t.qa], d.qvel[t.va], d.ctrl[t.ua], d.qacc_warmstart[t.va], t.tcp())


def freshness(frame, previous, current, wall_ms):
    if frame <= previous or frame > current:
        return "order"
    if current-frame > 6 or wall_ms > 200:
        return "stale"
    return "fresh"


def associate(previous, current, orphan, gate):
    """All known objects must be accounted for. An ambiguous association cannot retarget the arm."""
    if orphan:
        return "unexplained"
    if len(current) != len(previous) or not current:
        return "count"
    distances = cdist([o.position for o in previous], [o.position for o in current])
    compatible = np.array([[a.class_name == b.class_name for b in current] for a in previous])
    allowed = compatible & (distances <= gate)
    if not (np.all(allowed.sum(0)==1) and np.all(allowed.sum(1)==1)):
        return "ambiguous"
    for item in current:
        if item.status != "visible" or item.uncertainty_mm is None:
            return item.status if item.status != "visible" else "uncertain"
        if not item.confirmed:
            return "unconfirmed"
    for i,j in zip(*linear_sum_assignment(np.where(allowed,distances,np.inf))):
        current[j].object_id = previous[i].object_id
        current[j].streak = previous[i].streak+1
    return "ok"


def safe(planner, state, commands, items):
    """Reproduce the 9g substep checks in a separate robot with measured velocity and joint state."""
    mj, m, d, _, (qa, ua, lo, hi) = planner.empty
    if not len(commands) or not np.all((lo <= commands) & (commands <= hi)):
        return "joint_limit"
    va = m.jnt_dofadr[m.actuator_trnid[ua,0]]
    scenes.reset(mj,m,d,qa,ua,h.sample(0,"empty"))
    d.qpos[qa], d.qvel[va], d.ctrl[ua] = state.q, state.velocity, state.ctrl
    d.qacc_warmstart[va] = state.warm
    mj.mj_forward(m,d)
    assert np.linalg.norm(d.geom_xpos[planner.pads].mean(0)-state.tcp) < 1e-6
    robot = old.robot_ids(m)
    assert len(robot) and items
    bounds = m.geom_aabb[robot]
    centers = np.stack([o.position[:2] for o in items])
    radii = np.array([np.linalg.norm(o.dimensions[:2])/2+.012 for o in items])
    heights = np.array([o.top[2]+.008 for o in items])

    def blocked():
        if d.ncon or d.warning.number.any():
            return True
        axes = d.geom_xmat[robot].reshape(-1,3,3)
        xyz = d.geom_xpos[robot]+np.einsum("ijk,ik->ij",axes,bounds[:,:3])
        extent = np.einsum("ijk,ik->ij",abs(axes),bounds[:,3:])
        near = abs(xyz[:,None,:2]-centers) <= extent[:,None,:2]+radii[None,:,None]
        return np.any(near.all(axis=2) & ((xyz[:,2]-extent[:,2])[:,None] <= heights))
    if blocked():
        return "initial_interference"
    for command in commands:
        d.ctrl[ua] = command
        for _ in range(h.obj.SUBSTEPS):
            mj.mj_step(m,d)
            if blocked():
                return "path"
    mj.mj_forward(m,d)
    return "path" if blocked() else "clear"


def correction(planner, state, estimate, remaining):
    """Position-based feedback. Preserve the via pose, clearance, and at least 22 terminal holds."""
    if remaining < 60:
        return None, "too_late"
    delta = estimate + [0.,0.,.05] - state.tcp
    goal = state.tcp + delta
    controls = []
    for bank, point in zip(planner.models, [goal+[0.,0.,.055],goal], strict=True):
        if bank.kneighbors(point[None])[0].max() > .035:
            return None, "sparse"
        controls.append(np.r_[bank.predict(point[None])[0],.047,h.obj.OPEN])
    via, end = controls
    return np.vstack([interpolate(state.q,via,remaining-50),
                      interpolate(via,end,28),np.tile(end,(22,1))]), "ready"
