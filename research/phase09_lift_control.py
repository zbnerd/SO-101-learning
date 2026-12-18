"""9j control. No ground-truth cube pose, ID, mass, friction or post-hoc qualifications."""
import numpy as np

import phase09_pinch as arm

RISE = .050
HZ = 30
HOLD = 2 * HZ


def admission(status, samples, before, width):
    """Rows are measured gap (mm), left/right pad normal loads (N)."""
    if status != "finished" or len(samples) < 3:
        return "incomplete"
    x = np.asarray(samples)
    if not np.isfinite(x).all() or not np.isfinite([before, width]).all() or (x < 0).any():
        return "invalid"
    if x[:, 1:].max() > arm.FORCE_MAX:
        return "excessive_force"
    decision = arm.verdict(samples, before, width)
    if decision == "bilateral_candidate":
        return decision
    tail = x[-3:, 1:] >= arm.TOUCH
    if not tail.any():
        return "empty" if decision == "empty" else "no_contact"
    if tail.all(axis=0).sum() == 1 and tail.any(axis=0).sum() == 1:
        return "unilateral"
    return "unstable"


def monitor(force, alarm, warning, jaw_change):
    """Instantaneous simulated pad loads, non-pad collision switch and jaw encoder."""
    if warning or not np.isfinite([*force, jaw_change]).all():
        return "invalid"
    if alarm:
        return "collision"
    if max(force) > arm.FORCE_MAX:
        return "excessive_force"
    if max(force) < arm.TOUCH:
        return "grip_loss"
    if min(force) < arm.TOUCH:
        return "unilateral"
    if abs(jaw_change) > .020:
        return "suspect_slip"
    return ""


def vertical(p, state, target, seconds):
    """Start FK at encoder angles. Carry the loaded servo offset through the trajectory."""
    q = state.q.copy()
    x, yaw = arm.pose(p, q)
    if np.linalg.norm(x - state.tcp) > 1e-6:
        return None, "fk"
    tilt = np.pi/2 - sum(q[1:4])
    offset = state.ctrl[:5] - state.q[:5]
    commands = []
    for f in arm.ramp(round(seconds * HZ)):
        q = arm.solve(p, q, x + [0., 0., RISE*f], yaw, state.q[5], tilt)
        if q is None:
            return None, "ik"
        # Do not command the measured, already deflected jaw angle.
        commands.append(np.r_[q[:5] + offset, state.ctrl[5]])
    u = np.vstack([commands, np.tile(commands[-1], (HOLD, 1))])
    return u, arm.preview(p, state, u, target, closing=True)
