"""10k. Guarded placement alternatives. No scene IDs, fixture types or truth inputs."""
from time import perf_counter
from unittest.mock import patch

import numpy as np


def separate(points, b, margin):
    """Extra sufficient planes for the inflated *measured* square prism.

    For each fixed unit normal n, require h_i + k*z_i > 0 for every vertex.
    Solve for a single k >= 0. Recheck the actual normalized inequality.
    """
    if b.name != "square_bin":
        return False
    angle = b.yaw + np.arange(32) * (np.pi / 16)
    axes = np.stack((np.cos(angle), np.sin(angle)))
    a = angle - b.yaw
    radius = (np.abs(np.cos(a)) * b.outer[0] + np.abs(np.sin(a)) * b.outer[1]) / 2
    horizontal = (points[:, :2] - b.center) @ axes - radius - b.uncertainty - .004 - margin
    vertical = points[:, 2] - b.height - margin
    above, below = vertical > 0, vertical < 0
    lo = np.zeros(len(a))
    if above.any():
        lo = np.maximum(lo, (-horizontal[above] / vertical[above, None]).max(axis=0))
    if below.any():
        hi = (-horizontal[below] / vertical[below, None]).min(axis=0)
        k = np.minimum(lo + 1., .5 * (lo + hi))
    else:
        k = lo + 1.
    gap = (horizontal + vertical[:, None] * k).min(axis=0) / np.hypot(1., k)
    return bool(np.any((k >= 0.) & (gap > 1e-8)))


def offsets(center):
    """Base-radial and transverse options inside the observed +/-40 mm floor patch."""
    yield np.zeros(2)
    radius = np.linalg.norm(center)
    if radius < .001:
        return
    x, y = center / radius
    for dx, dy in ((x, y), (-x, -y), (y, -x), (-y, x)):
        for step in (.012, .008):
            yield step * np.array([dx, dy])


def admissible(pl, delta):
    # Circumradius, additional 4 mm and measurement uncertainty. The full
    # payload and jaw-envelope test still runs on every candidate.
    radius = np.linalg.norm(pl.half[:2])
    return np.linalg.norm(delta) + radius + .004 + pl.bin.uncertainty <= .040


class Routes:
    """Mixin before phase09_payload_task.Task, mode E. One simulation per process."""
    def perform(self, home=False):
        import phase09_place_motion as motion
        self.route_delta = np.zeros(2)
        descent = motion.descent

        def target(p, state, end, frames=84):
            # Never shift the absolute placement twice or change a support trim.
            if frames == 84 and self.c.state == "VERIFY_FREE_SPACE":
                end = end + np.r_[self.route_delta, 0.]
            return descent(p, state, end, frames)

        with patch.object(motion, "descent", target):
            return super().perform(home)

    def transfer(self, t, p, result, seed, method, rec, planner):
        import phase09_payload_task as base
        from phase09_payload_motion import clear, forecast

        refused = []
        def remember(pl, u):
            status = forecast(pl, u)
            if status == "lower_link" and pl.bin.name == "square_bin":
                refused.append((pl, u, dict(rec)))
            return status

        # Exhaust all original heading retries first. Never replace a valid path.
        with patch.object(base, "forecast", remember):
            original = super().transfer(t, p, result, seed, method, rec, planner)
        if original[2] != "forecast_lower_link" or not refused:
            return original
        tic = perf_counter()
        for heading, (pl, u, saved) in enumerate(refused):
            pl.link_clear = lambda pts, b, m: clear(pts, b, m) or separate(pts, b, m)
            for delta in offsets(pl.bin.center):
                if delta.any() and not admissible(pl, delta):
                    continue
                start = perf_counter()
                status = forecast(pl, u, offset=delta)
                self.plans.append(dict(method="patch", heading=heading, yaw=pl.yaw,
                                       dx_mm=1e3*delta[0], dy_mm=1e3*delta[1],
                                       status=status, plan_ms=1e3*(perf_counter()-start)))
                if status != "clear":
                    continue
                now = base.fb.Robot.read(t)
                if (any(not np.array_equal(getattr(now, k), getattr(pl.state, k))
                        for k in ("q", "velocity", "ctrl"))
                        or self.c.grasp != "bilateral_candidate"
                        or base.ctl.monitor(self.tape.last_force, False, False, now.q[5]-self.jaw)):
                    return pl, None, "stale"
                self.guard.instance = pl
                self.route_delta = delta
                rec.update(saved)
                self.summary.update(route_heading=heading, route_dx_mm=1e3*delta[0],
                                    route_dy_mm=1e3*delta[1], route_ms=1e3*(perf_counter()-tic),
                                    route_result="clear", min_mm=saved.get("plan_clear_mm"))
                return pl, u, "ready"
        self.summary.update(route_result="exhausted", route_ms=1e3*(perf_counter()-tic))
        return original
