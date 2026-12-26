"""10.9 follow-up. Sensor-only round-bin certificates, separate from scoring and scene creation."""
from time import perf_counter
import numpy as np

from phase09_carry_plan import gap, trajectory, arm
from phase09_fsm_home import Return
from phase09_pitch_xbounds import trusted
from phase09_pitch_xcontrol import Envelope
from phase09_withdraw_policy import MultiStart


THETA = np.arange(128) * (2*np.pi/128)
NORMALS = np.column_stack((np.cos(THETA), np.sin(THETA), np.zeros_like(THETA)))
BUFFER = .012


def certified(b):
    """Only a recognized, compatible registered rim. Never infer occupancy from this fit."""
    return (trusted(b) and b.name == 'round_bin' and b.count > 0
            and np.isfinite([b.floor, b.confidence]).all() and .002 < b.floor < .008
            and np.ptp(b.outer) < 1e-6 and abs(max(b.outer)/2 - .105) <= b.uncertainty+.004)


def shape(b):
    # Full solid, including unsampled sectors and the seated object. Same prior as 9x.
    return max(.105, max(b.outer)/2) + BUFFER, max(.050, b.height)


def projection(delta, rotations, half, radius):
    """Lower bound from one common supporting plane per oriented link box."""
    support = np.abs(NORMALS @ rotations) @ half[..., None]
    return (delta @ NORMALS.T - support[..., 0]).max(axis=-1) - radius


def bounds(pl, c, e, xyz, sizes, pad):
    # Only obstacle 0 is the destination. Preserve every original obstacle and payload pair.
    distances = gap(c, e, xyz, sizes)
    old = distances[:-1, 0] if len(c) > len(pl.robot) else distances[:, 0]
    ids = np.flatnonzero(old <= pad)
    if ids.size:
        R = pl.p.d.geom_xmat[pl.robot[ids]].reshape(-1, 3, 3)
        lower = projection(c[ids]-xyz[0], R, pl.bounds[ids, 3:], sizes[0, 0])
        old[ids] = np.maximum(old[ids], lower)
    return distances


class Solid(MultiStart):
    """Used by both the nominal sweep and the inherited 600 Hz Envelope.servo preview."""
    def inspect(self, q):
        if not self.round_shell:
            return super().inspect(q)
        start = perf_counter()
        tcp, c, e, alarm = self.boxes(q)
        d = bounds(self, c, e, self.centers, self.sizes, self.pad_margin)
        low = min(d[:-1].min()-self.pad_margin, d[-1].min()-self.payload_margin,
                  c[-1, 2]-e[-1, 2]-self.payload_margin)
        self.check_s += perf_counter()-start
        self.checks += 1
        return tcp, low if np.isfinite(low) else -np.inf, alarm, c, e


class RoundEnvelope(Envelope, Solid):
    """Use the optional link certificate in place_motion only outside the jaws."""
    def __init__(self, *args, owner):
        super().__init__(*args, owner=owner)
        self.round_shell = certified(self.bin)
        if self.round_shell:
            radius, height = shape(self.bin)
            self.sizes[0] = radius, radius, height/2
            self.centers[0, 2] = height/2
            self.z_safe = max(self.z_safe, height+self.below)
            self.radius = np.linalg.norm(self.sizes, axis=1)
            self.refined = True  # require the inherited 600 Hz live servo check
            owner.tape.db.event('motion', name='registered_solid', radius=radius, height=height,
                                forecast=owner.forecast, pad=self.pad_margin, payload=self.payload_margin)

    def link_clear(self, pts, b, margin):
        if not self.round_shell or not certified(b):
            return False
        radius, _ = shape(b)
        separation = ((pts[:, :2]-b.center) @ NORMALS[:, :2].T).min(axis=0).max()-radius
        return bool(separation > max(margin, self.pad_margin, .010+b.uncertainty))

    def generate(self, method, seed, rise=0):
        out, u, points = super().generate(method, seed, rise)
        if self.round_shell:
            _, initial, alarm, _, _ = self.inspect(self.state.q)
            out.update(start_mm=1000*initial, radius_mm=self.sizes[0, 0]*1000)
            if initial <= 0 or alarm:
                out.update(planned=0, status='initial_interference')
        return out, u, points


class RoundReturn(Return):
    """Same clearance calculation at forecast and return, using the latest observed rim."""
    def __init__(self, pl, b, state):
        super().__init__(pl, b, state)
        self.round_shell = certified(b)
        if self.round_shell:
            radius, height = shape(b)
            self.xyz[0, 2] = height/2
            self.half[0] = radius, radius, height/2

    def clearance(self, q):
        if not self.round_shell:
            return super().clearance(q)
        _, c, e, alarm = self.pl.boxes(q)
        if alarm or not np.isfinite(c).all() or not np.isfinite(e).all():
            return -1.
        d = bounds(self.pl, c[:-1], e[:-1], self.xyz, self.half, self.margin)
        return d.min()-self.margin


class ShortReturn(RoundReturn):
    """Try a single quintic first. Keep the original waypoint and RRT as fallbacks."""
    def plan(self, seed, method):
        if method != 'waypoint':
            return super().plan(seed, method)
        tic = perf_counter()
        start, end = self.clearance(self.state.q), self.clearance(self.goal)
        extra = dict(start_mm=1000*start, end_mm=1000*end, direct='edge')
        if min(start, end) > 0 and self.edge(self.state.q, self.goal):
            u = trajectory(self.state, [self.goal])
            u = np.vstack([u, np.tile(u[-1], (21, 1))])
            why, dist = self.check(u)
            extra['direct'] = why
            if why == 'clear':
                info = dict(seed=seed, method='direct', status=why, clearance_mm=1000*dist,
                            seconds=len(u)/30, ms=(perf_counter()-tic)*1000, **extra)
                info.update(zip(('v','a','jerk'), arm.rates(self.state.ctrl, u)))
                return u, info
        u, info = super().plan(seed, method)
        info.update(extra, ms=(perf_counter()-tic)*1000)
        return u, info
