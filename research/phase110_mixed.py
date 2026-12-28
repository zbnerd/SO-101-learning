"""Scoped support for the registered rectangular bin in the 10.9 simulation only."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
import numpy as np

from phase09_pitch_xbounds import trusted
from phase09_place_scan import rotation
import phase109_shell as shell
import phase109_floor as floor
import phase109_roi as roi

ROUND = shell.certified
ORIGINAL = shell.shape
LIMITS = roi.limits
VALID = floor.valid
OUTER = np.array([.208, .182])


def square(b):
    return bool(b is not None and b.name == 'square_bin' and trusted(b) and b.count > 0
                and np.isfinite([b.floor, b.confidence, *b.inner]).all()
                and .002 < b.floor < .008 and abs(b.yaw) <= .12 + .01
                and np.max(abs(b.outer - OUTER)) <= .006
                and np.allclose(b.inner, b.outer - .008, atol=1e-8, rtol=0))


def accepted(b):
    return b is not None and (ROUND(b) or square(b))


def bound(b):
    if not square(b):
        return ORIGINAL(b)
    # All yaw angles, including corners of both measured and registered boxes.
    # Keep the same outer buffer, tracking reserve and downstream link padding.
    return np.linalg.norm(np.maximum(OUTER, b.outer)) / 2 + shell.BUFFER, max(.050, b.height)


def window(b):
    if not square(b):
        return LIMITS(b)
    # Superset of every point in the original 0.20 m by 0.16 m floor scan.
    return .20, .16


def valid(info, prior):
    if not square(prior):
        return VALID(info, prior)
    names = ('hole_mm','raised','coverage','delta_mm','ox','oy','x','y','floor','rim_z','yaw')
    return (all(np.isfinite(info.get(k, np.nan)) for k in names)
            and info['coverage'] >= .93 and info['delta_mm'] <= 4 and info['raised'] <= 1
            and np.max(abs(np.array([info['ox'], info['oy']]) - prior.outer)) <= .006
            and abs(info['yaw'] - prior.yaw) <= .01)


def remaining(p, b):
    """Exclude only the registered walls/floor. Keep unexplained interior points."""
    local = abs((p[:, :2] - b.center) @ rotation(b.yaw))
    exterior = np.max(local - b.outer / 2, axis=1)
    edge = np.max(local - b.inner / 2, axis=1)
    wall = (edge >= -b.uncertainty) & (p[:, 2] <= b.height + b.uncertainty)
    bottom = abs(p[:, 2] - b.floor) < .0015
    return p[~((exterior <= b.uncertainty) & (bottom | wall))]


@contextmanager
def mixed():
    # Only entered in a dedicated simulation process, after local_rig has been prepared.
    import phase109_focus as focus
    import phase109_shade as shade
    import phase109_twinguard as guard
    import phase109_glimpse as glimpse
    import phase109_span as span
    import phase109_viewpair as pair
    import phase109_glimpseshield as shield
    import phase109_glimpsefront as front
    from phase09_carry_bin import destination
    from phase09_scene_view import cloud
    original = front.outside

    def outside(packet, center):
        b, status = destination(packet)
        if status != 'clear' or not square(b) or np.linalg.norm(b.center - center) > .004:
            return original(packet, center)
        data, refs = packet
        def points(key):
            depth, cam = data[key]
            if not np.isfinite(depth).all() or not np.isfinite(refs[key]).all():
                raise ValueError('invalid_depth')
            return remaining(cloud((None, depth, None, refs[key], cam)), b)
        return points('front'), points('top')

    with ExitStack() as stack:
        for module in (shell, focus, shade, guard, glimpse, span, pair):
            stack.enter_context(patch.object(module, 'certified', accepted))
        for module in (shell, focus):
            stack.enter_context(patch.object(module, 'shape', bound))
        for module in (guard, glimpse, shade, span, shield):
            stack.enter_context(patch.object(module, 'outside', outside))
        stack.enter_context(patch.object(floor, 'valid', valid))
        stack.enter_context(patch.object(roi, 'limits', window))
        yield
