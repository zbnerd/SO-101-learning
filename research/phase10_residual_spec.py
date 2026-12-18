"""Phase 10d CPU pilot. Fixed split, bounded action maps and post-hoc scoring."""
from unittest.mock import patch
import numpy as np

import phase09_sight_protocol as old

SEEDS = (161, 263, 397)
BIAS = .00045
JAW = .014
BATCH = 6
EPOCHS = 5
SIGMA = .65
EPS = .2
LR = .007
WEIGHTS = (0., .5)
LIMIT = 30.
EVENTS = ("plan", "unilateral", "loss", "friction", "obstacle", "drift",
          "noise", "timeout", "empty", "moved", "approach", "bin_missing")
START = {"train":3500000, "validation":3501000, "fault":3502000, "test":3503000}


def cases(split):
    """No assignment depends on recognition or feasibility. Pair seeds by bin shape."""
    if split == "fault":
        for i, event in enumerate(EVENTS):
            for j in range(2):
                yield "narrow", START[split]+2*i+j, event
        return
    groups = dict(train=["narrow"]*2+["cube"], validation=["narrow"]*2+["cube"],
                  test=["narrow"]*3+["cube","bin","both"])[split]
    for j in range(24 if split=="train" else 2*len(groups)):
        yield groups[(j//2)%len(groups)], START[split]+j, "none"


def fixture(group, seed):
    if not any((g,s)==(group,seed) for split in START for g,s,_ in cases(split)):
        raise ValueError("unassigned")
    with patch.dict(old.START,{group:seed}):
        return old.layout(group,seed)


def observe(q, tcp, xy, angle, axis, width, close):
    """Only encoder angles, FK, calibrated visual features and the active stage."""
    x = np.r_[q, (xy-tcp[:2])/.005, (tcp[2]-.043)/.025, (width-.028)/.003,
              np.sin(2*(angle-axis)), np.cos(2*(angle-axis)), int(close)]
    if x.shape!=(13,) or not np.isfinite(x).all():
        raise ValueError("observation")
    return x.astype("f")


def transform(latent, close):
    if not np.isfinite(latent):
        raise ValueError("non-finite residual")
    value = np.tanh(latent)
    # Only reduce the final squeeze. No additional closing pressure is requested.
    return float((value+1)*JAW/2 if close else value*BIAS)


def soften(base, delta):
    if not 0<=delta<=JAW or base.shape!=(50,6) or not np.isfinite(base).all():
        raise ValueError("jaw proposal")
    squeeze = base[31,5]-base[-1,5]
    if not delta<squeeze:
        raise ValueError("not a squeeze")
    out = base.copy()
    out[32:,5] += delta*(base[31,5]-base[32:,5])/squeeze
    return out


def jaw_rates(start, u):
    x = np.r_[[start[5]]*3, u[:,5], [u[-1,5]]*2]
    peaks = []
    for _ in range(3):
        x = np.diff(x)*30
        peaks.append(abs(x).max())
    return np.array(peaks)


def incident(row):
    # A rejected candidate is not a physical incident.
    events = ("collision","unexpected","wrong","drop","recontact","overload")
    return bool(any(int(row.get(k) or 0) for k in events)
                or ("APPROACH" in row["states"].split("|") and not int(row["selected"])))


def partial_score(row, weight):
    # Called only after stopping the partial episode, not for an optimizer cutoff.
    held = all(int(row.get(k) or 0) for k in ("qualified","gate","bilateral","hold","hold9j"))
    if incident(row):
        return -100., 0., 0.
    if not held:
        return -2., 0., 0.
    time_cost = 2*min(1.,row["duration"]/LIMIT)
    force_cost = weight*min(1.,row["peak_pad_n"]/12.)
    return 10.-time_cost-force_cost, time_cost, force_cost


def eligible(rows):
    # At least one full task plus the original zero-incident development gate.
    return bool(rows and any(int(r["complete"]) for r in rows)
                and not any(incident(r) or int(r.get("recontacts") or 0) for r in rows))
