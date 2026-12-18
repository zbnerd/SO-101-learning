"""Frozen schedule. No physics, image or policy dependencies."""

import itertools
import numpy as np
import phase09_catalog as cat
from phase09_randomized import HISTORICAL

OBJECTS = ("block", "can", "brick", "glasses", *(n for n in cat.OBJECTS if n not in cat.OBJECTS[:4]))
COLORS = dict(block=0, can=1, brick=3, glasses=5, dark_case=5, yellow_tube=3)


def jobs(split):
    if split == "shape":
        yield from (row for row in jobs("dev") if row[0] == "solo" and row[1] in OBJECTS[:3])
        return
    if split not in ("dev", "test"):
        raise ValueError(split)
    n = 10 if split == "dev" else 30
    start = 3200000 if split == "dev" else 3204000
    for i in range(n):
        for j, name in enumerate(OBJECTS):
            yield "solo", name, start + 100 * j + i
    for j, name in enumerate(OBJECTS[:4]):
        for i in range(n):
            yield "multiple", name, start + 2000 + 100 * j + i
    for j, mode in enumerate(("duplicate", "absent", "by_id")):
        for i in range(n):
            yield mode, "block", start + 2400 + 100 * j + i
    if split == "test":
        # Separate development distribution. Only the first task is dispatchable.
        for j, mode in enumerate(("mixed", "twin")):
            for i in range(10):
                yield mode, "block", 3203000 + j * 100 + i
        for seed in HISTORICAL:
            yield "legacy", "block", seed


def rank(items, start, dest, requested, finished=()):
    """Alternative first IDs for offline comparison only. No hidden pose or score."""
    known = [
        o
        for o in items
        if o.role != "destination"
        and o.status == "visible"
        and o.confirmed
        and o.streak >= 3
        and o.object_id not in finished
    ]
    if len(known) < 2 or len(known) > 4:
        return {}

    def xy(o):
        return o.position[:2]

    def distance(a, b):
        return np.linalg.norm(a - b)

    def cost(order):
        route = [start]
        for o in order:
            route.extend((xy(o), dest))
        return sum(distance(x, y) for x, y in zip(route, route[1:]))

    def crowded(o):
        return sum(max(0.0, 0.16 - distance(xy(o), xy(k))) for k in known if k is not o)

    def quality(o):
        return o.confidence - 0.01 * o.uncertainty_mm - crowded(o)

    return dict(
        requested_id=requested,
        closest=min(known, key=lambda o: distance(start, xy(o))).object_id,
        confident=max(known, key=lambda o: o.confidence).object_id,
        quality=max(known, key=quality).object_id,
        crowding=max(known, key=crowded).object_id,
        route_min=min(itertools.permutations(known), key=cost)[0].object_id,
    )
