"""9q. Frozen observation-only fixtures. No geometry from this file goes to a policy."""
from itertools import product
import numpy as np

from phase09_range_layout import Scene, SHAPES, scene, reject

Y_MM = 125
# Changes apply to separate initial fixtures, never to a running rollout.
# Each entry specifies top camera Y offset (m), base yaw (rad), hide arm.
VIEWS = {
    "home": (0., 0., False),
    "no_arm": (0., 0., True),
    "cam_minus": (-.17, 0., False),
    "cam_plus": (.17, 0., False),
    "yaw_minus": (0., -1.4, False),
    "yaw_plus": (0., 1.4, False),
}


def wide(seed, cube_random):
    """9o C/D sampling law with disjoint IDs."""
    rng = np.random.default_rng(seed)
    cube = [.177, .150] + rng.uniform(-.005, .005, 2)
    rng.uniform(-.008, .008, 2)
    yaw = rng.uniform(-.12, .12)
    shape = SHAPES[seed % 2]

    def draw(lo, hi):
        a = rng.uniform(-1.28, 1.28)
        return rng.uniform(lo, hi) * np.array([np.cos(a), np.sin(a)])

    for trial in range(1, 201):
        if cube_random:
            cube = draw(.172, .276)
        dest = draw(.177, .248)
        if not reject(cube, dest, shape):
            return Scene(shape, (*cube, 0.), (*dest, yaw), trial)
    raise RuntimeError(seed)


def cases():
    for group, start in (("oC", 3113000), ("oD", 3114000), ("pB", 3122000)):
        for seed in range(start, start+30):
            yield "old", seed, scene(group, seed)
    for i in range(90):
        seed = 3131000+i
        yield "new", seed, wide(seed, i >= 30)
    grid = product((110, 120, 125, 130, 135, 145), (-1, 1), (155, 190), SHAPES)
    for i, (y, side, x, shape) in enumerate(grid):
        # Keep the cube on the opposite side to avoid introducing a near neighbour.
        s = Scene(shape, (.177, -side*.15, 0.), (x/1000, side*y/1000, 0.), 1)
        assert not reject(np.array(s.cube[:2]), np.array(s.dest[:2]), shape)
        yield "edge", 3132000+i, s
    for i in range(24):
        yield "absent" if i<12 else "occupied", 3133000+i, wide(3133000+i, True)
