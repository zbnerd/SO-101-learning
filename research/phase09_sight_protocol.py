"""9q closed-loop assignments. Only fixture construction and independent auditing."""
import numpy as np
from phase09_range_layout import HISTORICAL, RESERVED, SHAPES, Scene, reject, scene

START = dict(narrow=3141000,cube=3142000,bin=3143000,both=3144000)
METHODS = dict(A="FSM", B="Active", C="Multi-view", D="Multi-view + Active",
               E="Multi-view + Active + Search")


def layout(group,seed,source=None):
    if seed in RESERVED:
        raise ValueError("reserved")
    if group in ("old","long"):
        return scene("3a",seed,source)
    if group not in START or not START[group]<=seed<START[group]+30:
        raise ValueError("unexpected assignment")
    rng = np.random.default_rng(seed)
    cube = [.177,.150]+rng.uniform(-.005,.005,2)
    dest = [.112,-.229]+rng.uniform(-.008,.008,2)
    yaw = rng.uniform(-.12,.12)
    shape = SHAPES[seed%2]

    def draw(low,high):
        a = rng.uniform(-1.28,1.28)
        return rng.uniform(low,high)*np.array([np.cos(a),np.sin(a)])

    for trial in range(1,201):
        if group in ("cube","both"):
            cube = draw(.172,.276)
        if group in ("bin","both"):
            dest = draw(.177,.248)
        if not reject(cube,dest,shape):
            return Scene(shape,(*cube,0.),(*dest,yaw),trial)
    raise RuntimeError(seed)


def assignments():
    for j in range(30):
        for group,start in START.items():
            yield group,start+j
    for seed in HISTORICAL:
        yield "old",seed
    yield "long",53


def shard(part):
    if part not in (1,2,3):
        raise ValueError(part)
    for group,seed in list(assignments())[part-1::3]:
        for method in METHODS:
            yield group,seed,method
