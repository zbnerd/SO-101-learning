"""Non-overlapping assignments for sensor checks, demonstrations, validation and final evaluation."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import numpy as np
import phase09_sight_protocol as old
from phase09_range_layout import HISTORICAL, RESERVED

TEST = dict(narrow=3171000,cube=3172000,bin=3173000,both=3174000)
EXTRA = (3131016,3131018,3144002,3144026,3141017)
SPLIT = {"negative":(3160000,6),"negative_check":(3160100,9),
         "train":(3162000,96),"val":(3163000,24),"offline":(3164000,24),
         "pilot":(3165000,18)}
POLICIES = dict(A="FSM",B="Sight E",C="Filter",D="Role fusion",E="Forecast",
                F="ACT jaw",G="Goal BC")


def development(name):
    first,n = SPLIT[name]
    for j in range(n):
        if name.startswith("negative"):
            group = "narrow"
        elif name=="pilot":
            group = ("narrow","cube","both")[j//2%3]
        else:
            group = "both" if j//2%3==2 else "cube"
        yield group,first+j


def cases():
    for j in range(30):
        for group,start in TEST.items():
            yield group,start+j


def layout(group,seed):
    if seed in RESERVED:
        raise ValueError("reserved")
    if seed in HISTORICAL:
        return old.layout("old",seed,Path("pick.json"))
    if seed in EXTRA and seed<3140000:
        from phase09_active_layout import wide
        return wide(seed,False)
    if 3140000<=seed<3150000:
        return old.layout(group,seed)
    if (group,seed) not in cases() and not any((group,seed) in development(s) for s in SPLIT):
        raise ValueError("unassigned")
    with patch.dict(old.START,{group:seed}):
        return old.layout(group,seed)


def fingerprint(scene):
    return sha256(scene.shape.encode()+np.array([*scene.cube,*scene.dest],"<f8").tobytes()).hexdigest()
