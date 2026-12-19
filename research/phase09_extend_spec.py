"""Train-only fixed assignments and independent demonstration admission. No policy imports."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from phase09_sight_protocol import START, layout

GROUPS = ("narrow","cube","bin","both")
SHARD = 48


def cases(shard=0):
    # Reserve all of shard 20 around the six jaw development scenes 3601000..3601005.
    if shard not in range(125) or shard == 20:
        raise ValueError("unassigned expert shard")
    for i in range(SHARD):
        yield GROUPS[i//2 % len(GROUPS)], 3600000 + SHARD*shard + i


def fixture(group, seed):
    if (group, seed) not in cases((seed-3600000)//SHARD):
        raise ValueError("seed/group mismatch")
    with patch.dict(START, {group:seed}):
        scene = layout(group, seed)
    if group != "narrow" and (seed-3600000)//8 % 2:
        yaw = np.random.default_rng([seed,73]).uniform(-np.pi/4, np.pi/4)
        return replace(scene, cube=(*scene.cube[:2],yaw))
    return scene


def admission(row):
    if any(int(row[key] or 0) for key in
           ("unexpected","collision","wrong","drop","recontact","recontacts")):
        return "incident"
    if int(row["steps"]) > 18000 or not int(row["complete"]):
        return "failure"
    if not all(int(row[key] or 0) for key in
               ("selected","bilateral","hold","verified","physical","home","strict_complete")):
        return "quality_hold"
    if int(row["retries"]) or int(row["moves"]):
        return "recovery"
    return "normal"
