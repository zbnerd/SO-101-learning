"""Distinct, non-evaluation training distribution. Never exposed to the sensor policy."""
import numpy as np
from phase09_range_layout import Scene, reject, SHAPES
from phase09_payload_protocol import fingerprint


def make(seed):
    rng=np.random.default_rng(seed)
    for n in range(1,201):
        # Increase variation around the nominal bin, not around held-out outcomes.
        c=np.array([.177,.150])+rng.uniform(-.014,.014,2)
        theta=rng.uniform(-np.pi,np.pi)
        d=np.array([.112,-.229])+rng.uniform(.015,.055)*np.array([np.cos(theta),np.sin(theta)])
        yaw=rng.uniform(-.24,.24)
        if not reject(c,d,SHAPES[seed%2]):
            return Scene(SHAPES[seed%2],(*c,0.),(*d,yaw),n)
    raise ValueError(seed)


def fixture(item):
    scene=make(item["seed"])
    if fingerprint(scene)!=item["scene"]:
        raise ValueError("fixture mismatch")
    return scene


def worker(index):
    from phase09_pitch_yroll import runner,worker as paired
    from unittest.mock import patch
    with patch.object(runner,"layout",fixture):
        return paired(index)


if __name__=="__main__":
    from phase09_pitch_yroll import parallel,pack
    parallel(worker, ("trials","events","angles","views","looks","choices","poses","receipts","stages","requests"))
    pack()
