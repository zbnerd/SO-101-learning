"""Lossless, private sensor dictionary per HOME scene, separate post-hoc scoring files."""
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch
import numpy as np


def save(folder, seed, arrays):
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder/f"{seed}.npz"
    tmp = dest.with_suffix(".partial")
    if dest.exists():
        raise FileExistsError(dest)
    with tmp.open("xb") as f:
        np.savez_compressed(f, **arrays)
    digest = sha256(tmp.read_bytes()).hexdigest()
    tmp.rename(dest)
    return digest


class Capture:
    def __init__(self):
        self.sensor = {}
        self.index = {}
        self.packets = []
        self.seen = {}

    def put(self, key, value):
        a = np.ascontiguousarray(value)
        signature = (a.shape, a.dtype.str, sha256(a.tobytes()).digest())
        idx = self.seen.setdefault(signature, len(self.sensor))
        self.sensor.setdefault(f"a{idx}", a.copy())
        self.index[key] = idx

    @contextmanager
    def listen(self, t):
        previous = t.snapshot
        def snapshot(r, s, i, *args, **kw):
            data, refs = previous(r, s, i, *args, **kw)
            number = len(self.packets)
            self.packets.append((number, i, t.d.time))
            for camera, (z, c) in data.items():
                key = f"{number}/{camera}/"
                self.put(key+"depth", z)
                self.put(key+"blank", refs[camera])
                self.put(key+"camera", np.r_[c.origin,c.rotation.ravel(),c.fovy])
            return data, refs
        with patch.object(t, "snapshot", snapshot):
            yield self

    def finish(self, root, seed, rgb, orphan, history, results, teacher):
        self.put("2/top/rgb", rgb)
        self.put("2/top/orphan", orphan)
        for step, obs in enumerate(history):
            for obj in obs:
                k = f"track/{step}/{obj.object_id}/"
                self.put(k+"mask", obj.mask)
                self.put(k+"state", np.r_[obj.class_id, obj.confidence, obj.streak, obj.confirmed,
                         obj.position, obj.dimensions, obj.orientation if obj.orientation is not None else np.nan])
                self.put(k+"status", np.array([obj.status]))
        for method, preds in results.items():
            for j,(box,mask,pos) in enumerate(preds):
                k = f"method/{method}/{j}/"
                self.put(k+"mask", mask)
                self.put(k+"box", box)
                self.put(k+"center", pos)
        index = dict(keys=np.array(list(self.index)), ids=np.array(list(self.index.values())),
                     packets=np.array(self.packets))
        saved = save(root/"y_sensor", seed, self.sensor | index)
        return dict(sensor_sha256=saved, teacher_sha256=save(root/"y_teacher",seed,teacher),
                    observations=len(self.packets), array_keys=len(self.index), distinct=len(self.sensor))
