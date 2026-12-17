"""Scene observations. No simulator import or object ground truth in the decision functions."""
from dataclasses import dataclass
import csv
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

import phase09_catalog as cat
import phase09_instances as ins

DEPTH_SHA = "334733dcb9c6b2a200b3b0e7894a58cfb2728ed05744f2f6b44f1cf93ca8df44"


@dataclass
class Observation:
    object_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: list
    mask: np.ndarray
    position: np.ndarray
    top: np.ndarray
    dimensions: np.ndarray
    orientation: float | None
    uncertainty_mm: float | None
    role: str
    status: str
    inside: np.ndarray | None
    streak: int = 1
    confirmed: bool = False


def load():
    from phase09_hover import INPUT, digest
    path, = INPUT.rglob("depth.joblib")
    result = json.loads(path.with_name("regions.json").read_text())
    assert result["depth"] == DEPTH_SHA == digest(path)
    assert list(cat.NAMES) == result["classes"]
    with path.with_name("locations.csv").open() as f:
        sigma = {r["name"]:float(r["depth_p95_mm"]) for r in csv.DictReader(f)
                 if r["split"] == "validation" and r["name"] in result["verified"]}
    return joblib.load(path), sigma, result["locked_thresholds"]["depth"]


def cloud(sensor):
    _, depth, _, empty, cam = sensor
    y, x = np.nonzero(empty-depth > .002)
    return cam.origin+cam.rays(np.column_stack((x, y)))*depth[y, x, None]


def observe(sensor, fitted):
    rgb, z, ref, empty, camera = sensor
    tree, sigma, cutoff = fitted
    features = ins.extract(rgb, z, ref, empty, camera)
    pred = ins.classify(tree, features)
    result = []
    for index, (f, detection) in enumerate(zip(features, pred, strict=True)):
        p, c = float(detection[4]), int(detection[5])
        if p < cutoff:
            c = -1
        name = cat.NAMES[c] if c >= 0 else "unknown"
        dest = name in cat.DESTS
        role = "destination" if dest else "obstacle" if c < 0 else "non_target"
        # Check for a raised surface around this silhouette in the unobstructed-table reference.
        strip = cv2.dilate(f["mask"].astype(np.uint8), np.ones((5,5), np.uint8)) > 0
        y, x = np.nonzero(strip)
        raised = (camera.origin+camera.rays(np.column_stack((x,y)))*empty[y,x,None])[:, 2]
        status = "visible"
        if (raised > .05).any():
            status = "occluded"
        elif name not in sigma or sigma[name] > 10 or p < .75:
            status = "uncertain"
        elif abs(f["z"]*1000-cat.PARTS[c].height_mm) > .16*cat.PARTS[c].height_mm+1:
            status = "height_mismatch"
        # A conservative 2-D interior, no assertion that the volume is empty.
        inside = cv2.erode(f["mask"].astype(np.uint8), np.ones((9,9), np.uint8)) if dest else None
        result.append(Observation(index, c, name, p, f["box"], f["mask"], np.r_[f["xy"], f["z"]/2],
                                  np.r_[f["xy"], f["z"]], np.r_[f["dimensions"], f["z"]],
                                  f["angle"], sigma.get(name), role, status, inside))
    return result


class Tracker:
    def __init__(self):
        self.tracks = []
        self.next_id = 0

    def update(self, current):
        matched = {}
        if self.tracks and current:
            cost = cdist([t.position for t in self.tracks], [t.position for t in current])
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i,j] <= .015:
                    matched[j] = self.tracks[i]
        for j, item in enumerate(current):
            old = matched.get(j)
            if old is None:
                item.object_id = self.next_id
                self.next_id += 1
            else:
                item.object_id = old.object_id
                if old.class_id == item.class_id and old.status == item.status == "visible":
                    item.streak = old.streak+1
        self.tracks = current
        return current


def crosscheck(items, front):
    xyz = cloud(front)
    for item in items:
        if len(xyz):
            delta = np.linalg.norm(xyz[:,:2]-item.position[:2], axis=1)
            item.confirmed = bool(np.sum((delta <= .023) & (xyz[:,2]>.003)) >= 2)


def eligible(item, method):
    if item.class_id < 0 or item.role == "destination":
        return False
    if method == "score":
        return True
    if item.status != "visible":
        return False
    if method == "mask":
        return True
    if item.streak < 3:
        return False
    if method == "temporal":
        return True
    if method != "cross":
        raise ValueError(method)
    return item.confirmed


def choose(items, name=None, object_id=None, method="cross"):
    if name is None and object_id is None:
        return None, "no_request"
    candidates = [o for o in items if (name is None or o.class_name == name)
                  and (object_id is None or o.object_id == object_id)]
    if not candidates:
        return None, "not_observed"
    if len(candidates) != 1:
        return None, "need_id"
    item = candidates[0]
    if not eligible(item, method):
        return None, item.status if item.status != "visible" else "unconfirmed"
    item.role = "target"
    return item, "allow"
