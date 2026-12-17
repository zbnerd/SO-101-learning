"""Camera-only instance features and one-to-one scoring for arbitrary vocabularies."""
from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

import phase09_detection as metrics


@dataclass(frozen=True)
class Camera:
    origin: np.ndarray
    rotation: np.ndarray
    fovy: float
    shape: tuple

    def rays(self, uv):
        h, w = self.shape
        v = (np.asarray(uv)-[(w-1)/2, (h-1)/2]) * (2*np.tan(np.deg2rad(self.fovy/2))/h)
        return np.column_stack((v[:, 0], -v[:, 1], -np.ones(len(v)))) @ self.rotation.T

    def plane(self, uv, z):
        ray = self.rays(uv)
        return self.origin + ray*((z-self.origin[2])/ray[:, 2, None])


def components(mask):
    count, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [ids == i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 5]


def regions(image, reference, mode):
    if mode == "depth":
        return components((reference-image) > .002)
    if mode == "hsv":
        a, b = [cv2.cvtColor(x, cv2.COLOR_RGB2HSV) for x in (image, reference)]
        diff = cv2.absdiff(a, b)
        hue = np.minimum(diff[..., 0], 180-diff[..., 0])
        return components(((hue > 10) & (a[..., 1] > 45)) | (diff[..., 1] > 42))
    if mode != "rgb":
        raise ValueError(mode)
    return components(cv2.absdiff(image, reference).max(2) > 42)


def bbox(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]


def describe(mask, rgb, depth, camera, mode):
    y, x = np.nonzero(mask)
    uv = np.column_stack((x, y))
    if mode == "depth":
        points = camera.origin+camera.rays(uv)*depth[mask][:, None]
    else:
        points = camera.plane(uv, 0)
    xy = points[:, :2]*1000
    _, axes = np.linalg.eigh(np.cov(xy.T))
    local = xy @ axes
    extent = np.ptp(local, axis=0)
    center = ((local.min(0)+local.max(0))/2) @ axes.T/1000
    angle = float(np.arctan2(*axes[::-1, 1]) % np.pi) if extent[1] > 1.3*extent[0] else None
    # Silhouette features are measured in the camera raster, heights in millimetres.
    (_, _), (a, b), _ = cv2.minAreaRect(uv.astype(np.float32))
    hull = cv2.convexHull(uv.astype(np.float32))
    area = cv2.contourArea(hull)
    perimeter = cv2.arcLength(hull, True)
    shape = [*np.sort(extent), len(x), len(x)/((a+1)*(b+1)), len(x)/(1+area),
             4*np.pi*area/max(perimeter**2, 1), min(a, b)/(max(a, b)+1)]
    if mode == "depth":
        z = points[:, 2]*1000
        feat = np.r_[shape, np.percentile(z, [5, 25, 50, 75, 95, 99]), z.std()]
    else:
        values = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV) if mode == "hsv" else rgb
        feat = np.r_[shape, np.median(values[mask], axis=0)]
    return dict(features=feat, box=bbox(mask), mask=mask, xy=center, dimensions=extent/1000,
                angle=angle, z=float(np.percentile(points[:, 2], 99)) if mode == "depth" else None)


def extract(rgb, depth, ref_rgb, ref_depth, camera, mode="depth"):
    masks = regions(depth, ref_depth, mode) if mode == "depth" else regions(rgb, ref_rgb, mode)
    return [describe(mask, rgb, depth, camera, mode) for mask in masks]


def training_rows(features, labels):
    # Training association only. Include unmatched proposals as background -1.
    targets = np.array([t["box"] for t in labels]).reshape(-1, 4)
    out = []
    for f in features:
        scores = metrics.iou(np.array(f["box"]), targets)
        c = labels[scores.argmax()]["cls"] if len(scores) and scores.max() >= .5 else -1
        out.append((f["features"], c))
    return out


def fit(samples, seed=102):
    x, y = zip(*samples)
    return ExtraTreesClassifier(n_estimators=80, max_depth=15, class_weight="balanced",
                                n_jobs=1, random_state=seed).fit(x, y)


def classify(model, features):
    if not features:
        return np.empty((0, 6))
    probabilities = model.predict_proba([f["features"] for f in features])
    return np.column_stack(([f["box"] for f in features], probabilities.max(1),
                            model.classes_[probabilities.argmax(1)]))


def evaluate(rows, predictions, names, cutoff):
    return [dict(name=name, **metrics.scores(metrics.matches(rows, predictions, c), cutoff))
            for c, name in enumerate(names)]


def threshold(rows, preds, names):
    matches = [metrics.matches(rows, preds, c) for c in range(len(names))]
    return max((np.mean([metrics.scores(m, t)["f1"] for m in matches]), float(t))
               for t in (.2, .3, .4, .5, .6, .7, .8, .9))[1]
