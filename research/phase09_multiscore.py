"""Multiclass evaluation. Labels and true scene properties stay on this side."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import joblib
import numpy as np

import phase09_catalog as cat
import phase09_detection as metrics
import phase09_instances as ins
import phase09_hover as h


def data(split):
    path, = h.INPUT.rglob(split+"_multi.joblib")
    meta = json.loads(path.with_name("domain.json").read_text())
    assert h.digest(path) == meta[split]["sha"] and meta["features"] == h.digest(Path(ins.__file__))
    return joblib.load(path)


def assign(preds, gt, threshold):
    remaining = set(range(len(gt)))
    for i in sorted(range(len(preds)), key=lambda k: -preds[k, 4]):
        if preds[i, 4] < threshold or preds[i, 5] < 0:
            continue
        overlap = metrics.iou(preds[i,:4], np.array([o["box"] for o in gt]).reshape(-1, 4))
        j = max(remaining, key=lambda k: overlap[k], default=None)
        if j is not None and overlap[j] >= .5:
            remaining.remove(j)
            yield i, j
        else:
            yield i, None
    for j in remaining:
        yield None, j


def label(index):
    return cat.NAMES[index] if index >= 0 else "unknown"


def factors(o, row):
    return dict(color=o["color"], size="small" if o["scale"]<1 else "large",
                yaw_quadrant=int((o["angle"]+np.pi)*2/np.pi), material=o["material"],
                light="dim" if row["intensity"]<1 else "bright", shadow=int(row["shadows"]),
                count=row["count"], condition=row["kind"])


def mask_iou(region, truth):
    a, b, c, d = region["box"]
    w, x, y, z = truth["box"]
    l, t, r, u = max(a,w), max(b,x), min(c,y), min(d,z)
    if r <= l or u <= t:
        return 0.
    common = (region["crop"][t-b:u-b, l-a:r-a] & truth["crop"][t-x:u-x, l-w:r-w]).sum()
    return float(common / (region["crop"].sum()+truth["pixels"]-common))


def variable_ap(rows, preds, threshold, features=None):
    groups = ins.evaluate(rows, preds, cat.NAMES, threshold)
    ious, times = defaultdict(list), defaultdict(list)
    for k, (row, pred) in enumerate(zip(rows, preds, strict=True)):
        if features is None:
            continue
        for i, j in assign(pred, row["gt"], threshold):
            if i is None or j is None:
                continue
            obj = row["gt"][j]
            if obj["cls"] == int(pred[i, 5]):
                ious[obj["cls"]].append(mask_iou(features[k][i], obj))
    for c, group in enumerate(groups):
        group["mask_iou_tp"] = np.mean(ious[c]) if ious[c] else None
    return groups


class Scores:
    def __init__(self):
        self.summary, self.matrix, self.strata, self.per_class = [], [], [], []

    def add(self, method, rows, preds, threshold, elapsed, model_bytes, features=None):
        split = rows[0]["kind"]
        groups = variable_ap(rows, preds, threshold, features)
        common = dict(method=method, split=split)
        for group in groups:
            times = [ms for r, ms in zip(rows, elapsed, strict=True)
                     if any(label(o["cls"]) == group["name"] for o in r["gt"])]
            self.per_class.append(dict(**common, **group, ms_p50=np.median(times) if times else None,
                                       ms_p95=np.percentile(times,95) if times else None))
        matrix, strata = Counter(), defaultdict(list)
        for row, p in zip(rows, preds, strict=True):
            for i, j in assign(p, row["gt"], threshold):
                pred = label(int(p[i, 5])) if i is not None else "miss"
                actual = label(row["gt"][j]["cls"]) if j is not None else "background"
                matrix[actual, pred] += 1
                if j is not None:
                    for key, value in factors(row["gt"][j], row).items():
                        strata[key, value].append(actual == pred)
        self.matrix.extend(dict(**common, actual=a, predicted=p, count=n) for (a, p), n in matrix.items())
        self.strata.extend(dict(**common, factor=f, level=k, objects=len(x), correct=sum(x),
                                matched_recall=np.mean(x)) for (f,k), x in strata.items())
        unknown = sum(n for (a,p), n in matrix.items() if a == "unknown")
        wrong = unknown-matrix["unknown","miss"]
        overall = {k: np.mean([r[k] for r in groups if r["gt"]]) for k in
                   ("precision","recall","f1","ap50","ap50_95")}
        self.summary.append(dict(**common, threshold=threshold, frames=len(rows), **overall,
                                 unknown=unknown, unknown_as_known=wrong,
                                 unknown_error=wrong/unknown if unknown else None,
                                 p50_ms=np.median(elapsed), p95_ms=np.percentile(elapsed,95),
                                 model_bytes=model_bytes))
        return groups

    def write(self, prefix):
        for name in ("summary", "matrix", "strata", "per_class"):
            h.write(prefix+"_"+name+".csv", getattr(self, name))


def location_metrics(rows, preds, proposals, t):
    out = []
    for row, p, masks in zip(rows, preds, proposals, strict=True):
        for i, j in assign(p, row["gt"], t):
            if i is None or j is None or int(p[i,5]) != row["gt"][j]["cls"]:
                continue
            gt, box = row["gt"][j], p[i,:4]
            c = gt["cls"]
            prior = cat.PARTS[c].height_mm/1000
            uv = (box[:2]+box[2:])/2 - .5
            plane, corrected = [row["camera"].plane([uv], z)[0,:2] for z in (0, prior)]
            region = masks[i]
            y, x = np.nonzero(region["crop"])
            centroid = [box[0]+x.mean(), box[1]+y.mean()]
            segmented = row["camera"].plane([centroid], prior)[0,:2]
            errors = {k: 1000*np.linalg.norm(xy-gt["xy"]) for k, xy in
                      zip(("plane", "prior", "mask", "depth"), (plane,corrected,segmented,region["xy"]))}
            out.append(dict(name=cat.NAMES[c], **errors, height=1000*abs(region["z"]-gt["top"])))
    return out


def locations(records, split):
    for name in (*cat.NAMES, "all"):
        sample = [r for r in records if name == "all" or r["name"] == name]
        if not sample:
            continue
        scores = {}
        for kind in ("plane","prior","mask","depth","height"):
            values = [r[kind] for r in sample]
            scores[kind+"_rmse_mm"] = float(np.sqrt(np.mean(np.square(values))))
            scores[kind+"_p95_mm"] = float(np.percentile(values, 95))
        yield dict(split=split, name=name, n=len(sample), **scores)
