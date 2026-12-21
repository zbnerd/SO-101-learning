"""Score only exported 9y HOME tables, never control data. Run with the table directory."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

from phase09_detection import matches, scores


def summarize(rows, key, rms=False):
    x = np.array([float(r[key]) for r in rows if r[key] != ""])
    if not len(x):
        return None
    if not np.isfinite(x).all():
        raise ValueError(key)
    return float(np.sqrt(np.mean(x*x)) if rms else np.mean(x))


def aggregate(rows):
    """Include all predictions in micro FP, macro AP only over classes with an annotation."""
    available = [r for r in rows if int(r["available"])]
    if not available:
        return dict(available=0, reason=rows[0]["missing"])
    if len(available) != len(rows):
        raise ValueError("Mixed availability")
    threshold, = {float(r["cutoff"]) for r in rows}
    data = [dict(gt=json.loads(r["gt"])) for r in rows]
    preds = [np.array(json.loads(r["pred"]), float).reshape(-1, 6) for r in rows]
    labels = {g["name"]:g["cls"] for r in data for g in r["gt"]}
    detail = {name:scores(matches(data, preds, cls), threshold) for name, cls in labels.items()}
    tp = sum(v["tp"] for v in detail.values())
    count = sum(int(r["count"]) for r in rows)
    gt = sum(v["gt"] for v in detail.values())
    if count != sum((p[:,4] >= threshold).sum() for p in preds) or gt != 2*len(rows):
        raise ValueError("Inconsistent detections")
    report = dict(available=len(rows), threshold=threshold, tp=tp, fp=count-tp, fn=gt-tp,
                  precision=tp/max(count, 1), recall=tp/gt, f1=2*tp/(count+gt),
                  map50=np.mean([v["ap50"] for v in detail.values()]),
                  map50_95=np.mean([v["ap50_95"] for v in detail.values()]),
                  class_scores=detail, ms=summarize(rows, "ms"),
                  cube_size_mae_mm=summarize(rows, "cube_size_mm"),
                  cube_yaw_mae_deg=summarize(rows, "cube_yaw_deg"))
    for obj in ("cube", "bin"):
        def field(key):
            return obj+"_"+key
        report[field("mask_iou")] = summarize(rows, field("mask_iou"))
        report[field("xyz_rmse_mm")] = summarize(rows, field("error_mm"), True)
        report[field("xyz_n")] = sum(r[field("error_mm")] != "" for r in rows)
        for group, lo, hi in (("clear", 0., 0.), ("light", 0., .25), ("heavy", .25, 1.)):
            sample = [r for r in rows if (float(r[field("occ")]) == 0. if hi == 0.
                                          else lo < float(r[field("occ")]) <= hi)]
            report[field(group+"_n")] = len(sample)
            report[field(group+"_hit_rate")] = summarize(sample, field("hit"))
    return report


def tables(root):
    seeds = None
    expected = {"detect": set("ABCDEFGHIJ") | {"Ft"}, "oracle":set("ABCDEFGHIJ"),
                "tracking":{f"{k}_{n}" for k in ("last","ema","kalman","bayes","confidence","multiview")
                            for n in (3,5,10,15)}}
    result = {}
    for name, required in expected.items():
        groups = defaultdict(dict)
        with (root/(name+".csv")).open() as f:
            for r in csv.DictReader(f):
                key = r["method"] + ("_"+r["frames"] if name == "tracking" else "")
                pair = r["seed"], r["scene"]
                if int(r["dispatch"]) or pair in groups[key]:
                    raise ValueError((name, pair, key))
                groups[key][pair] = r
        if groups.keys() != required:
            raise ValueError((name, groups.keys() ^ required))
        if seeds is None:
            seeds = set(groups["A"])
            if len({s for s,_ in seeds}) != len(seeds):
                raise ValueError("Repeated seed")
        if any(group.keys() != seeds for group in groups.values()):
            raise ValueError("Unpaired scenes")
        result[name] = groups
    return result


def metrics(data):
    output = {"detect":{}, "tracking":{}, "oracle":{}}
    for method, entries in data["detect"].items():
        output["detect"][method] = aggregate(list(entries.values()))
    for method, entries in data["tracking"].items():
        rows = list(entries.values())
        output["tracking"][method] = dict(n=len(rows), confirmed=sum(int(r["confirmed"]) for r in rows),
              id_continuity=summarize(rows, "stable_id"), id_changes=sum(int(r["changes"]) for r in rows),
              xyz_n=sum(r["error_mm"] != "" for r in rows), xyz_rmse_mm=summarize(rows, "error_mm", True),
              detection_ms=summarize(rows, "detection_ms"))
    baseline = data["oracle"]["A"]
    for method, entries in data["oracle"].items():
        rows = list(entries.values())
        result = dict(n=len(rows), oracle=int(rows[0]["oracle"]),
                      target_rmse_mm=summarize(rows, "target_mm", True),
                      bin_rmse_mm=summarize(rows, "bin_mm", True))
        for name in ("cube_found", "bin_found", "eligible", "ik_endpoints"):
            delta = [int(row[name])-int(baseline[key][name]) for key,row in entries.items()]
            result[name] = sum(int(r[name]) for r in rows)
            result[name+"_gained"] = delta.count(1)
            result[name+"_lost"] = delta.count(-1)
        output["oracle"][method] = result
    return output


def analyze(root):
    root = Path(root)
    data = tables(root)
    output = metrics(data)
    # Pooled diagnostic measurements and prespecified subgroups. No controller is fitted here.
    spec = root.parent/"probe.json"
    old = root.parent.parent/"phase09-gates-v1"/"seeds.csv"
    if spec.exists() and old.exists():
        cohort = json.loads(spec.read_text())
        def pairs(rows):
            return {(str(r["seed"]), r["scene"]) for r in rows}
        with old.open() as f:
            historical = pairs(csv.DictReader(f))
        fresh = pairs(cohort["validation"])
        all_cases = set(data["detect"]["A"])
        if (pairs(cohort["detect"]) != all_cases or historical & fresh
                or not (historical | fresh) <= all_cases):
            raise ValueError("Detector allocation or subgroup mismatch")
        output["subgroups"] = {}
        for key, subset in (("historical", historical), ("validation", fresh),
                            ("other_regression", all_cases - historical - fresh)):
            if subset:
                tables_by_split = {
                    name:{method:{pair:r for pair,r in rows.items() if pair in subset}
                          for method,rows in groups.items()} for name,groups in data.items()}
                output["subgroups"][key] = metrics(tables_by_split)
    return output


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    output = analyze(directory)
    path = directory/"detector_summary.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    print(path)
