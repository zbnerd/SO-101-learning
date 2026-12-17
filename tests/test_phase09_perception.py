"""Replay metric calculations and check the evidence chain, without training."""
from collections import Counter
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from research import phase09_detection as det

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT/"results/phase09-perception-v1"
SRC = ROOT/"research"


def meta(name):
    return json.loads((RES/(name+".json")).read_text())


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class DetectionMetrics(unittest.TestCase):
    def test_half_open_edges_and_duplicates(self):
        rows = [{"gt": [{"cls": 0, "box": [0, 0, 4, 4]}]}]
        p = np.array([[0, 0, 4, 4, .9, 0], [0, 0, 4, 4, .9, 0], [0, 0, 4, 4, .9, 1]])
        result = det.scores(det.matches(rows, [p], 0), .5)
        self.assertEqual((result["tp"], result["fp"], result["ap50"]), (1, 1, .5))
        self.assertIsNone(det.scores(det.matches(rows, [p], 1), .5)["ap50"])
        self.assertEqual(len(det.nms(p)), 2)
        self.assertEqual(det.iou(p[0, :4], np.array([[4, 0, 6, 4]]))[0], 0)

    def test_no_silent_permission(self):
        cuts = [.6, .9]
        cube = [14, 36, 18, 40, .7, 0]
        goal = [68, 24, 95, 51, .9, 1]
        self.assertIsNone(det.choose(np.empty((0, 6)), cuts, False))
        self.assertIsNone(det.choose(np.array([cube]), cuts, True))
        self.assertIsNone(det.choose(np.array([cube, cube, goal]), cuts, True))
        self.assertIsNotNone(det.choose(np.array([cube, goal]), cuts, True))

    def test_published_detections_reproduce_pr_and_ap(self):
        metrics = meta("detection")
        records = read(RES/"detections.csv")
        self.assertEqual(len(records), 480)
        by_seed = {}
        for method in ("rgb", "yolo"):
            rows = [r for r in records if r["method"] == method]
            self.assertEqual(len(set(r["seed"] for r in rows)), 240)
            for row in rows:
                self.assertEqual(by_seed.setdefault(row["seed"], row["gt"]), row["gt"])
                row["gt"] = json.loads(row["gt"])
            preds = [np.array(json.loads(r["boxes"])).reshape(-1, 6) for r in rows]
            cuts = metrics["cutoffs"] if method == "yolo" else [1, 1]
            for name, subset in (("all", None), ("normal", det.NORMAL)):
                result = det.summary(rows, preds, cuts, subset)
                for cls, values in result.items():
                    for key, value in values.items():
                        self.assertAlmostEqual(value, metrics[method][name][cls][key])
            self.assertEqual(det.detection_pass(result), method == "yolo")
            for r in read(RES/"strata.csv"):
                if r["method"] == method:
                    value = det.summary(rows, preds, cuts, [r["kind"]])[r["category"]]
                    for key in ("gt", "tp", "fp", "fn"):
                        self.assertEqual(value[key], int(r[key]))
        self.assertEqual(len(by_seed), 240)


class FrozenEvidence(unittest.TestCase):
    def test_sources_and_checksums(self):
        for file, source in (("scenes", "detection_scenes"), ("detection", "yolo"),
                             ("localization_v2", "localize"), ("approach", "detect_reach"),
                             ("audit", "detection_audit")):
            self.assertEqual(meta(file)["source"], digest(SRC/f"phase09_{source}.py"))
        self.assertEqual(meta("detection")["metrics"], digest(SRC/"phase09_detection.py"))
        self.assertEqual(meta("approach")["hover"], digest(SRC/"phase09_hover.py"))
        self.assertEqual(meta("approach")["localization"], digest(RES/"localization_v2.json"))
        self.assertEqual(meta("approach")["guard"], meta("localization_v2")["guard"])
        self.assertEqual(meta("audit")["trace"], meta("approach")["trace"])
        self.assertEqual(meta("approach")["cases"], digest(RES/"approach.csv"))
        for name in ("localization_v1", "localization_v2", "audit"):
            self.assertEqual(meta(name)["checkpoint"], meta("detection")["checkpoint"])

    def test_previous_failure_and_fresh_gate(self):
        seen = {r["seed"] for r in read(RES/"detections.csv")}
        for v in ("v1", "v2"):
            path = RES/f"permission_{v}.csv"
            saved = meta("localization_"+v)
            self.assertEqual(saved["sha256"], digest(path))
            rows = read(path)
            self.assertEqual(len(set(r["seed"] for r in rows)-seen), 240)
            seen.update(r["seed"] for r in rows)
            self.assertEqual(Counter(r["kind"] for r in rows), {k: 30 for k in saved["counts"]})
            ok = True
            for kind, counts in saved["counts"].items():
                group = [r for r in rows if r["kind"] == kind]
                self.assertEqual(counts, [sum(r[k] == "allow" for r in group) for k in ("solo", "paired")])
                if kind in det.NORMAL:
                    i = int(kind != "single")
                    ok &= counts[i] >= 27 and counts[1-i] == 0
                else:
                    ok &= sum(counts) == 0
            for idx, key in enumerate(("cube_mm", "bin_mm")):
                q = np.percentile([float(r[key]) for r in rows if r[key]], 95)
                self.assertAlmostEqual(saved["p95_mm"][idx], q)
                ok &= q <= (10, 20)[idx]
            self.assertEqual(saved["gate"], bool(ok))
            self.assertEqual(saved["gate"], v == "v2")

    def test_same_legacy_seeds_and_stationary_targets(self):
        rows = read(RES/"approach.csv")
        old = {r["seed"]: r for r in read(ROOT/"results/phase09-hover-v2/cases.csv")
               if r["split"] == "new"}
        self.assertEqual(len({r["seed"] for r in rows}), 105)
        self.assertEqual({r["seed"] for r in rows if r["kind"] != "pair"}, old.keys())
        for r in rows:
            if r["kind"] == "single":
                baseline = old[r["seed"]]
                for key in ("true_x", "true_y"):
                    self.assertAlmostEqual(float(r[key]), float(baseline[key]))
            elif r["kind"] != "pair":
                self.assertEqual(r["commanded"], "False")
            if r["commanded"] == "True":
                self.assertTrue(all(r[k] == "True" for k in ("success", "opened", "stable", "dwell", "stopped")))
                self.assertEqual((r["touched"], r["bin_contact"]), ("False", "False"))
        self.assertEqual([r["seed"] for r in rows if r["kind"] in ("single", "pair")
                          and r["success"] != "True"], ["6015"])
        audit = meta("audit")
        self.assertEqual(audit["frames"], 90*sum(r["commanded"] == "True" for r in rows))
        self.assertTrue(np.all(np.array(audit["worst_xy_dz_step_mm"]) <= [20, 15, 1]))
        self.assertGreaterEqual(audit["min_gap_mm"], 30)
        self.assertLessEqual(audit["max_shift_mm"], 2)
        refusal = next(r for r in audit["refusals"] if r["seed"] == 6015)
        self.assertLess(refusal["best"][0], audit["cuts"][0])

    def test_controller_interfaces_exclude_labels(self):
        for filename, function, arguments in (
                ("detect_reach", "command", "rgb tcp paired detector banks lo hi"),
                ("localize", "permission", "rgb proposals cuts refs need_bin"),
                ("localize", "position", "box cls")):
            nodes = ast.parse((SRC/f"phase09_{filename}.py").read_text()).body
            f = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == function)
            self.assertEqual([a.arg for a in f.args.args], arguments.split())
            self.assertFalse({"seed", "scene", "gt", "truth", "render", "xpos"} &
                             {node.id for node in ast.walk(f) if isinstance(node, ast.Name)})
