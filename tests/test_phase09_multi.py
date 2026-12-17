"""Reconcile private Kaggle runs using only committed summaries and synthetic unit inputs."""
import ast
from collections import Counter
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/phase09-multi-v1"
SRC = ROOT/"research"


def meta(name):
    return json.loads((DATA/(name+".json")).read_text())


def rows(name):
    with (DATA/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class MultiEvidence(unittest.TestCase):
    def test_hashes(self):
        for file, module in (("inventory","inventory"),("pilot","four"),("domain","domain"),
                             ("regions","region_test"),("grid","multiyolo"),("selection","select"),
                             ("color_selection","color_selection"),("reach","multi_reach"),
                             ("by_id","id_reach"),("audit","multi_audit")):
            self.assertEqual(meta(file)["source"],digest(SRC/("phase09_"+module+".py")))
        for file, key, module in (("domain","features","instances"),("pilot","features","instances"),
                                  ("selection","interface","scene_view"),("catalog","registry","catalog"),
                                  ("catalog","table","table"),("regions","scoring","multiscore")):
            self.assertEqual(meta(file)[key],digest(SRC/("phase09_"+module+".py")))
        for file, key, name in (("domain","catalog","catalog.json"),("reach","qualification","selection.json"),
                                ("reach","csv","reaches.csv"),("by_id","csv","by_id.csv"),
                                ("color_selection","hash","color_selection.csv"),
                                ("audit","idle","idle.csv"),("audit","focus","focus.csv")):
            self.assertEqual(meta(file)[key],digest(DATA/name))

    def test_mounted_streams(self):
        streams = rows("streams")
        counts = Counter()
        self.assertEqual(len({(r["view"],r["episode"]) for r in streams}), len(streams))
        for r in streams:
            counts[r["view"]] += int(r["frames"])
        self.assertEqual(counts,dict(overhead=28974,wrist=30122))
        self.assertEqual(sum(int(r["frames"]) for r in streams if r["paired"]=="1"),2*meta("inventory")["pairs"])
        self.assertEqual({int(r["episode"]) for r in streams if not int(r["paired"])},{43,44})
        for row in rows("observations"):
            ids = set()
            for item in row["episode_examples"].split():
                start, end = item.split("-")[0],item.split("-")[-1]
                ids.update(range(int(start),int(end)+1))
            self.assertEqual(len(ids),int(row["episode_count"]))

    def test_registry_and_splits(self):
        expected = meta("catalog")["classes"]
        self.assertTrue(all(x["valid"]=="True" for x in rows("catalog")))
        self.assertEqual(expected,meta("grid")["classes"])
        self.assertEqual(expected,meta("regions")["verified"])
        self.assertEqual(len(expected),len(set(expected)))
        self.assertEqual(len(expected),19)
        source = ast.parse((SRC/"phase09_domain.py").read_text())
        ranges = ast.literal_eval(next(n.value for n in source.body if isinstance(n,ast.Assign)))
        used = set()
        for name, (first, count) in ranges.items():
            entry = meta("domain")[name]
            self.assertEqual(count, entry["frames"])
            interval = set(range(first,entry["last_seed"]+1))
            self.assertFalse(used & interval)
            used |= interval
        for p in rows("pilot"):
            self.assertGreaterEqual(min(float(p[k]) for k in ["precision","recall"]),.85)

    def test_recompute_macro_and_gates(self):
        for source in ["regions","grid"]:
            for r in rows(source+"_summary"):
                sample = [x for x in rows(source+"_per_class") if x["split"]==r["split"]
                          and x["method"]==r["method"] and int(x["gt"])]
                for key in ["f1","precision","recall","ap50","ap50_95"]:
                    self.assertAlmostEqual(np.mean([float(x[key]) for x in sample]),float(r[key]))
                for x in sample:
                    tp = int(x["tp"])
                    self.assertEqual(tp+int(x["fn"]),int(x["gt"]))
                    self.assertAlmostEqual(float(x["f1"]),2*tp/(int(x["gt"])+tp+int(x["fp"])))
                if r["method"]=="depth" and r["split"] in ("test","validation"):
                    self.assertTrue(all(min(float(x["precision"]),float(x["recall"]))>=.9 for x in sample))
                if r["split"]=="unknown":
                    focused = [x for x in rows("focus") if x["split"]=="unknown" and x["method"]==r["method"]]
                    self.assertEqual(sum(int(x["unknown_as_known"]) for x in focused),int(r["unknown_as_known"]))
        for x in rows("locations"):
            if x["split"] in ("test","validation"):
                self.assertLessEqual(float(x["depth_p95_mm"]),10)

    def test_pick_and_abstain(self):
        sample = [x for x in rows("selection") if x["method"]=="cross"]
        self.assertEqual(len(set(x["seed"] for x in sample)),260)
        self.assertEqual(sum(int(x["wrong"]) for x in sample),0)
        for x in sample:
            if x["kind"]=="repeat":
                self.assertEqual(x["class_only"],"need_id")
            elif x["kind"]!="normal":
                self.assertEqual(x["allowed"],"0")
        for name in meta("selection")["eligible"]:
            self.assertGreaterEqual(sum(int(x["success"]) for x in sample if x["name"]==name
                                        and x["kind"]=="normal"),5)

    def test_stage_order_and_motion(self):
        attempts = rows("reaches")+rows("by_id")
        self.assertEqual(len({x["seed"] for x in attempts}),len(attempts))
        eligible = set(meta("selection")["eligible"])
        for stage in ("solo","multiple","by_id"):
            sample = [x for x in attempts if x["stage"]==stage]
            self.assertEqual(eligible,{x["request"] for x in sample})
            passed = set()
            for name in eligible:
                group = [x for x in sample if x["request"]==name]
                if sum(int(x["success"]) for x in group)>=.9*len(group) and not any(
                        int(x["wrong"]) or int(x["collision"]) for x in group):
                    passed.add(name)
            eligible = passed
            if stage=="multiple":
                self.assertEqual(set(meta("reach")["passed"]),passed)
            for x in sample:
                self.assertEqual(x["reason"]=="allow",bool(int(x["command"])))
                if int(x["success"]):
                    self.assertEqual(x["command"],"1")
                    self.assertLessEqual(float(x["shift_mm"]),2)
                    self.assertGreaterEqual(float(x["gap_mm"]),30)
                    self.assertLessEqual(float(x["final_xy_mm"]),20)
                    self.assertLessEqual(float(x["final_dz_mm"]),15)
        self.assertEqual(Counter(x["side"] for x in rows("by_id")),{"left":5,"right":5})
        self.assertEqual({x["expected"] for x in rows("by_id")},{"block","second_block"})
        self.assertEqual({x["seed"] for x in rows("idle")},{x["seed"] for x in rows("reaches") if int(x["command"])})
        for f,m in (("reaches","reach"),("by_id","by_id")):
            self.assertEqual(sum(int(x["command"]) for x in rows(f))*90,meta(m)["samples"])

    def test_truth_boundary(self):
        for filename, funcs in (("multi_reach",{"plan","decide","preview"}),("id_reach",{"decide"}),
                                ("scene_view",{"observe","crosscheck","choose"})):
            module = ast.parse((SRC/("phase09_"+filename+".py")).read_text())
            methods = [n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in funcs]
            self.assertEqual(len(methods),len(funcs))
            for method in methods:
                forbidden = {"xpos","labels","seed","layout","truth","gt","props","score","capture"}
                for n in ast.walk(method):
                    if isinstance(n,ast.Name):
                        self.assertNotIn(n.id,forbidden)
                    if isinstance(n,ast.Attribute):
                        self.assertNotIn(n.attr,forbidden)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV needed for camera interface tests")
class MultiInterface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(SRC))
        try:
            import phase09_scene_view
            cls.api = phase09_scene_view
        finally:
            sys.path.pop(0)

    def test_camera(self):
        cam = self.api.ins.Camera(np.array([.1,.2,1.]),np.eye(3),90.,(101,101))
        np.testing.assert_allclose(cam.plane([[50,50],[51,50]],.1),
                                   [[.1,.2,.1],[.1+1.8/101,.2,.1]])
        self.assertEqual(self.api.cat.class_id("second_block"),self.api.cat.class_id("block"))
        self.assertEqual(self.api.cat.class_id("cross"),-1)

    def test_identity_and_lost_observations(self):
        api = self.api
        tracker = api.Tracker()
        def item(x):
            return api.Observation(-1,1,"block",.96,[1,2,3,4],np.ones((2,2),bool),
                                   np.array([x,0,0]),np.zeros(3),np.ones(3),None,1.,
                                   "non_target","visible",None,confirmed=True)
        first = tracker.update([item(.1),item(.2)])
        self.assertIsNone(api.choose(first,"block",0)[0])
        tracker.update([item(.2),item(.1)])
        group = tracker.update([item(.201),item(.099)])
        self.assertEqual(api.choose(group,"block")[1],"need_id")
        self.assertIs(api.choose(group,"block",0)[0],group[1])
        group[1].status = "occluded"
        self.assertIsNone(api.choose(group,object_id=0)[0])
        tracker.update([])
        self.assertEqual(api.choose(tracker.update([item(.1)]),object_id=0)[1],"not_observed")
