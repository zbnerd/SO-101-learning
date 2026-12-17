"""Pure invariants and integrity of results produced on Kaggle. No simulator rollout here."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
import phase09_feedback as fb


def cube(object_id, mm):
    return SimpleNamespace(object_id=object_id, class_name="block", position=np.array([mm,0,14])/1000,
                           streak=3, confirmed=True, status="visible", uncertainty_mm=1.)


class TrackChecks(unittest.TestCase):
    def test_sensor_order_and_clock(self):
        self.assertEqual(fb.freshness(12,9,14,50),"fresh")
        for n in (9,6,15):
            self.assertEqual(fb.freshness(n,9,14,50),"order")
        self.assertEqual(fb.freshness(12,9,19,10),"stale")
        self.assertEqual(fb.freshness(12,9,12,201),"stale")

    def test_duplicate_swap_and_lost(self):
        last = [cube(9,0),cube(3,90)]
        new = [cube(0,88),cube(1,4)]
        self.assertEqual(fb.associate(last,new,0,.015),"ok")
        self.assertEqual([o.object_id for o in new],[3,9])
        self.assertEqual(fb.associate(last,new[1:],0,.015),"count")
        self.assertEqual(fb.associate(last,new,1,.015),"unexplained")
        new[1].status = "occluded"
        self.assertEqual(fb.associate(last,new,0,.015),"occluded")
        self.assertEqual(fb.associate([cube(2,1),cube(3,8)],[cube(0,6),cube(1,3)],0,.015),"ambiguous")
        self.assertEqual(fb.associate([cube(2,1)],[cube(0,35)],0,.015),"ambiguous")

    def test_no_late_plan(self):
        self.assertEqual(fb.correction(None,None,None,59),(None,"too_late"))


class ObservationEvidence(unittest.TestCase):
    path = ROOT/"results/phase09-servo-v1"

    def read(self, name):
        import csv
        with (self.path/(name+".csv")).open() as stream:
            return list(csv.DictReader(stream))

    def info(self, name):
        import json
        return json.loads((self.path/(name+".json")).read_text())

    def digest(self, path):
        from hashlib import sha256
        return sha256(path.read_bytes()).hexdigest()

    def test_regression_and_reference(self):
        meta = self.info("reobserve")
        for name, digest in meta["metrics"].items():
            self.assertEqual(digest,self.digest(self.path/name))
        self.assertEqual(meta["source"],self.digest(ROOT/"research/phase09_reobserve.py"))
        self.assertEqual(meta["prior"],self.digest(self.path.parent/"phase09-stability-v1/stable_reach.csv"))
        rows = self.read("reobserve_static")
        self.assertEqual({int(r["seed"]) for r in rows},set(range(1060200,1060220)))
        self.assertEqual(sum(int(r["success"]) for r in rows),18)
        self.assertTrue(all(r["match"]=="1" for r in rows))
        pairs = self.read("reobserve")
        self.assertEqual(len(pairs),384)
        for ref,expected in [("home",0),("pose",26)]:
            group = [r for r in pairs if r["reference"]==ref]
            self.assertEqual(sum(int(r["correct"]) for r in group),expected)
            self.assertEqual(len({(r["seed"],r["frame"]) for r in group}),192)

    def test_track_window(self):
        from phase09_track import lock
        meta = self.info("track")
        self.assertEqual(meta["source"],self.digest(ROOT/"research/phase09_track.py"))
        self.assertEqual(meta["csv"],self.digest(self.path/"track.csv"))
        rows = [dict(r,frame=int(r["frame"]),wrong=int(r["wrong"]),correct=int(r["correct"]))
                for r in self.read("track") if int(r["frame"])]
        self.assertEqual(lock(rows),meta["end"])
        valid = [r for r in rows if 6<=r["frame"]<=meta["end"]]
        self.assertEqual((len(valid),sum(r["correct"] for r in valid)),(189,171))
        self.assertEqual(sum(r["wrong"] for r in valid),0)
        self.assertEqual(lock([dict(r,wrong=1) for r in rows]),0)

    def test_gate_before_motion(self):
        from phase09_pbvs import update
        from unittest.mock import patch
        with patch.object(fb,"correction",return_value=(np.zeros((90,6)),"ready")):
            with patch.object(fb,"safe",return_value="path") as safety:
                from time import perf_counter
                self.assertEqual(update(None,None,[],None,90,perf_counter()),(None,"path"))
                safety.assert_called_once()
            with patch.object(fb,"safe",return_value="clear"):
                self.assertEqual(update(None,None,[],None,90,perf_counter()-1),(None,"expired_plan"))

    def test_held_out_and_source_hashes(self):
        meta = self.info("servo")
        for f,digest in meta["sources"].items():
            alias = "phase09_pbvs.py" if f=="phase09_servo.py" else f
            self.assertEqual(self.digest(ROOT/"research"/alias),digest)
        for f,digest in meta["files"].items():
            if f.endswith(("_steps.csv",".mp4","_example.csv")):
                continue
            self.assertEqual(self.digest(self.path/f),digest)
        self.assertEqual(meta["track_csv"],self.info("track")["csv"])
        self.assertEqual(meta["end"],self.info("track")["end"])
        validation = self.read("servo_val")
        held = self.read("servo")
        groups = [{r["seed"] for r in self.read(k)} for k in
                  ("reobserve_static","reobserve","track","servo_val","servo")]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        self.assertEqual(len(held),meta["attempts"])
        self.assertEqual(sum(int(r["delivered"] or 0) for r in held),meta["samples"])
        self.assertEqual(len(self.read("servo_events")),meta["snapshots"])
        lock = self.info("servo_lock")
        self.assertEqual({r["hz"] for r in validation},{"5","10"})
        self.assertEqual({r["hz"] for r in held if r["mode"] in "CD"},{str(lock["hz"])})
        for key in {(r["case"],r["seed"]) for r in held}:
            group = [r for r in held if (r["case"],r["seed"])==key]
            self.assertEqual(sorted(r["mode"] for r in group),list("ABCD"))
            self.assertEqual(len({r["started"] for r in group}),1)

    def test_control_outcomes_and_timestamp_order(self):
        for prefix in ("servo","servo_val"):
            for r in self.read(prefix):
                if r["success"]=="1":
                    self.assertEqual((r["delivered"],r["wrong"],r["collision"]),("90","0","0"))
                    self.assertLessEqual(float(r["max_shift_mm"]),2.)
                    self.assertGreaterEqual(float(r["min_gap_mm"]),30.)
                    self.assertLessEqual(float(r["final_xy_mm"]),20.)
                    self.assertLessEqual(float(r["final_z_mm"]),15.)
                if r["mode"]=="A":
                    self.assertEqual(int(r["corrections"]),0)
            previous = {}
            for e in self.read(prefix+"_events"):
                key = e["mode"],e["hz"],e["seed"]
                if e["accepted"]=="1":
                    self.assertGreater(int(e["frame"]),previous.get(key,0))
                    self.assertLessEqual(int(e["received"])-int(e["frame"]),6)
                    self.assertLessEqual(float(e["receive_ms"]),200)
                    previous[key] = int(e["frame"])
                if e["corrected"]=="1":
                    self.assertEqual(e["plan_status"],"clear")
                    self.assertEqual(e["accepted"],"1")
                    self.assertLessEqual(float(e["apply_ms"]),501)

    def test_examples_match_final_tcp(self):
        summary = {(r["seed"],r["mode"]):r for r in self.read("servo") if r["started"]=="1"}
        for r in self.read("servo_path"):
            row = summary[r["seed"],r["mode"]]
            if r["frame"]==row["delivered"]:
                delta = [float(r["tcp_"+k])-float(r["goal_"+k]) for k in "xyz"]
                self.assertAlmostEqual(np.linalg.norm(delta)*1000,float(row["final_xyz_mm"]),places=5)
