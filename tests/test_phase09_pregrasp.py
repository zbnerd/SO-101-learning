"""Unit tests and immutable Kaggle evidence checks. No training or simulation."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
import phase09_presence as presence
import phase09_prepose as pose
import phase09_routes as routes
import phase09_watch as watch


def table(name):
    with (ROOT/"results/phase09-pregrasp-v1"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def instance(rgb,stamp,id=0):
    item=SimpleNamespace(object_id=id,class_id=1,top=np.array([.1,.1,.028]),
                         position=np.array([.1,.1,.014]),dimensions=np.full(3,.028),
                         streak=1,confirmed=True,status="visible")
    return pose.Instance(item,None,stamp,"PRESENT",np.asarray(rgb))


class Safety(unittest.TestCase):
    def test_absence_requires_evidence(self):
        sample = [True,0,0,0,False,"missing"]
        self.assertEqual(presence.decide(*sample),"ABSENT")
        self.assertEqual(presence.decide(*sample,tracked=True),"LOST")
        self.assertEqual(presence.decide(False,*sample[1:]),"OUT_OF_VIEW")
        self.assertEqual(presence.decide(True,0,1,0,False,"missing"),"UNCERTAIN")
        self.assertEqual(presence.decide(True,1,0,30,True,"visible"),"SELF_OCCLUDED")

    def test_swap(self):
        old=instance([200,0,0],0.,5)
        new=instance([0,0,200],.1)
        self.assertNotEqual(watch.match([old],[new],0),"ok")
        self.assertNotEqual(watch.match([old],[old],0),"ok")
        ok=instance([200,1,2],.5)
        self.assertNotEqual(watch.match([old],[ok],1),"ok")
        self.assertEqual(watch.match([old],[ok],0),"ok")
        self.assertEqual(ok.item.object_id,5)

    def test_timestamps(self):
        self.assertEqual(watch.timely(2,2,3,.1),"order")
        self.assertEqual(watch.timely(4,2,3,.1),"order")
        self.assertEqual(watch.timely(3,2,10,.1),"stale")
        state=SimpleNamespace(q=np.zeros(6),velocity=np.zeros(6))
        self.assertEqual(watch.ready(1,4,.1,state,state,2,1),"replaced")
        self.assertEqual(watch.ready(1,4,.51,state,state,1,1),"timeout")

    def test_endpoint(self):
        a=np.array([0.,0.,0.,0.,0.,.48])
        for quintic in (False,True):
            x=routes.segment(a,np.ones(6)*.1,a+.1,30,quintic)
            np.testing.assert_allclose(x[-1,:5],.1)
            np.testing.assert_allclose(x[:,5],.48)
        self.assertAlmostEqual(pose.wrap(np.pi),0.)
        self.assertAlmostEqual(pose.wrap(np.pi/2,np.pi/2),0.)

    def test_glasses_cause(self):
        labels=table("glasses")
        self.assertEqual([int(x["hidden_px"]) for x in labels],[0,1,2,0,0])
        for x in labels:
            self.assertEqual(x["raised_px"],x["arm_px"])
            self.assertEqual(x["status"]=="occluded",int(x["raised_px"])>0)
            self.assertEqual(x["confirmed"],"1")

    def test_rotation(self):
        records=table("rotation")
        self.assertEqual(len({r["seed"] for r in records}),119)
        self.assertEqual(len([r for r in records if r["split"]=="test"]),85)
        for x in json.loads((ROOT/"results/phase09-pregrasp-v1/candidates.json").read_text()):
            if x["q"]:
                self.assertAlmostEqual(x["q"][-1],.48)
                self.assertLessEqual(x["width"],pose.OPEN_M)
                self.assertGreaterEqual(x["pre"][2]-x["grasp"][2],.05)

    def test_route_trials(self):
        rows=table("routes")
        self.assertEqual(len(rows),168)
        self.assertEqual(sum(int(r["wrong"])+int(r["collision"]) for r in rows),0)
        for seed in set(r["seed"] for r in rows):
            self.assertEqual({r["mode"] for r in rows if r["seed"]==seed},{"cubic","quintic","search"})

    def test_secondary_view(self):
        g=[r for r in table("recheck") if r["split"]=="test" and r["case"]=="glasses"]
        for camera,expected in [("0.0",1),("0.29",5)]:
            self.assertEqual(sum(r["status"]=="allow" for r in g if r["dy"]==camera),expected)
        self.assertTrue(all(not r["stop"] for r in g))

    def test_identity(self):
        g=[r for r in table("identity") if r["split"]=="test"]
        self.assertEqual(sum(int(r["correct"]) for r in g),319)
        self.assertTrue(all(r["linked"]==r["correct"] for r in g))
        self.assertTrue(all(r["linked"]=="0" for r in g if r["case"]=="replace" and int(r["frame"])>=21))

    def test_paired_holdout(self):
        g=table("parked")
        for v in ("fixed","fusion"):
            group=[r for r in g if r["method"]==v]
            self.assertEqual(len(group),42)
            self.assertEqual(len({r["seed"] for r in group}),42)
            self.assertTrue(all(r["wrong"]==r["collision"]=="0" for r in group))
            self.assertTrue(all(int(r["changes"])<=2 for r in group))
            holdout=[r for r in group if int(r["seed"])%100>=3]
            self.assertEqual(len(holdout),21)
            self.assertEqual(sum(int(r["success"]) for r in holdout),6 if v=="fixed" else 13)
        trace=table("parked_trace")
        self.assertTrue(all(float(r["cmd_jaw"])==.48 and float(r["gap_mm"])>=30 for r in trace))
        for r in g:
            if r["started"]!="1":
                self.assertEqual(r["success"],"0")
                continue
            segment=[a for a in trace if a["seed"]==r["seed"] and a["method"]==r["method"]]
            self.assertEqual(len(segment),int(r["frames"]))
            passed=(r["status"]=="finished" and len(segment)>=15
                    and all(float(a["shift_mm"])<=2 for a in segment)
                    and all(float(a["step_mm"])<=1 and float(a["angle"])<=10 and
                            float(a["err_mm"])<=5 for a in segment[-15:]))
            self.assertEqual(int(passed),int(r["success"]))

    def test_frozen_proposals(self):
        rows=table("patch_accuracy")
        for split in ("test","variant","unknown","partial","validation"):
            group=[r for r in rows if r["split"]==split]
            self.assertEqual(len(group),5)
            self.assertEqual(len({(x["known"],x["other"]) for x in group}),1)
            self.assertTrue(all(int(x["correct"])<=int(x["known"]) for x in group))

    def test_temporal_pairs(self):
        g=table("temporal")
        ref={(x["seed"],x["frame"],x["delay"]) for x in g if x["method"]=="hold"}
        self.assertEqual(len(ref),480)
        for method in ("velocity","vision","hybrid","joints","both","tcp"):
            group=[x for x in g if x["method"]==method]
            self.assertEqual(len(group),len(ref))
            self.assertEqual({(x["seed"],x["frame"],x["delay"]) for x in group},ref)
            self.assertTrue(all(2202000<=int(x["seed"])<2202016 for x in group))
