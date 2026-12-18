"""Only unit contracts and archived Kaggle observations. No local simulator."""
import csv
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
import phase09_place_audit as audit
import phase09_place_task as task
import phase09_place_scan as scan

OUT=ROOT/"results/phase09-place-v1"


def data(key,folder=OUT):
    with (folder/(key+".csv")).open() as f:
        return list(csv.DictReader(f))


class Guard(unittest.TestCase):
    def test_support_is_sustained_and_finite(self):
        for samples in ([],[.25]*3,[.25]*3+[.08],[.25]*3+[3.],[np.nan]*4):
            self.assertFalse(task.supported(samples))
        self.assertTrue(task.supported([0]+[.25]*4))

    def test_no_retraction_if_sticky(self):
        for values in (([.2,.0],.48,.26),([0,0],.3,.26),([0,0],.48,0)):
            f,jaw,load=values
            self.assertFalse(task.detached(f,jaw,[load]*4))
        self.assertTrue(task.detached([0,0],.48,[.26]*4))

    def test_bin_geometry(self):
        b=SimpleNamespace(center=np.zeros(2),yaw=np.pi/2,inner=np.array([.2,.174]),name="square_bin")
        p=np.array([.08,0.,.018])
        self.assertAlmostEqual(scan.edge(p,b),.007)
        corners=audit.relative_extents(p,np.eye(3),np.zeros(3),np.eye(3))
        self.assertLess(scan.edge(corners,b).min(),0.)
        b.name="round_bin"
        b.inner[:]=.20
        self.assertAlmostEqual(scan.edge(p,b),.02)

    def test_unseen_floor_and_rim(self):
        self.assertIsNone(scan.measure([np.zeros((0,3))],
            SimpleNamespace(height=.048,center=np.zeros(2),name="round_bin",yaw=0,inner=np.full(2,.2)))[1])


class Recorded(unittest.TestCase):
    def test_experiment_isolation(self):
        val=data("validate")
        self.assertEqual(len(val),20)
        settings={(r["method"],r["release"],r["floor_mode"]) for r in val}
        self.assertEqual(len(settings),5)
        seeds={r["seed"] for r in val}
        for seed in seeds:
            self.assertEqual({(r["method"],r["release"],r["floor_mode"]) for r in val if r["seed"]==seed},settings)
        test=data("test")
        self.assertEqual(sorted(int(r["seed"]) for r in test),list(range(2611000,2611030)))
        self.assertTrue(seeds.isdisjoint(r["seed"] for r in test))
        self.assertEqual(sum(r["shape"]=="round_bin" for r in test),15)
        self.assertTrue(all((r["method"],r["release"],r["floor_mode"])==("B","B","depth") for r in test))

    def test_success_and_failure_denominators(self):
        test=data("test")
        def total(key):
            return sum(int(r[key] or 0) for r in test)
        self.assertEqual([total(k) for k in ("permit","lift","hold","plan_planned","transfer","lower",
                                            "opened","withdraw","physical","strict")],[26,26,26,24,24,24,24,19,19,17])
        self.assertEqual(total("pad_recontact"),5)
        self.assertEqual(total("unexpected")+total("transport_drop")+total("unsupported_open"),0)
        for r in test:
            if r["physical"]=="1":
                self.assertTrue(all(r[k]=="1" for k in ("withdraw","stable15","stable30","stable60","vision")))
                self.assertLess(float(r["arrival_mm"]),5)
            if r["opened"]=="1":
                self.assertTrue(.08<float(r["load"])<3)
                self.assertGreater(float(r["exit_clear"]),.001)
            if r["pad_recontact"]=="1":
                self.assertEqual(r["withdraw"],"0")
                self.assertEqual(r["vision"],"0")
            if r["strict"]=="1":
                self.assertEqual(r["qualified"],"1")
                self.assertLessEqual(float(r["slip_mm"]),2)

    def test_regression(self):
        old=data("sessions",ROOT/"results/phase09-path-v1")
        new=data("regression")
        self.assertEqual(len(new),30)
        for a,b in zip(old,new,strict=True):
            for key in ("seed","shape","status","correct","qualified","permit","lift","hold","post_correct"):
                self.assertEqual(a[key],b[key])
            if a["hold"]=="1":
                for key in ("max_n","ascent_mm","slip_max","push_mm","post_xyz_mm"):
                    self.assertAlmostEqual(float(a[key]),float(b[key]),places=6)
        self.assertEqual(sum(int(r["plan_planned"]) for r in new),25)
        self.assertEqual(sum(int(r["plan_planned"])*int(r["qualified"]) for r in new),24)

    def test_camera_controls(self):
        controls=data("fixtures")
        self.assertEqual(len(controls),48)
        self.assertTrue(all(r["clear"]=="0" for r in controls
                            if r["case"] in ("blocked","occupied","high_floor","far","shifted")))
        self.assertTrue(all(r["visible"]=="0" for r in controls if r["case"] in ("empty","outside","on_rim")))
        # Preserve the falsifying observation. A band cut through a side looked like a top.
        self.assertEqual(sum(r["visible"]=="1" and r["case"]=="raised" for r in controls),4)
        rows=data("surface")
        self.assertEqual(len(rows),96)
        self.assertTrue(all(int(r["surface"])<=int(r["slice_only"]) for r in rows))
        self.assertTrue(all(r["surface"]=="0" for r in rows if float(r["gap_mm"])==18.))

    def test_stop_contacts(self):
        rows=data("stop_contacts")
        self.assertEqual({r["seed"] for r in rows if float(r["normal_n"])>=.15},
                         {r["seed"] for r in data("test") if r["end"]=="sticky"})
        self.assertTrue(all(r["pad"]=="left_pad" and r["other"]=="payload" for r in rows))


    def test_movie_sources(self):
        meta=json.loads((OUT/"media.json").read_text())
        for name,record in meta.items():
            if name=="demo":
                self.assertAlmostEqual(record["seconds"],record["frames"]*record["actual_dt"],places=6)
            else:
                self.assertEqual(max(record["source_frames"]),record["frames"])
                self.assertLess(record["max_mae_40x24"],8)
        baseline=data("validate")+data("test")
        for r in data("replay"):
            prior,=[s for s in baseline if all(r[key]==s[key] for key in ("seed","floor_mode","method","release"))]
            for key in ("physical","nframes","end","strict","vision"):
                self.assertEqual(r[key],prior[key])
            for key in ("duration","slip_mm","peak_pad_n"):
                self.assertAlmostEqual(float(r[key]),float(prior[key]),places=6)
