"""9j sensor contracts, deterministic scoring fixtures and archived Kaggle consistency."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
import phase09_lift_audit as audit
import phase09_lift_control as ctl

OUT = ROOT/"results/phase09-lift-v1"
SPLITS = ("validation","regression","stress","test")


def read(name):
    with (OUT/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def config(name):
    return json.loads((OUT/(name+".json")).read_text())


class Guard(unittest.TestCase):
    def test_permission(self):
        def check(force, status="finished"):
            return ctl.admission(status, [(28, *force)]*3, 38, 28)
        self.assertEqual(check((2,2)), "bilateral_candidate")
        self.assertEqual(check((2,2), "close_warning"), "incomplete")
        self.assertEqual(check((1,0)), "unilateral")
        self.assertEqual(check((0,1)), "unilateral")
        self.assertEqual(check((2,13)), "excessive_force")
        self.assertEqual(check((2,np.nan)), "invalid")
        self.assertEqual(ctl.admission("finished", [(23,0,0)]*3,38,28), "empty")
        self.assertEqual(ctl.admission("finished", [(28,1,1),(28,1,0),(28,1,1)],38,28),
                         "unstable")

    def test_live_stop(self):
        for x, alarm in [([.15,2],""),
                         ([0,2],"unilateral"), ([0,0],"grip_loss"),
                         ([np.inf,0],"invalid"), ([2,12.1],"excessive_force")]:
            self.assertEqual(ctl.monitor(x, False, False, 0), alarm)
        self.assertEqual(ctl.monitor([2,2], True, False, 0), "collision")
        self.assertEqual(ctl.monitor([2,2], False, False, -.021), "suspect_slip")

    def test_hold_loaded_ctrl_not_measured_jaw(self):
        q = np.array([0.,0.,0.,0.,0.,.30])
        goal = np.array([0.,0.,0.,0.,0.,.27])
        s = SimpleNamespace(q=q, ctrl=goal, tcp=np.zeros(3))
        with patch.object(ctl.arm,"pose",return_value=(s.tcp,0)), \
                patch.object(ctl.arm,"solve",side_effect=lambda p,q,x,y,j,t: np.r_[x,0,0,j]), \
                patch.object(ctl.arm,"preview",return_value="clear"):
            u, status = ctl.vertical(None,s,None,2)
        self.assertEqual(status,"clear")
        self.assertEqual(u.shape,(120,6))
        self.assertTrue(np.all(u[:,5]==goal[5]))
        self.assertTrue(np.allclose(u[59:,2],.05))

    def test_fixed_gripper_frame(self):
        def body(x, r):
            return SimpleNamespace(xpos=np.array(x), xmat=np.array(r).ravel())
        rot = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        positions = dict(gripper=body([0,0,0],np.eye(3)),block=body([1,0,0],np.eye(3)))
        d = SimpleNamespace(body=positions.get)
        a, r, _ = audit.relative(d)
        positions.update(gripper=body([2,3,4],rot),block=body([2,4,4],rot))
        b, s, _ = audit.relative(d)
        np.testing.assert_allclose(a,b)
        self.assertAlmostEqual(audit.angle(r,s),0)


class Criteria(unittest.TestCase):
    def setUp(self):
        self.x = [dict(height_mm=min(i/20,1)*50, tcp_mm=min(i/20,1)*50,
                       slip_mm=0., turn_deg=0., both=1, free=int(i>0), other=0,
                       lateral_mm=0., tilt_deg=0., left_n=2., right_n=2., left_t=.1,
                       right_t=.1, normal_z=0., tangent_z=.2, limit_n=6., load_n=.2,
                       v_peak=0., a_peak=0., az=0.) for i in range(1221)]

    def score(self):
        return audit.classify(self.x,1,"",1/600,14)

    def test_duration(self):
        self.assertEqual(self.score()["hold"],1)
        self.x.pop()
        self.assertEqual(self.score()["hold"],0)

    def test_tcp_only_or_supported(self):
        for point in self.x:
            point["height_mm"] = 0.
        self.assertEqual(self.score()["lift"],0)
        for point in self.x:
            point.update(height_mm=50.,free=0)
        self.assertEqual(self.score()["lift"],0)

    def test_subframe_failure(self):
        for field, val in (("height_mm",44.9), ("both",0), ("slip_mm",2.01),
                           ("turn_deg",5.01), ("free",0), ("other",1)):
            saved = self.x[333][field]
            self.x[333][field] = val
            outcome = self.score()
            self.assertEqual(outcome["lift"],1)
            self.assertEqual(outcome["hold"],0)
            if field == "free":
                self.assertEqual((outcome["drop"],outcome["recontacts"]),(0,1))
            self.x[333][field] = saved


class Archived(unittest.TestCase):
    def test_locked_splits(self):
        used = set()
        for split in SPLITS:
            cfg = config(split)
            for key in ("scripts","thresholds","dt","gravity","hz","substeps"):
                self.assertEqual(cfg[key],config("test")[key])
            start, n = cfg["seeds"]
            events = read(split+"_trials")
            seeds = set(int(x["seed"]) for x in events)
            self.assertEqual(set(range(start,start+n)),seeds)
            self.assertFalse(seeds & used)
            used.update(seeds)
            for seed in seeds:
                group = [x for x in events if int(x["seed"])==seed]
                if split=="stress":
                    self.assertCountEqual([x["condition"] for x in group],list(cfg["stress"]))
                else:
                    self.assertCountEqual([x["method"] for x in group],["opening","adaptive"])
        self.assertGreaterEqual(config("test")["seeds"][1],30)
        for name, digest in cfg["scripts"].items():
            if name.startswith("phase09_lift"):
                code = (ROOT/"research"/name).read_bytes().rstrip()
                self.assertIn(digest,[hashlib.sha256(code+b"\n"*n).hexdigest() for n in range(3)])

    def test_regression_including_refusals(self):
        with (OUT.parent/"phase09-contact-v1/contact.csv").open() as stream:
            old = {(x["seed"],x["method"]):x for x in csv.DictReader(stream)}
        current = read("regression_trials")
        self.assertEqual(len(current),32)
        for row in current:
            before = old[row["seed"],row["method"]]
            for key in ("status","prediction","qualified","hit"):
                self.assertEqual(before[key],row[key])
            if before["peak_n"]:
                for key in ("push_mm","peak_n"):
                    self.assertAlmostEqual(float(before[key]),float(row[key]),places=5)

    def test_no_threshold_relaxation(self):
        for previous, current in zip(read("v1_validation_trials"), read("validation_trials"), strict=True):
            for key in ("seed","method","qualified","lift","hold","pipeline"):
                self.assertEqual(previous[key],current[key])

    def test_decisions(self):
        for split in SPLITS:
            for row in read(split+"_trials"):
                self.assertEqual(int(row["pipeline"]),int(row["hold"])*int(row["qualified"]))
                if int(row["permit"]):
                    self.assertEqual(row["status"],"finished")
                    self.assertEqual(row["decision"],"bilateral_candidate")
                    self.assertAlmostEqual(float(row["sim_s"]),float(row["start_s"]))
                    for key, limit in zip(("cmd_v","cmd_a","cmd_jerk"),ctl.arm.MAX_RATE):
                        self.assertLessEqual(float(row[key]),limit)
                if int(row["hold"]):
                    self.assertEqual(int(row["lift"]),1)
                    for key in ("collision","overload","drop","lost_samples","recontacts","safety_stop"):
                        self.assertEqual(int(row[key]),0)
                    self.assertGreaterEqual(float(row["hold_s"]),2)
                    self.assertGreaterEqual(float(row["hold_min_mm"]),45)
                    self.assertLessEqual(float(row["slip_max"]),2)
                    self.assertLessEqual(float(row["turn_max"]),5)
                    self.assertLess(float(row["balance_max_n"]),.0001)
            for d in read(split+"_negatives"):
                self.assertNotEqual(d["decision"],"bilateral_candidate")
                self.assertEqual(int(d["grants"] or 0),0)

    def test_footage_and_counts(self):
        for split in ("test","stress"):
            movie = config(split+"_comparison")
            self.assertEqual(movie["decoded"],max(v["frames"] for v in movie["checked"])+30)
            self.assertLess(movie["max_pixel_mae"],10)
            self.assertEqual(len(set(c["seed"] for c in movie["checked"])),1)
            for c in movie["checked"]:
                frames = [x for x in read("sequence") if x["split"]==split and
                          x["method"]==c["method"] and x["condition"]==c["condition"]]
                self.assertEqual(len(frames),c["frames"])
                self.assertEqual(len({x["jaw_cmd"] for x in frames}),1)
                self.assertLess(c["max_error_mm_or_n"],.0001)
        for row in read("summary"):
            events = [r for r in read(row["split"]+"_trials") if
                      (r["condition"],r["method"])==(row["condition"],row["method"])]
            self.assertEqual(len(events),int(row["attempts"]))
            for k in ("lift","hold","permit","pipeline","qualified","hit"):
                self.assertEqual(sum(int(x[k]) for x in events),int(row[k]))


if __name__ == "__main__":
    unittest.main()
