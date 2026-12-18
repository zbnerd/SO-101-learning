"""Check matched interventions, retained command safety and frozen Kaggle results."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
import phase09_pinch as arm
import phase09_stream_pinch as stream

OUT = ROOT/"results/phase09-act-probe-v1"
OLD = ROOT/"results/phase09-scale-v1"
FIRST = 2951000


def read(name, folder=OUT):
    with (folder/(name+".csv")).open() as file:
        return list(csv.DictReader(file))


class CommandRates(unittest.TestCase):
    def test_stream_matches_full_path_with_boundary_padding(self):
        rng = np.random.default_rng(250)
        for n in [1, 2, 48, 50]:
            start = rng.normal(size=6)
            commands = start+rng.normal(0,.001,(n,6)).cumsum(axis=0)
            tail = np.tile(start,(3,1))
            peaks = []
            for j,u in enumerate(commands):
                peaks.append(stream.stream_rates(tail,u[None],j==n-1))
                tail = np.vstack([tail[1:],u])
            np.testing.assert_allclose(np.max(peaks,axis=0),arm.rates(start,commands))

    def test_stale_and_abrupt_targets_are_rejected_before_preview(self):
        p = SimpleNamespace(lo=-np.ones(6),hi=np.ones(6))
        state = SimpleNamespace(ctrl=np.zeros(6))
        for prev,u,reason in [(np.ones((3,6)),0.,"stale"),(np.zeros((3,6)),.02,"rate"),
                              (np.zeros((3,6)),1.1,"range")]:
            self.assertEqual(stream.preview(p,state,np.full((1,6),u),None,False,
                                         previous=prev,final=False), reason)


class Reproduction(unittest.TestCase):
    def test_paired_axes_and_checkpoint(self):
        config = json.loads((OUT/"runtime.json").read_text())
        gpu = json.loads((OLD/"training.json").read_text())
        self.assertEqual(config["sha256"],gpu["runs"]["act_100"]["sha256"])
        pairs = read("contrasts")
        expected = {(s,k,item,axis,d) for k,n in [(0,30),(45,6),(120,6)]
                    for s in range(FIRST,FIRST+n) for axis in "xy"
                    for item,d in [("cube",4),("cube",30),("bin",30)]}
        self.assertEqual(len(pairs),len(expected))
        self.assertEqual({(int(r["seed"]),int(r["frame"]),r["subject"],r["axis"],
                           int(r["offset_mm"])) for r in pairs},expected)
        for r in pairs:
            self.assertEqual(int(r["positive"]),float(r["projected_mm"])>0)
            self.assertEqual(int(r["negative"]),float(r["projected_mm"])<0)
        self.assertEqual(len(read("removed")),42)

    def test_same_baseline_and_handoff(self):
        cfg = json.loads((OUT/"runtime.json").read_text())
        baseline = {r["seed"]:r for r in read("act_100_trials", OLD)
                    if r["control"]=="linear" and r["mode"]=="raw"}
        trials = read("trials")
        self.assertEqual(len(trials),6*len(cfg["cases"]))
        for seed in range(FIRST,FIRST+6):
            rows = {r["case"]:r for r in trials if int(r["seed"])==seed}
            self.assertEqual(set(rows),set(cfg["cases"]))
            for key in ("initial","first_rgb","first_target"):
                self.assertEqual(rows["base"][key],baseline[str(seed)][key])
            self.assertLess(float(rows["fsm_prefix"]["history_error_rad"]),1e-6)
            self.assertFalse(rows["absent"]["min_mm"])
            for case in ("freeze","zero_history","fsm_prefix","wrist"):
                self.assertEqual(rows[case]["initial"],rows["base"]["initial"])
            for case in ("freeze","zero_history"):
                self.assertEqual(rows[case]["first_target"],rows["base"]["first_target"])

    def test_grasp_prefix_and_emergency_stop(self):
        prior = {r["seed"]:r for r in read("scale_classic",OLD)}
        runs = read("handoff")
        actions = read("handoff_steps")
        self.assertEqual(len(runs),42)
        self.assertEqual(len({(r["seed"],r["policy"],r["start"]) for r in runs}),42)
        for r in runs:
            original = prior[r["seed"]]
            self.assertEqual(r["initial"],original["initial"])
            self.assertEqual(r["same_entry"],"1")
            if r["start"]=="fsm":
                for key in ["frames","bilateral","lift","hold","placed","complete","stable_frame"]:
                    self.assertEqual(r[key],original[key])
                continue
            a=[x for x in actions if all(x[k]==r[k] for k in ["seed","policy","start"])]
            self.assertTrue(a)
            self.assertEqual(sum(int(x["applied"]) for x in a),int(r["issued"]))
            self.assertTrue(all(x["decision"]=="clear" for x in a[:-1]))
            if a[-1]["decision"]!="clear":
                self.assertEqual(a[-1]["applied"],"0")
                self.assertEqual(r["stop"],"SAFE_STOP")
            for x in a:
                if x["applied"]=="1":
                    self.assertTrue((np.array([float(x[k]) for k in ["speed","accel","jerk"]])
                                     <=arm.MAX_RATE).all())

    def test_guard_source_and_gripper_only_handoff(self):
        import hashlib
        import inspect

        body = Path(stream.__file__).read_text().strip()
        frozen = json.loads((OUT/"runs.json").read_text())["stream_sha256"]
        self.assertEqual(hashlib.sha256(body[body.index("def stream_rates"):].encode()).hexdigest(),
                         frozen)
        marker = "mj,m,d,_,(qa,ua,*_)=p.empty"
        self.assertEqual(inspect.getsource(stream.preview).split(marker)[1],
                         inspect.getsource(arm.preview).split(marker)[1])

        def key(r):
            return r["seed"],r["policy"]
        original = {key(r):r for r in read("handoff") if r["start"]=="close"}
        jaw = read("jaw")
        self.assertEqual(len(jaw),18)
        self.assertEqual({key(r) for r in jaw},set(original))
        single = [r for r in read("jaw_steps") if r["step"]=="0"]
        six = {key(r):r for r in read("handoff_steps")
               if r["start"]=="close" and r["step"]=="0"}
        self.assertEqual(len(single),18)
        for r in jaw:
            for field in ("initial","command_sha","history_sha","frame","entry_z_mm"):
                self.assertEqual(r[field],original[key(r)][field])
            self.assertEqual(r["issued"],"50")
            self.assertEqual(r["approved"],r["complete"])
        shadow = {(r["seed"],r["policy"],r["frame"]):r for r in read("handoff_shadow")}
        for r in single:
            baseline = six[key(r)]
            self.assertEqual(r["prediction"],baseline["target"])
            self.assertEqual(r["rgb"],baseline["rgb"])
        for r in read("handoff_steps"):
            if r["step"]=="0":
                prediction = shadow[(*key(r),r["frame"])]
                for field in ("target","rgb"):
                    self.assertEqual(prediction[field],r[field])
