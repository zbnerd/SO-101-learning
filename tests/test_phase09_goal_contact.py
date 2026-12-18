"""Independent checks for measured cube offsets and post-test swaps."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
# Geometry checks require neither learned weights nor local torch inference.
with patch.dict(sys.modules, {"phase09_transfer":SimpleNamespace(identity=None)}):
    from phase09_goal_height import bottom, estimate, project, yaw_frame
    from phase09_goal_inputs import GROUPS, shapley
    from phase09_goal_history import replace_history

DIR = ROOT/"results/phase09-goal-contact-v1"
OLD = ROOT/"results/phase09-goal-v1"


def read(name, base=DIR):
    with (base/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


class Geometry(unittest.TestCase):
    def test_symmetric_interaction(self):
        # Each of the two players gets its linear term and half the interaction.
        np.testing.assert_allclose(shapley([0, 1, 2, 9],2),[4,5])

    def test_tilted_box(self):
        t = np.array([.12,.3,.023])
        half = np.array([.014,.012,.015])
        signs = np.array(list(itertools.product([-1,1],repeat=3)))
        for tilt in (0,.22,1.5,2.3):
            R = yaw_frame(tilt)[[2,0,1],:]@yaw_frame(.12)
            self.assertAlmostEqual(bottom(t,R,half),(t+(signs*half)@R.T)[:,2].min())

    def test_fixed_grasp_and_clearance_sign(self):
        tcp = np.array([.18,.15,.018])
        R = yaw_frame(.6)
        held = estimate(tcp,R,.028,.2,tcp[:2])
        for dz in (-.0001,.0,.0007):
            self.assertAlmostEqual(project(tcp+[0,0,.004+dz],R,held,.004),dz)


class Archived(unittest.TestCase):
    def test_no_motion_changes(self):
        source = {(x["seed"],x["mode"]):x for x in read("goal_test",OLD)
                  if x["mode"]!="history"}
        seen = set()
        for r in read("height_trials"):
            key = r["seed"],r["mode"]
            self.assertNotIn(key,seen)
            seen.add(key)
            old = source[key]
            for field in ("entry","shape","complete","reason","qualified"):
                self.assertEqual(r[field],old[field])
            self.assertAlmostEqual(float(r["closest_mm"]),float(old["closest_mm"]),places=6)
        self.assertEqual(seen,set(source))

    def test_event_identity(self):
        for name in ("height","swap"):
            trials = {(r["seed"],r["mode"]):r for r in read(name+"_trials")}
            visited = set()
            for r in read(name+"_events"):
                key = r["seed"],r["mode"]
                self.assertNotIn((*key,r["event"]),visited)
                visited.add((*key,r["event"]))
                z = float(r["dz_mm"])
                self.assertAlmostEqual(float(r["cube_z_mm"])-float(r["tcp_z_mm"]),z)
                self.assertAlmostEqual(np.hypot(float(r["horizontal_mm"]),z),float(r["distance_mm"]))
                if r["event"]=="MINIMUM":
                    self.assertAlmostEqual(float(trials[key]["closest_mm"]),float(r["distance_mm"]))
                if r["event"]=="PLACE":
                    self.assertAlmostEqual(float(r["tcp_z_mm"])-float(r["floor_mm"])
                                           -float(r["reach_mm"]),float(r["gap_mm"]))
                    self.assertLessEqual(float(trials[key]["min_bottom_mm"]),float(r["gap_mm"])+1.e-10)
            for key,r in trials.items():
                self.assertEqual(sum(item[:2]==key for item in visited),
                                 7*int(r.get("support_check",1)))

    def test_same_starts_and_footprints(self):
        ref = {r["seed"]:r["entry"] for r in read("height_trials")}
        swap = read("swap_trials")
        self.assertEqual(len(swap),24)
        self.assertEqual({(r["seed"],r["mode"]) for r in swap},
                         set(itertools.product(ref,("lower","close"))))
        for r in swap:
            self.assertEqual(ref[r["seed"]],r["entry"])
        runs = json.loads((DIR/"runs.json").read_text())["versions"]
        self.assertEqual(len(runs),5)
        for run in runs:
            self.assertTrue(run["is_private"])
            self.assertFalse(run["enable_gpu"] or run["enable_internet"])
            for name,digest in run["scripts"].items():
                data = (ROOT/"research"/name).read_text().strip().encode()
                self.assertEqual(hashlib.sha256(data).hexdigest(),digest)
            for name,digest in run["outputs"].items():
                self.assertEqual(hashlib.sha256((DIR/name).read_bytes()).hexdigest(),digest)

    def test_floor_gap_and_support(self):
        for r in read("height_trials"):
            if r["reason"] == "no_support":
                self.assertGreater(float(r["min_bottom_mm"]), 0)
                self.assertEqual(int(r["loaded_steps"]), 0)
                self.assertEqual(float(r["peak_load_n"]), 0)
                self.assertEqual(int(r["trim"]), 2)
            else:
                self.assertGreater(float(r["last_min_n"]), .08)
                self.assertLess(float(r["last_max_n"]), 3)

    def test_size_pairs_and_original_commands(self):
        rows = read("size_trials")
        old = {(r["seed"],r["policy"]):r for r in read("jaw_test",OLD)}
        keys = [(int(r["seed"]),int(r["mm"]),r["policy"]) for r in rows]
        self.assertCountEqual(keys, itertools.product(range(2963000,2963006),
                                                      (20,25,28,30,35),("act","fsm")))
        for _,group in itertools.groupby(sorted(rows,key=lambda r:(r["seed"],r["mm"])),
                                         key=lambda r:(r["seed"],r["mm"])):
            a,b = group
            self.assertEqual(a["prefix"],b["prefix"])
            for r in (a,b):
                if r["mm"]=="28":
                    self.assertEqual(r["prefix"],old[r["seed"],r["policy"]]["command_sha"])
                self.assertEqual(bool(r["prefix"]),bool(int(r["entered"])))
                self.assertLessEqual(int(r["permit"]),int(r["full"]))
                if r["full"]=="1":
                    self.assertEqual(int(r["finished_frames"]),50)
                    self.assertEqual(int(r["permit"]),int(r["verdict"]=="bilateral_candidate"))

    def test_rgb_only_control(self):
        rows = read("size_rgb")
        self.assertCountEqual([(int(r["seed"]),r["phase"],int(r["mm"])) for r in rows],
                              itertools.product(range(2963000,2963006),
                                                ("above","close"),(20,25,28,30,35)))
        refs = {(r["seed"],r["phase"]):r for r in rows if r["mm"]=="28"}
        for r in rows:
            base = refs[r["seed"],r["phase"]]
            self.assertEqual(base["history"],r["history"])
            self.assertEqual(base["frame"],r["frame"])
            self.assertAlmostEqual(1000*(float(r["rad"])-float(base["rad"])),
                                   float(r["relative_mrad"]),delta=.0001)
            self.assertEqual(int(r["top_px"])+int(r["wrist_px"])>0,r["mm"]!="28")

    def test_closure_input_decomposition(self):
        events = {(r["seed"],r["mode"]):r for k in ("height","swap")
                  for r in read(k+"_events") if r["event"]=="GRASP"}
        rows = read("inputs")
        self.assertCountEqual([int(r["seed"]) for r in rows],range(2964000,2964012))
        for r in rows:
            goal = events[r["seed"],"goal"]
            close = events[r["seed"],"close"]
            self.assertEqual(r["entry"],goal["entry"])
            self.assertLess(float(r["sum_error_rad"]),1e-10)
            # Capture refreshes FK after the last substep. The event tape reads before refresh.
            self.assertAlmostEqual(float(r["measured_mm"]),float(goal["tcp_z_mm"])-
                                   float(close["tcp_z_mm"]),delta=1e-4)
            delta = float(r["delta_mm"])
            self.assertAlmostEqual(float(r["goal_z_mm"])-float(r["ctrl_z_mm"]),delta)
            self.assertAlmostEqual(sum(float(r[k+"_mm"]) for k in GROUPS),delta)

    def test_only_displacements_changed(self):
        x = np.arange(65,dtype=float)
        context = np.full(48,-.002)
        y = replace_history(x,context)
        np.testing.assert_array_equal(x,np.arange(65))
        np.testing.assert_array_equal(y[:6],x[:6])
        np.testing.assert_array_equal(y[6:54],context)
        np.testing.assert_array_equal(y[54:],x[54:])

    def test_history_control(self):
        runs = read("history_control")
        old = {r["seed"]:r for r in read("height_trials") if r["mode"]=="goal"}
        self.assertCountEqual([r["seed"] for r in runs],list(old))
        self.assertEqual(len({r["context"] for r in runs}),1)
        for r in runs:
            for field in ("entry","shape"):
                self.assertEqual(r[field],old[r["seed"]][field])
            if int(r["complete"]):
                self.assertGreater(float(r["last_min_n"]),.08)
                self.assertLessEqual(float(r["min_bottom_mm"]),0)
                self.assertEqual(int(r["collision"])+int(r["unexpected"])+int(r["drop"]),0)
        totals = json.loads((DIR/"summary.json").read_text())["history"]
        for field in ("complete","strict","collision","unexpected","drop"):
            self.assertEqual(totals[field],sum(int(r[field]) for r in runs))
