"""Check the saved reach decisions and archived comparison without any model load."""
import hashlib
import json
import unittest

import numpy as np

from research.phase09_hover_report import ROOT, RESULTS, FOLDER, longest, read


class HoverComparison(unittest.TestCase):
    def test_duration_keeps_one_target(self):
        self.assertEqual(longest(np.zeros((10,4),bool)),0)
        self.assertEqual(longest(np.array([[1,0],[1,0],[0,1],[0,1]],bool)),2)
        self.assertEqual(longest(np.array([[1],[0],[1],[1],[1]],bool)),3)

    def test_old_comparison(self):
        runs = read(FOLDER/"original.csv")
        self.assertEqual(len(runs),20)
        self.assertEqual(max(int(x["loose_any_frames"]) for x in runs),2)
        self.assertEqual(max(int(x["strict_any_frames"]) for x in runs),1)

    def test_unseen_scenes(self):
        folder = RESULTS/"phase09-hover-v2"
        meta = json.loads((folder/"hover.json").read_text())
        self.assertEqual(meta["source"],hashlib.sha256((ROOT/"research/phase09_hover.py").read_bytes()).hexdigest())
        rows = read(folder/"cases.csv")
        prior = read(FOLDER/"cases.csv")
        self.assertEqual(len({x["seed"] for x in rows}),150)
        self.assertEqual({x["seed"] for x in rows if x["split"]=="diagnostic"},
                         {x["seed"] for x in prior})
        for x in rows:
            if x["case"]!="single":
                self.assertEqual(int(x["cube_pixels_truth"]),0)
                self.assertEqual(x["commanded"],"False")
                if x["case"]=="behind_arm":
                    self.assertEqual(x["decision"],"defer")
                continue
            u,v = float(x["pixel_x"]),float(x["pixel_y"])
            scale = 2*(.87-.0285)*np.tan(np.deg2rad(24))/96
            goal = [.13+(47.5-v)*scale,(63.5-u)*scale]
            np.testing.assert_allclose(goal,[float(x["pred_x"]),float(x["pred_y"])])
            if x["success"]=="True":
                for k in ("ever","dwell","stopped","opened","stable"):
                    self.assertEqual(x[k],"True")
                self.assertEqual(x["touched"],"False")
                self.assertGreaterEqual(float(x["min_gap_mm"]),30)
