"""Verify paired wrist probes against the archived A and C measurements."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"results"
DIR = ROOT/"phase09-wrist-probe-v1"


def read(name):
    with (DIR/name).open() as stream:
        return list(csv.DictReader(stream))


class WristIntervention(unittest.TestCase):
    def test_timestamps_and_hold(self):
        rows, curves = read("wrist.csv"), read("hold.csv")
        meta = json.loads((DIR/"wrist.json").read_text())
        self.assertEqual((len(rows),len(curves)), (10,1210))
        self.assertEqual(meta["references"]["count"],34)
        for label in "AC":
            past = json.loads((ROOT/f"phase09-delay-mask-v1/mask_{label}.json").read_text())
            self.assertEqual(past["weights"]["bc"],meta["weights"])
            for ep in past["episodes"]:
                def matches(r):
                    return r["condition"]==label and int(r["seed"])==ep["seed"]
                row, = filter(matches,rows)
                seq = list(filter(matches,curves))
                self.assertEqual([int(x["frame"]) for x in seq], list(range(121)))
                for code,j in (("w",3),("s",1)):
                    orig = [float(x[f"original_{code}_deg"]) for x in seq]
                    np.testing.assert_allclose(orig, np.rad2deg(np.array(ep["q_arm_rad"])[:121,j]))
                hits = [x["frame"] for x in seq if float(x["held_s_deg"])<=-99]
                self.assertEqual(row["held_hit"], hits[0] if hits else "")
                self.assertLess(float(row["pose_error_deg"]),1e-5)
                self.assertLess(float(row["probe_error"]),1e-4)

    def test_effects_are_paired_changes_in_residual(self):
        effects = read("probes.csv")
        for run in read("wrist.csv"):
            for period in ("early","before"):
                pairs = [x for x in effects if x["condition"]==run["condition"]
                         and x["seed"]==run["seed"] and x["window"]==period]
                self.assertEqual(len({x["intervention"] for x in pairs}),16)
                base, = [x for x in pairs if x["intervention"]=="observed"]
                for x in pairs:
                    self.assertEqual(x["n"], run[period+"_n"])
                    for j in ("wrist","shoulder"):
                        delta = float(x[j+"_residual"])-float(base[j+"_residual"])
                        self.assertAlmostEqual(delta, float(x[j+"_change"]),places=5)

    def test_single_input_matched_closed_loop(self):
        folder = ROOT/"phase09-wrist-input-v1"
        with (folder/"input.csv").open() as stream:
            runs = list(csv.DictReader(stream))
        with (folder/"trace.csv").open() as stream:
            data = list(csv.DictReader(stream))
        threshold = json.loads((DIR/"wrist.json").read_text())["references"]["validation_min_deg"]
        self.assertEqual((len(runs),len(data)),(20,2420))
        base = read("hold.csv")
        for k in "AC":
            for seed in ("11","23","37","53","71"):
                def same(x):
                    return (x["condition"],x["seed"])==(k,seed)
                ref = [x for x in base if same(x)]
                for axis in ("elbow_flex","wrist_flex"):
                    row, = [x for x in runs if same(x) and x["input_fixed"]==axis]
                    t = [x for x in data if same(x) and x["input_fixed"]==axis]
                    self.assertEqual([int(p["frame"]) for p in t], list(range(121)))
                    for j in ("wrist","shoulder"):
                        np.testing.assert_allclose([float(p[j+"_deg"]) for p in t[:2]],
                                                   [float(p["original_"+j[0]+"_deg"]) for p in ref[:2]])
                    w = [float(p["wrist_deg"]) for p in t]
                    h = [p["frame"] for p in t if float(p["shoulder_deg"])<=-99]
                    self.assertEqual(row["shoulder_hit"], h[0] if h else "")
                    self.assertEqual(int(row["wrist_below"]),sum(x<threshold for x in w[1:]))
                    self.assertLess(float(row["max_residual_error"]),1e-4)
