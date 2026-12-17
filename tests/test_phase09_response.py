"""Consistency of saved Phase 9c metrics. No live rendering, Kaggle or model required."""
import csv
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]/"results"
PULSE = ROOT/"phase09-pulse-v1"


class ResponseEvidence(unittest.TestCase):
    def test_same_first_input_and_arm_only_intervention(self):
        data = json.loads((PULSE/"pulse.json").read_text())
        groups = {}
        for run in data["runs"]:
            pair = run["kind"],run["seed"]
            group = groups.setdefault(pair,{})
            self.assertNotIn(run["scale"],group)
            group[run["scale"]] = run
        self.assertEqual(len(groups),20)
        for group in groups.values():
            self.assertEqual(sorted(group),data["levels"])
            base = group[1]["steps"][0]
            for scale,run in group.items():
                self.assertEqual(len(run["steps"]),4)
                step = run["steps"][0]
                self.assertEqual(step["q_rad"],base["q_rad"])
                self.assertEqual(step["target_rad"],base["target_rad"])
                for axis,(q,u,c) in enumerate(zip(step["q_rad"],step["target_rad"],step["applied_rad"])):
                    self.assertAlmostEqual(c,u if axis==5 else q+scale*(u-q))
                for a,b in zip(run["steps"],run["steps"][1:]):
                    for q,delta,next_q in zip(a["q_rad"],a["move_deg"],b["q_rad"]):
                        self.assertAlmostEqual(q+math.radians(delta),next_q)
            self.assertEqual(len(group[1]["counter_deg"]),len(data["levels"]))

    def test_paired_history_at_first_valid_frame(self):
        data=json.loads((ROOT/"phase09-history-v1/history.json").read_text())
        self.assertEqual(len(data["runs"]),75)
        self.assertTrue(all(e["first_valid"]>=8 for e in data["eligibility"]))
        pairs = {}
        for row in data["runs"]:
            self.assertEqual(row["initial_contacts"],0)
            pairs.setdefault((row["episode"],row["seed"]),{})[row["label"]]=row
        self.assertEqual(len(pairs),25)
        for group in pairs.values():
            self.assertEqual(set(group),{"C","C_pad","C_zero"})
            self.assertEqual(group["C"]["initial_q"],group["C_pad"]["initial_q"])
            self.assertEqual(group["C_pad"]["initial_residual"],group["C_zero"]["initial_residual"])

    def test_sensor_totals_and_matching(self):
        rows = []
        for label in "ABCDEFG":
            path, = ROOT.glob(f"phase09-ablation-*-v1/{label}.json")
            d = json.loads(path.read_text())
            self.assertEqual((d["fps"],d["steps"],d["substeps"]),(30,1440,20))
            self.assertEqual([r["seed"] for r in d["episodes"]],[11,23,37,53,71])
            rows.append(d["weights"])
            for row in d["episodes"]:
                self.assertLessEqual(row["hmax"],row["h99"])
                self.assertLessEqual(row["hit"],sum(row["hand_contacts"].values()))
        self.assertTrue(all(w==rows[0] for w in rows))
        with (ROOT/"phase09-response-v1/approach.csv").open() as f:
            measured=list(csv.DictReader(f))
        self.assertEqual(len(measured),20)
        for row in measured:
            self.assertLessEqual(int(row["same_frames"]),int(row["both_frames"]))
