"""Audit only. No new control episodes and no policy or renderer imports."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))

from phase09_active_report import ACTIVE, SOURCE, indexed, read, threshold, view_table, regression
from phase09_active_report import lineage, withdrawal, pooled
from phase09_active_layout import VIEWS, wide
from phase09_range_layout import RESERVED, scene


class Active(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(ACTIVE/"views.csv")
        cls.groups = indexed(cls.rows)

    def test_sampling_independent(self):
        ids = set()
        for tag, rows in self.groups.items():
            seeds = {int(x["home"]["seed"]) for x in rows}
            self.assertTrue(seeds.isdisjoint(RESERVED))
            self.assertTrue(seeds.isdisjoint(ids))
            ids |= seeds
        self.assertEqual(len(ids),252)
        self.assertEqual(len(self.rows),252*6)
        for tag in ("old","new","edge"):
            self.assertEqual(sum(x["home"]["shape"]=="round_bin" for x in self.groups[tag]),
                             len(self.groups[tag])//2)
        for s in range(3113000,3113030):
            self.assertEqual(wide(s,False),scene("oC",s))
            self.assertEqual(wide(s+1000,True),scene("oD",s+1000))

    def test_complete_pairs_required(self):
        for bad in (self.rows[:-1], self.rows+self.rows[:1]):
            with self.assertRaises(AssertionError):
                indexed(bad)

    def test_legacy_positions_stops_and_commands(self):
        regression(self.groups["old"])

    def test_posthoc_rule_has_counterexamples(self):
        counts = {(r["split"],r["region"]):(r["k"],r["n"],r["rule_hits"])
                  for r in threshold(self.groups)}
        self.assertEqual(counts["old","inside"],(0,40,40))
        self.assertEqual(counts["new","inside"],(1,43,42))
        self.assertEqual(counts["new","outside"],(47,47,47))
        self.assertEqual(counts["edge","all"],(18,48,36))

    def test_control_and_paired_disagreements(self):
        rows = {(r["split"],r["view"]):r for r in view_table(self.groups)}
        for (split,view), row in rows.items():
            self.assertEqual(row["false_clear"],0)
            self.assertEqual(row["k"]-rows[split,"home"]["k"],row["gained"]-row["lost"])
            if split in ("absent","occupied"):
                self.assertEqual((row["k"],row["n"]),(0,12))
            elif view=="no_arm":
                self.assertEqual(row["k"],row["n"])
        lower = rows["new","yaw_minus"]
        self.assertEqual((lower["gained"],lower["lost"]),(40,14))
        self.assertEqual(rows["old","home_or_yaw"]["k"],86)
        self.assertTrue(all(r["first"]==r["reason"] for r in self.rows))
        self.assertEqual(VIEWS["no_arm"],(0,0,True))

    def test_versioned_cpu(self):
        for folder in (ACTIVE, SOURCE):
            self.verify_run(folder)

    def verify_run(self, folder):
        run = json.loads((folder/"run.json").read_text())
        self.assertTrue(run["is_private"])
        self.assertFalse(run["enable_gpu"] or run["enable_tpu"] or run["enable_internet"])
        for name,digest in run["outputs"].items():
            self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(),digest)


class Source(unittest.TestCase):
    def test_source_identity(self):
        split, rows = lineage()
        self.assertEqual(split["validation_frames"],11053)
        self.assertEqual(len(set(x[k] for x in rows for k in ("real","synth"))),6)
        self.assertEqual([x["model"] for x in rows if x["reused_for_range_jaw"]],["act"])
        for expected, actual in zip(read(SOURCE/"lineage.csv"),rows,strict=True):
            self.assertEqual(expected,{k:str(v) for k,v in actual.items()})

    def test_development_only(self):
        rows, summary = withdrawal()
        self.assertEqual([x["seed"] for x in rows if x["frames"]==0],[2930002])
        self.assertEqual(len(rows),10)
        for row,cached in zip(summary,read(SOURCE/"withdrawal_summary.csv"),strict=True):
            self.assertEqual(row["frames"],324)
            self.assertEqual(row["episodes"],3)
            self.assertAlmostEqual(row["sim100_deg"],float(cached["sim100_deg"]))
            self.assertLess(row["sim100_deg"],row["hold_deg"])
            self.assertGreater(row["real_deg"],row["hold_deg"])
            self.assertEqual(row["change_100_vs_50_pct"]>0,row["model"]=="bc")

    def test_frame_weighting(self):
        samples = []
        for frames, error in ((1,2),(3,0)):
            r = dict(key="hold",frames=frames,moving=0,closing=0,expert_closer=0,
                     closure_direction=0,predict_s=0)
            for a,n in (("all",6),("arm",5),("jaw",1),("moving",0),("closing",0)):
                r[a+"_n"] = frames*n
                r[a+"_sse"] = frames*n*error**2
            samples.append(r)
        result = pooled(samples)
        self.assertEqual(result["all_deg"],1.)
        self.assertIsNone(result["closing_deg"])



    def test_same_frames_and_hashes(self):
        from phase09_active_report import audit_source
        info = json.loads((SOURCE/"source_audit.json").read_text())
        records = read(SOURCE/"episode_errors.csv")
        scores = audit_source(records,info)
        self.assertEqual(len(scores),7)
        self.assertEqual(len(records),91)
        self.assertTrue(all(r["frames"]==11053 for r in scores))
        self.assertLessEqual(max(r["roundtrip_max_rad"] for r in info["validation"]),1e-6)
        with self.assertRaises(AssertionError):
            audit_source(records[1:],info)
        with self.assertRaises(AssertionError):
            audit_source(records,dict(info,split="stale"))

    def test_9n_validation_reproduction(self):
        from math import degrees
        original = json.loads((ROOT/"results/phase09-scale-v1/training.json").read_text())["runs"]
        scores = {r["key"]:r for r in read(SOURCE/"scores.csv")}
        for k in ("bc","act","diffusion"):
            reference = original[k+"_100"]
            current = scores["sim100_"+k]
            self.assertEqual(int(current["moving"]),reference["motion_frames"])
            for field, earlier in (("all_deg","rmse_rad"),("moving_deg","motion_rad")):
                self.assertAlmostEqual(float(current[field]),degrees(reference[earlier]),delta=.0001)


if __name__=="__main__":
    unittest.main()
