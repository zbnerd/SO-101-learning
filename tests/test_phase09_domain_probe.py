"""Audit the two held-out observation streams. Never instantiate a policy locally."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))

from phase09_domain_report import OUT, read, summary, lags, NAMES


class FrozenProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(OUT/"responses.csv")
        cls.table = {(r["source"],r["model"],r["mode"]):r for r in summary(cls.rows)}

    def test_version_and_outputs(self):
        run = json.loads((OUT/"run.json").read_text())
        self.assertTrue(run["is_private"])
        self.assertFalse(run["enable_gpu"] or run["enable_internet"])
        self.assertEqual(run["version"],2)
        for name,digest in run["outputs"].items():
            self.assertEqual(hashlib.sha256((OUT/name).read_bytes()).hexdigest(),digest)
        domain = json.loads((OUT/"domain.json").read_text())
        self.assertEqual(len(set(domain["models"].values())),6)

    def test_same_nominal_errors_as_audit(self):
        for r in read(ROOT/"results/phase09-source-audit-v1/scores.csv"):
            if r["key"]=="hold":
                continue
            r["key"] = r["key"].replace("sim100_", "sim_")
            row = self.table["sim",r["key"],"normal"]
            self.assertEqual(row["n"],11053)
            self.assertAlmostEqual(row["rmse"],float(r["all_deg"]),places=5)
            self.assertAlmostEqual(row["jaw_rmse"],float(r["jaw_deg"]),places=5)
            self.assertEqual(sum(row[f"n0{i}"] for i in range(3)),572)
            self.assertEqual(sum(row[f"n2{i}"] for i in range(3)),390)
            self.assertEqual(self.table["real_val",r["key"],"normal"]["n"],2982)

    def test_interventions_are_not_labeled(self):
        for r in self.rows:
            if r["mode"]!="normal":
                self.assertEqual((r["n00"],r["sse"],r["expert_first"]),("","",""))
        for key,r in self.table.items():
            source,model,mode = key
            if mode in ("absent","small","large","minus","plus"):
                self.assertEqual((source,r["episodes"],r["n"]),("sim",4,484))
                self.assertGreater(r["jaw_shift_rms"],0)
            if mode in ("black","fixed","no_top","no_wrist","swap","no_history") and source=="sim":
                self.assertEqual((r["episodes"],r["n"]),(4,850))

    def test_false_closures_retained(self):
        r = self.table["sim","real_act","normal"]
        self.assertEqual(r["recall"],1)
        self.assertAlmostEqual(r["false_close"],10227/10468)
        self.assertEqual(r["open_recall"],0)
        self.assertEqual(self.table["sim","real_act","absent"]["closer"],405)

    def test_episode_local_lag_and_counts(self):
        labels = list(lags(read(OUT/"lags.csv")))
        self.assertEqual(len(labels),3*4*len(NAMES))
        self.assertEqual({r["lag"] for r in labels if r["source"]=="real_val" and r["stage"]=="all"},{3})
        bins = read(OUT/"bins.csv")
        for r in read(OUT/"distribution.csv"):
            count = sum(int(b["count"]) for b in bins if b["source"]==r["source"] and b["field"]==r["field"])
            self.assertEqual(count,int(r["n"]))
            self.assertGreaterEqual(float(r["w1_real_val"]),0)
