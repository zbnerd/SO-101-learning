"""Validate the public record against the sealed assignments, masks, and post-hoc receipts."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase10_archive import OUT, load, read, digest
from phase10_baseline import read_audit
from phase10_viewer import Viewer, best, timeline
from phase10_reward import score


@unittest.skipUnless((OUT/"overview.json").exists(),"Awaiting integrated releases")
class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load(include_development=True)
        cls.info = json.loads((OUT/"overview.json").read_text())

    def test_held_out_and_sha(self):
        data = self.data
        for k in self.info["methods"]:
            found = [(g,s) for g,s,p in data if p==k and s>=3411000]
            self.assertEqual(len(found),120)
            for i,g in enumerate(("narrow","cube","bin","both")):
                for s in range(3411000+1000*i,3411030+1000*i):
                    row = data[g,s,k]["meta"]
                    for key in ("initial","scene"):
                        self.assertEqual(row[key],data[g,s,"A"]["meta"][key])
        self.assertFalse(any(3101000<=s<=3101099 for g,s,k in data))
        for path in OUT.glob("*_run.json"):
            job = path.name.split("_")[0]
            files = json.loads(path.read_text())["outputs"]
            for name,sha in files.items():
                if name not in ("trials.csv","replay.zip"):
                    self.assertEqual(digest((OUT/(job+"_"+name)).read_bytes()),sha)
            freeze = json.loads((OUT/(job+"_freeze.json")).read_text())
            for policy,stat in freeze["checks"].items():
                vals = [d["meta"] for (g,s,k),d in data.items() if k==policy and 3404000<=s<3404008]
                self.assertEqual(len(vals),8)
                self.assertEqual(sum(int(r["complete"]) for r in vals),stat["success"])
                self.assertEqual(bool(stat["success"] and not stat["risks"]),policy in freeze["eligible"])

    def test_joint_prefix(self):
        for r in read(OUT/"handoffs.csv"):
            if (r["members"] in ("PJL","QK","EFBIT") or
                r["members"]=="EFBITGHR" and r["feature"].startswith("lower")):
                self.assertLessEqual(int(r["distinct"]),1)

    def test_reward_and_actions(self):
        for d in self.data.values():
            row = d["meta"]
            self.assertEqual(row["outcome"],score(row))
            reward,total,change,end = timeline(d)
            self.assertAlmostEqual(change.sum(),0.)
            self.assertAlmostEqual(reward.sum(),float(row["reward"]))
            self.assertAlmostEqual(total[-1],end["terminal"]-sum(end["costs"].values()))
            if row.get("probabilities"):
                probs = json.loads(row["probabilities"])
                self.assertEqual(len(probs),7)
                self.assertAlmostEqual(sum(probs),1.,places=5)
                self.assertAlmostEqual(max(probs),float(row["prob"]))
                if int(row["home_clear"]):
                    self.assertEqual(probs[1:3],[0.,0.])

    def test_regression_and_comparison(self):
        old = set(read_audit()["failed"])
        rows = read(OUT/"regression.csv")
        self.assertEqual(old,{int(r["seed"]) for r in rows if int(r["failed_all"])})
        for r in rows:
            if int(r["failed_all"]):
                self.assertFalse(r["previous"])
                self.assertTrue(r["P"] and r["K"])
        for r in read(OUT/"pairs.csv"):
            self.assertEqual(sum(int(r[k]) for k in ("both","neither","loss","gain")),int(r["n"]))
            self.assertTrue(0<=float(r["p_exact"])<=1)

    def test_replay_switch(self):
        v = Viewer(self.data,*best(self.data))
        self.assertTrue(v.paused)
        for k in "XZ/ASRYNOB":
            v.key(k)
            self.assertGreaterEqual(v.index,0)
            self.assertTrue(np.isfinite(v.data["q"][v.index]).all())
            self.assertEqual(len(v.overlay()),3)
        v.key("/")
        self.assertEqual(v.index,0)
        self.assertTrue(v.paused)

    def test_independent_observation_and_route_effects(self):
        missed = set(read_audit()["failed"])
        effects = read(OUT/"effects.csv")
        for arm in ("OP","PQ","QK"):
            for name in ("missed","new"):
                sample = [r for r in effects if r["base"]+r["method"]==arm and r["set"]==name]
                seeds = {int(r["seed"]) for r in sample}
                self.assertEqual(len(sample),len(seeds))
                if name=="missed":
                    self.assertEqual(missed,seeds)
                else:
                    self.assertEqual(120,len(seeds))
                if arm=="QK":
                    self.assertTrue(all(int(r["selected"])==int(r["hold"])==0 for r in sample))
        self.assertEqual({int(r["seed"]) for r in read(OUT/"milestones.csv")},missed)

    def test_untrained_residual_and_costs(self):
        sample = read(OUT/"midpoint.csv")
        self.assertEqual(len(sample),24)
        controls = [r for r in sample if r["policy"]=="Z" and r["close_delta"]]
        self.assertTrue(controls)
        for r in controls:
            self.assertEqual(float(r["lower_delta"]),0.)
            self.assertAlmostEqual(float(r["close_delta"]),.007)
        self.assertEqual(len(read(OUT/"receipts.csv")),self.info["episodes"])
        for r in read(OUT/"receipts.csv"):
            self.assertAlmostEqual(float(r["progress"]),0.)
            self.assertAlmostEqual(float(r["terminal"])-float(r["seconds_cost"])-float(r["residual_cost"]),
                                   float(r["reward"]))
            if r["status"] not in {"strict","success"}:
                self.assertFalse(any(float(r[k]) for k in ("force","energy","reobserve","replan")))

    def test_route_change_on_legacy_53(self):
        pair, = [r for r in read(OUT/"routes.csv") if r["seed"]=="53"]
        self.assertEqual((pair["p_method"],pair["k_method"]),("B","D"))
        self.assertEqual(float(pair["p_frames"])-float(pair["k_frames"]),25)
        self.assertEqual(pair["p_physical"],pair["k_physical"])
        self.assertEqual((pair["p_complete"],pair["k_complete"]),("0","1"))
        prefix = int(pair["prefix_frames"])
        for name in ("q","velocity","cube","command"):
            end = prefix+(name!="command")
            np.testing.assert_array_equal(self.data["old",53,"P"][name][:end],
                                          self.data["old",53,"K"][name][:end])
