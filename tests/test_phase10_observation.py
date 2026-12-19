"""Match the sealed disjoint decision table and test rollout accounting."""
from pathlib import Path
import json
import math
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase10_archive import OBS, read, check_observation
from phase10_reward import Ledger, CONFIG, score, trace
from phase10_baseline import SRC


class ObservationTests(unittest.TestCase):
    def test_one_decision_posthoc_bound(self):
        rows = read(OBS/"opportunity.csv")
        raw = [r for r in read(OBS/"options.csv") if r["split"]=="test"]
        self.assertEqual(len(rows),40)
        self.assertEqual(len({r["seed"] for r in rows}),len(rows))
        self.assertEqual(sum(bool(r["passing"]) for r in rows),28)
        for r in rows:
            sample = [s for s in raw if s["seed"]==r["seed"]]
            self.assertEqual(len(r["passing"].split()),sum(s["success"]=="True" for s in sample))
            self.assertEqual(r["chosen"] in r["passing"].split(),r["outcome"]=="verified")
            self.assertEqual(all(s["found"]=="False" for s in sample),r["outcome"]=="destination")

    def test_table_boundaries(self):
        check_observation()
        states = {}
        for r in read(OBS/"options.csv"):
            seed = int(r["seed"])
            x = json.loads(r["features"])
            self.assertTrue(all(math.isfinite(v) for v in x))
            self.assertEqual(x[19],int(r["status"]=="clear"))
            self.assertEqual(states.setdefault(seed,(r["initial"],r["features"])),(r["initial"],r["features"]))
            allowed = {6} if x[-1] else {0,3,4,5,6} if x[19] else set(range(7))
            self.assertIn(int(r["action"]),allowed)
            expected = (-100 if r["hazard"]=="True" else
                        10-2*min(1,int(r["steps"])/1800) if r["success"]=="True" else -2)
            self.assertAlmostEqual(float(r["reward"]),expected)

    def test_validation_selection_and_recovery(self):
        d = read(OBS/"decisions.csv")
        f = json.loads((OBS/"selection.json").read_text())
        ranks = []
        for i,arm in enumerate(f["arms"]):
            for s in f["seeds"]:
                r = [v for v in d if v["split"]=="valid" and v["arm"]==arm and int(v["model_seed"])==s]
                self.assertEqual(len({v["seed"] for v in r}),24)
                ranks.append((sum(int(v["hazard"]) for v in r),-sum(int(v["success"]) for v in r),
                              sum(float(v["sim_s"]) for v in r),i,s))
        self.assertEqual(min(ranks),(0,-f["validation"],0.,f["arms"].index(f["arm"]),f["seed"]))
        def passed(arm):
            rows = [r for r in d if r["split"]=="test" and r["arm"]==arm]
            self.assertEqual(len({r["seed"] for r in rows}),40)
            return {r["seed"] for r in rows if int(r["success"])}
        self.assertEqual(passed("ppo"),passed("heuristic"))
        self.assertEqual(passed("ppo"),passed("bandit"))
        self.assertEqual(len(passed("ppo")-passed("home")),4)
        self.assertFalse(passed("home")-passed("ppo"))

    def test_potential_and_abuse(self):
        for levels in ([2]*99,[4,0]*500,[6,8]*200,[11,4]*200,[14]*200,[17,8]*200,
                       [20]*999,[0],[],[2,0,2],[4,2,0,4],[17,20,17]):
            for mode in ("sparse","potential"):
                ledger = Ledger(mode)
                rewards = [ledger.step(value)["reward"] for value in levels]
                end = ledger.step(20,"failure",{"time":1,"residual":1})
                self.assertEqual(sum(rewards)+end["reward"],-10)
        for value in (float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                Ledger().step(0,"success",{"time":value})
        for k in CONFIG["costs"]:
            cfg = {**CONFIG,"costs":{**CONFIG["costs"],k:1}}
            self.assertEqual(Ledger(cfg=cfg).step(0,"success",{k:2})["total"],99)
        row = next(r for r in read(SRC) if int(r["complete"]))
        for flag in ("selected","bilateral","verified","physical","home","hold","withdraw","opened"):
            bad = dict(row,**{flag:0})
            self.assertEqual(trace(bad)[-1]["total"],-10)
        self.assertEqual(score(dict(row,unsafe_dispatch=1)),"hazard")
        self.assertEqual(score(dict(row,steps=18001)),"failure")
