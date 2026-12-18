"""Post-hoc invariants, including adversarial examples and sealed physical records."""
import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase10_baseline import read_audit, SRC
from phase10_reward import Ledger, potential, score, trace


class Reward(unittest.TestCase):
    def test_baseline(self):
        self.assertEqual(json.loads(json.dumps(read_audit())),
                         json.loads((ROOT/"research/phase10_regression.json").read_text()))

    def test_no_farming(self):
        scenarios = {"recognition":[2]*30,"scan":[4,0]*20,"open_close":[6,8]*10,
            "lift_release":[8,11,8,0]*8,"hold":[11]*20,"stall":[14]*20,
            "push_without_grasp":[2,4,6,0],"refuse":[],"stop":[0],"recover":[2,6,0,2,6],
            "omit_home":[2,4,6,8,11,14,17,20],"timeout":[20,20]}
        for name,levels in scenarios.items():
            with self.subTest(name=name):
                ledger = Ledger()
                for p in levels:
                    ledger.step(p)
                self.assertEqual(ledger.step(0,"failure",{"time":1})["total"],-10)
                with self.assertRaises(ValueError):
                    ledger.step(0,"success")

    def test_multi_preservation_and_duplicate(self):
        self.assertEqual(potential([1,2],[1,1],[1],1,8),10)
        self.assertEqual(potential([1,2],[1,1],[],1,0),0)
        self.assertEqual(potential([1,2],[1,2],[1,2],1,8),20)
        with self.assertRaises(ValueError):
            potential([1,1],[1],[1],1,2)

    def test_collector_cut_and_limits(self):
        x = Ledger()
        x.step(6)
        self.assertFalse(x.ended)
        x.step(20)
        self.assertEqual(x.step(0,"strict",{"time":1.1,"residual":1.2})["total"],102)
        x = Ledger(partial=True)
        self.assertEqual(x.step(0,"success",{"time":1})["total"],8)
        self.assertEqual(Ledger(partial=True).step(0,"failure")["total"],-2)

    def test_hazards(self):
        for name in ("wrong","collision","drop","recontact","unsafe_dispatch"):
            z = Ledger()
            z.step(20)
            self.assertEqual(z.step(0,score({name:1,"complete":1}),{"time":1})["total"],-100)
        stop = {"stop":"SAFE_STOP","expected_stop":1}
        self.assertEqual(score(stop),"failure")
        self.assertEqual(score(stop,hazard_control=True),"correct_stop")
        self.assertEqual(Ledger().step(0,"correct_stop")["total"],0)

    def test_sealed_physical_returns(self):
        with SRC.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),910)
        for row in rows:
            rewards = trace(row)
            self.assertEqual(sum(r["progress"] for r in rewards),0)
            terminal = (100+5*int(row["strict_complete"])-2*float(row["steps"])/18000
                        if int(row["complete"]) else -10)
            self.assertAlmostEqual(sum(r["reward"] for r in rewards),terminal)
        success = next(r for r in rows if int(r["complete"]))
        for key in ("home","hold","lift","bilateral","verified","physical","selected","withdraw"):
            self.assertEqual(score({**success,key:0}),"failure")
        self.assertEqual(score({**success,"steps":18001}),"failure")

    def test_policy_interface(self):
        import ast
        tree = ast.parse((ROOT/"research/phase10_env.py").read_text())
        fn = next(f for f in tree.body if getattr(f,"name","")=="observation")
        self.assertEqual([v.arg for v in fn.args.args],["robot","packet","status"])
        self.assertFalse({v.attr for v in ast.walk(fn) if isinstance(v,ast.Attribute)}
                         & {"scene","seed","xpos","segmentation","geom_bodyid","audit","cube","dest"})

    def test_benchmarks(self):
        out = ROOT/"results/phase10-observation-v1"
        self.assertTrue(json.loads((out/"api.json").read_text())["check"])
        with (out/"timings.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),36)
        def timings(n):
            return {r["seed"]:(r["action"],r["steps"],r["reason"]) for r in rows if int(r["n"])==n}
        self.assertEqual(timings(1),timings(2))
        self.assertEqual(timings(1),timings(4))
