"""Recorded artifacts or pure decision functions. No simulations or fitting on the workstation."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))

from phase10_hybrid_protocol import PILOT,BASE,TEST
from phase10_hybrid_freeze import freeze
from phase10_hybrid_gate import promotion
from phase10_hybrid_notebook import freeze_reference
from phase10_hybrid_baseline import OUT,csv_rows
from phase10_hybrid_report import read_all,conditional,overlap
from phase10_hybrid_viewer import HybridViewer,records,best


class TestCohorts(unittest.TestCase):
    def test_specs(self):
        for tag in ("reference","pilot","residual"):
            result = freeze_reference() if tag=="reference" else freeze(tag)
            stored = json.loads((OUT/(tag+"_freeze.json")).read_text())
            self.assertEqual(json.loads(json.dumps(result)),stored)
            for job in result["jobs"]:
                self.assertEqual((job["seconds"],job["physics_hz"],job["commands_hz"]),(30,600,30))
        self.assertEqual(len(TEST),120)

    def test_promotion_and_veto(self):
        pilot = freeze("pilot")["jobs"][0]
        rows = [dict(seed=s,initial=str(s),scene=str(s),policy=k,complete=1,incident=0)
                for g,s in PILOT for k in pilot["arms"]]
        self.assertEqual(promotion(pilot,rows)["arms"],["select"])
        rows[-1]["decisions"] = 2
        self.assertEqual(promotion(pilot,rows)["arms"],["select","hybrid"])
        rows[-1]["incident"] = 1
        self.assertEqual(promotion(pilot,rows)["arms"],["select"])
        rows[1]["incident"] = 1
        self.assertIsNone(promotion(pilot,rows))
        with self.assertRaises(ValueError):
            promotion(pilot,rows[:-1])
        rows[0]["close_state"] = "different"
        with self.assertRaises(AssertionError):
            promotion(pilot,rows)

    def test_denominators(self):
        x = list(conditional("g","m",[dict(selected="1",plan="1"),dict(plan="1"),{}]))
        self.assertEqual((x[0]["at_risk"],x[1]["at_risk"],x[2]["at_risk"]),(3,1,1))
        self.assertIsNone(x[3]["conditional"])

    def test_no_false_delegation(self):
        rows = csv_rows(OUT/"pilot_trials.csv")
        self.assertEqual(len(rows),18)
        self.assertFalse(any(int(r["delegated"]) for r in rows))
        self.assertEqual(freeze("selector")["jobs"][0]["arms"],["select"])
        events = csv_rows(OUT/"decisions.csv")
        self.assertEqual(len(events),120)
        self.assertEqual(sum(r["choice"]=="before_choice" for r in events),58)
        for r in events:
            if r["choice"]!="vision":
                self.assertEqual(r["trajectory_match"],"1")
                self.assertEqual(r["outcome_match"],"1")
            if r["choice"]!="before_choice":
                scores = {a:float(r[a]) for a in ("expert","vision","transfer")}
                self.assertAlmostEqual(sum(scores.values()),1.)
                self.assertEqual(r["choice"],max(scores,key=scores.get))
        self.assertEqual([r["seed"] for r in events if r["baseline"]!=r["success"]],["3643003"])

    def test_viewer(self):
        tracks = records()
        player = HybridViewer(tracks,*best(tracks))
        self.assertTrue(player.paused)
        for group in ("gpu_test","10i_validation","10j_validation","10k_old_square_bin"):
            player.select(*next(key for key in tracks if key[0]==group))
            k = player.track_key
            player.key("Z")
            self.assertNotEqual(player.policy,k[2])
            self.assertEqual(player.track_key[:2],k[:2])
            for command in "GX/":
                player.key(command)
                self.assertIn("REPLAY ONLY",player.overlay()[-1][2])
            self.assertTrue(player.paused)
            self.assertEqual(player.index,0)

    @unittest.skipUnless((OUT/"metrics.csv").exists(),"Independent CPU output not archived")
    def test_pairing(self):
        cases = read_all()
        self.assertEqual(len(cases),120)
        self.assertGreater(len(overlap(cases)),10)
        with (OUT/"union.json").open() as f:
            reported = json.load(f)[-1]
        self.assertEqual(sum(any(int(r["complete"]) for r in v.values()) for v in cases.values()),
                         reported["union"])
        for m in csv_rows(OUT/"metrics.csv"):
            if m["group"]=="all":
                self.assertEqual(int(m["n"]),120)
                self.assertEqual(int(m["complete"]),sum(int(v[m["policy"]]["complete"]) for v in cases.values()))
        for group,seed in TEST:
            self.assertTrue(set(BASE)<=cases[seed].keys())
            self.assertEqual(cases[seed]["A"]["group"],group)
            self.assertTrue(all(int(r["steps"])<=18000 for r in cases[seed].values()))
        if (OUT/"pilot_run.json").exists():
            self.assertEqual(json.loads(json.dumps(freeze("selector")["jobs"])),
                [json.loads((OUT/"pilot_run.json").read_text())["promotion"]]
                if (OUT/"selector_run.json").exists() else [])
