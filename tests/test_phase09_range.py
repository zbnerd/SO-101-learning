"""Offline protocol and playback checks. No controller/model runs or holdout generation."""
import copy
import json
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_range_layout import HISTORICAL, RESERVED, POLICIES, START, jobs, reject, scene
from phase09_range_archive import OUT, BATCHES, load, read, validate_pairs, verify
from phase09_range_report import failure, wilson
from phase09_range_viewer import Browser, MARKS


class Protocol(unittest.TestCase):
    def test_shards_and_reservation(self):
        a,b,c = [jobs(batch) for batch in BATCHES]
        self.assertEqual((len(a),len(b),len(c)),(130,30,30))
        self.assertTrue(set(b).isdisjoint(c))
        new = [(g,s) for g,s in a+b+c if g in START]
        self.assertEqual(len({s for g,s in new}),180)
        self.assertTrue(set(RESERVED).isdisjoint(s for g,s in new))
        self.assertEqual(Counter((g,s%2) for g,s in new),{(g,i):15 for g in START for i in (0,1)})
        with self.assertRaises(ValueError):
            scene("pA",RESERVED.start)

    def test_old_positions_and_angle(self):
        for s in HISTORICAL:
            a,b = scene("3a",s),scene("3b",s)
            self.assertEqual((a.cube,a.dest,a.shape),(b.cube,b.dest,"round_bin"))
            self.assertEqual(len(a.others),0)
            self.assertEqual([o[0] for o in b.others],["glasses","can","brick"])
            self.assertAlmostEqual(a.cube[2],np.arctan2(a.cube[1],a.cube[0]))

    def test_only_geometric_exclusions(self):
        c = np.array([.19,.12])
        self.assertEqual(reject(c,c,"round_bin"),"overlap_margin")
        self.assertEqual(reject(c,np.array([.51,.23]),"square_bin"),"table")
        self.assertFalse(reject(c,np.array([.19,-.12]),"square_bin"))

    def test_intervals_and_failure_reason(self):
        self.assertEqual(wilson(0,0),(None,None))
        self.assertAlmostEqual(wilson(0,30)[1],.11351,4)
        self.assertAlmostEqual(wilson(30,30)[0],.88649,4)
        self.assertEqual(failure(dict(group="pB",failure="OBSERVE",reason="bin_occluded")),"initial_scene")
        self.assertEqual(failure(dict(group="oC",failure="PLAN_TRANSPORT",reason="plan_goal_ik")),"ik")
        self.assertEqual(failure(dict(group="pA",failure="",reason="uncertain_view",complete="1")),"complete")


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tracks = load()
        cls.rows = read(OUT/"trials.csv")

    def test_geometry(self):
        for row in self.rows:
            g,s = row["group"],int(row["seed"])
            if g not in START:
                continue
            v = scene(g,s)
            rng = np.random.default_rng(s)
            actual = rng.uniform(-.005,.005,2)+[.177,.15]
            dest = rng.uniform(-.008,.008,2)+[.112,-.229]
            self.assertEqual(v.dest[2],rng.uniform(-.12,.12))
            self.assertEqual(v.cube[2],0.)
            if g in ("oA","oC","pA"):
                np.testing.assert_array_equal(v.cube[:2],actual)
            else:
                self.assertTrue(.172<=np.linalg.norm(v.cube[:2])<=.276)
                self.assertLessEqual(abs(np.arctan2(v.cube[1],v.cube[0])),1.28)
            if g in ("oA","oB","pA"):
                np.testing.assert_array_equal(v.dest[:2],dest)
            else:
                self.assertTrue(.177<=np.linalg.norm(v.dest[:2])<=.248)
                self.assertLessEqual(abs(np.arctan2(v.dest[1],v.dest[0])),1.28)
            self.assertFalse(reject(np.array(v.cube[:2]),np.array(v.dest[:2]),v.shape))

    def test_command_prefix_and_initial_state(self):
        self.assertEqual(len(self.tracks),370)
        self.assertEqual(len(validate_pairs(self.rows)),60)
        records = copy.deepcopy(self.rows)
        one = next(r for r in records if r["policy"]=="goal_history" and r["preclose"])
        one["preclose"] = "changed"
        with self.assertRaises(AssertionError):
            validate_pairs(records)
        n = 0
        for (g,s,k),d in self.tracks.items():
            if k!="goal_history":
                continue
            peer = self.tracks[g,s,"goal"]
            idx = int(d["meta"]["close_step"] or d["meta"]["steps"])//20
            np.testing.assert_array_equal(d["q"][:idx+1],peer["q"][:idx+1])
            np.testing.assert_array_equal(d["command"][:idx],peer["command"][:idx])
            if d["meta"]["preclose"]:
                n += 1
        self.assertGreater(n,0)

    def test_act_authority(self):
        used = 0
        for (g,s,k),d in self.tracks.items():
            if k!="act" or not int(d["meta"]["issued"]):
                continue
            base = self.tracks[g,s,"fsm"]
            frames = np.flatnonzero(d["state"][:-1]=="GRASP")
            end = min(len(frames),int(base["meta"]["issued"]))
            if end:
                i = frames[:end]
                np.testing.assert_array_equal(d["command"][i,:5],base["command"][i,:5])
                used += int(not np.array_equal(d["command"][i,5],base["command"][i,5]))
        self.assertGreater(used,0)

    def test_menus_and_phases(self):
        b = Browser(self.tracks)
        for k in b.demo:
            b.key(k)
            self.assertTrue(0<=b.index<len(b.data["time"]))
            self.assertEqual(len(b.overlay()),3)
        b.select("3a",23,"fsm")
        b.key("M")
        self.assertEqual(b.track_key,("3b",23,"fsm"))
        self.assertEqual(b.duration,0.)
        b.key("2")
        self.assertEqual(b.policy,"fsm")
        self.assertTrue(b.note)
        b.select("pA",None,"fsm")
        b.key("Y")
        self.assertEqual(b.data["meta"]["complete"],"1")
        for k,stage in MARKS.items():
            b.key(k)
            self.assertFalse(b.note,stage)
            self.assertLess(b.elapsed,b.duration)
        s = b.seed
        for j,k in enumerate(POLICIES,1):
            b.key(str(j))
            self.assertEqual(b.track_key,("pA",s,k))
        b.key("X")
        b.key("R")
        self.assertEqual(b.index,0)

    def test_failed_state_is_not_synthesized(self):
        b = Browser(self.tracks,"oD")
        b.key("N")
        self.assertEqual(b.data["meta"]["complete"],"0")
        b.key("X")
        self.assertIn("SAFE STOP",b.overlay()[0][2])
        d = b.data
        with self.assertRaises(ValueError):
            verify(d["meta"],dict(d,q=d["q"][:-1]))

    def test_audit_denominators(self):
        events = read(OUT/"events.csv")
        self.assertEqual({x["track"] for x in events},{x["track"] for x in self.rows})
        rates = read(OUT/"rates.csv")
        total = sum(int(r["n"]) for r in rates if r["scope"]=="all" and r["metric"]=="complete")
        self.assertEqual(total,365)
        for r in rates:
            self.assertLessEqual(int(r["k"]),int(r["n"]))
            if int(r["n"])>0:
                self.assertLessEqual(float(r["lo95"]),float(r["rate"])+1e-12)
                self.assertGreaterEqual(float(r["hi95"]),float(r["rate"])-1e-12)

    def test_home_pose_is_not_authorization(self):
        b = Browser(self.tracks,"3a",53)
        b.key("X")
        self.assertIn("RETURN_HOME / horizon",b.overlay()[0][2])
        self.assertIn("HOME pose   1    Complete   0",b.overlay()[1][2])
        self.assertEqual(b.data["meta"]["strict_complete"],"0")

    def test_training_context_and_exposure(self):
        info = json.loads((OUT/"context.json").read_text())
        self.assertEqual(len(set(info["train"])),17)
        self.assertTrue(set(info["train"]).isdisjoint(int(r["seed"]) for r in self.rows))
        self.assertEqual({r["history_sha"] for r in self.rows if r["policy"]=="goal_history"},
                         {info["history_sha"]})
        samples = read(OUT/"context.csv")
        self.assertEqual(len(samples),info["evaluated"])
        wide = [x for x in samples if x["group"]=="pB"]
        self.assertEqual(len(wide),8)
        self.assertTrue(all(x["stage"]=="lower" and x["issued"]=="0" for x in wide))
        effects = read(OUT/"closure_effect.csv")
        self.assertEqual(len(effects),60)
        self.assertEqual(sum(int(x["entered"]) for x in effects),29)
        self.assertEqual(sum(int(x["gain"]) for x in effects),5)


if __name__=="__main__":
    unittest.main()
