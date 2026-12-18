"""Local checks only read saved data and exercise protocol / replay invariants."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_sight_archive import read, OUT, load, example, validate
from phase09_sight_viewer import Viewer
from phase09_sight_protocol import START, METHODS, RESERVED, HISTORICAL, shard
from phase09_range_report import rate


class Protocol(unittest.TestCase):
    def test_schedule(self):
        ids = [job for n in range(1,4) for job in shard(n)]
        self.assertEqual(len(set(ids)),630)
        self.assertEqual(len(ids),630)
        self.assertTrue(set(s for g,s,k in ids).isdisjoint(RESERVED))
        self.assertEqual({s for g,s,k in ids if g=="old"},set(HISTORICAL))
        self.assertEqual(Counter((g,m) for g,s,m in ids if g in START),
                         {(g,m):30 for g in START for m in METHODS})
        for name in ("phase09-range-v1/trials.csv","phase09-active-v1/views.csv"):
            old = {int(r["seed"]) for r in read(OUT.parent/name)}
            self.assertTrue({s for g,s,k in ids if g in START}.isdisjoint(old))

    def test_wilson(self):
        self.assertIsNone(rate(0,0)["rate"])
        self.assertGreater(rate(0,30)["hi95"],.1)
        self.assertLess(rate(30,30)["lo95"],.9)


class SightAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(OUT/"trials.csv")
        cls.tracks = load()

    def test_incomplete_pair_rejected(self):
        with self.assertRaises(ValueError):
            validate(self.rows[1:])
        copy = [dict(r) for r in self.rows]
        copy[0]["initial"] = "changed"
        with self.assertRaises(ValueError):
            validate(copy)

    def test_seed_balance(self):
        for group in START:
            for method in METHODS:
                cnt = Counter(r["shape"] for r in self.rows if r["group"]==group and r["policy"]==method)
                self.assertEqual(cnt,{"round_bin":15,"square_bin":15})
        for r in self.rows:
            if r["group"]=="long":
                self.assertEqual((r["seed"],r["prefix_matched"]),("53","1"))
            if r["policy"] in "AC":
                self.assertNotIn("LOOK",r["states"])
            if r["complete"]=="1":
                self.assertEqual((r["stop"],r["physical"],r["verified"],r["home"]),
                                 ("COMPLETE","1","1","1"))

    def test_safety_and_source(self):
        data = json.loads((OUT/"runs.json").read_text())
        for run in data["runs"].values():
            self.assertTrue(run["private"])
            self.assertEqual(run["device"],"cpu")
            self.assertAlmostEqual(run["runtime"]["dt"]*600,1,places=5)
        for move in read(OUT/"looks.csv"):
            if move["arrived"]=="1":
                self.assertEqual(move["status"],"clear")
                self.assertGreater(float(move["min_mm"]),8)
                for key,limit in zip(("v","acc","jerk"),(2.01,6.1,80)):
                    self.assertLessEqual(float(move[key]),limit)

    def test_grounded_replay(self):
        demo = example(self.tracks)
        player = Viewer(self.tracks,*demo)
        self.assertTrue(player.paused)
        for n,method in enumerate(METHODS,1):
            player.key(str(n))
            self.assertEqual(player.track_key,(*demo[:2],method))
            player.key("X")
            self.assertEqual(player.index,len(player.data["q"])-1)
            player.key("R")
            self.assertEqual(player.index,0)
        player.key("O")
        self.assertEqual(player.track_key,demo)
        self.assertTrue(player.paused)

    def test_development_negatives(self):
        rows = read(OUT/"dev1_matrix.csv")
        hard = [r for r in rows if r["case"]=="hard" and r["config"]=="TSS"]
        self.assertEqual(len(hard),4)
        self.assertTrue(all(r["simple"]=="1" for r in hard))
        for r in rows:
            if r["case"] in ("partial","absent","occupied","duplicate","wrong"):
                self.assertEqual(r["ready"],"0")

    def test_development_is_separate(self):
        rows = read(OUT/"development.csv")
        self.assertEqual(len(rows),10)
        self.assertTrue(set(r["seed"] for r in rows).isdisjoint(r["seed"] for r in self.rows))
        for seed in (3131016,3131018):
            a = self.tracks["link",seed,"A"]
            e = self.tracks["link",seed,"E"]
            self.assertEqual(a["meta"]["initial"],e["meta"]["initial"])
            self.assertEqual(a["meta"]["steps"],"0")
            self.assertEqual(e["meta"]["strict_complete"],"1")
            self.assertEqual(e["readings"][0]["why"],"occluded")
            self.assertEqual(e["readings"][1]["why"],"clear")
            self.assertIn("LOOK",e["state"])
            self.assertAlmostEqual(float(e["q"][0,0]),0,places=3)
            self.assertAlmostEqual(float(e["q"][47,0]),-1.4,places=2)

    def test_provenance_and_coverage(self):
        logs = read(OUT/"events.csv")
        self.assertEqual({e["track"] for e in logs},{r["track"] for r in self.rows})
        self.assertEqual(Counter(r["track"] for r in read(OUT/"diagnostics.csv")),
                         Counter(r["track"] for r in self.rows))
        for r in self.rows:
            n = int(r["arrivals"])
            looks = r["states"].split("|").count("LOOK")
            self.assertLessEqual(n,looks)
            self.assertLessEqual(looks,int(r["moves"]))
            if n:
                self.assertEqual(r["home_clear"],"0")
            if r["group"]!="long" and r["complete"]=="1":
                self.assertEqual(r["home_pose"],"1")

    def test_disagreement_can_veto_positive_views(self):
        # Synthetic contract check. No renderer or rollout.
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import patch
        from phase09_sight import fuse
        def packet(x):
            est = SimpleNamespace(center=np.array([x,0]),name="round_bin",height=.048,
                                  outer=np.full(2,.21),confidence=.99,uncertainty=.001)
            return None,(est,"clear")
        with patch("phase09_sight.hidden_rays",return_value=0):
            packets = {"top":packet(0.),"plus":packet(.005)}
            result,info = fuse(packets,tuple(packets))
            self.assertIsNone(result)
            self.assertEqual((info["simple"],info["why"]),(1,"disagreement"))

    def test_common_separating_axis(self):
        from types import SimpleNamespace
        from phase09_sight_motion import link_clear
        import numpy as np
        b = SimpleNamespace(name="round_bin",outer=np.full(2,.210),
                            center=np.zeros(2),uncertainty=.001)
        self.assertFalse(link_clear(np.array([[.15,0,0],[-.15,0,0]]),b,.009))
        self.assertFalse(link_clear(np.array([[.118,0,0]]),b,.009))
        self.assertTrue(link_clear(np.array([[.13,0,0],[.14,0,0]]),b,.009))

    def test_historical_fsm_replay_matches_9o(self):
        from io import BytesIO
        from zipfile import ZipFile
        import numpy as np
        from phase09_sight_archive import FIG
        old = [r for r in read(OUT.parent/"phase09-range-v1/trials.csv") if r["group"]=="3a"]
        self.assertEqual(len(old),5)
        for r in old:
            now = self.tracks["old",int(r["seed"]),"A"]
            self.assertEqual(now["meta"]["initial"],r["initial"])
            with ZipFile(FIG.parent/"range"/r["archive"]) as z, np.load(
                    BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as prev:
                for k in prev:
                    np.testing.assert_array_equal(now[k],prev[k])

    def test_post_test_diagnostic_never_executes_transfer(self):
        dev = read(OUT/"dev5_trials.csv")
        self.assertEqual(len(dev),12)
        self.assertTrue(set(r["seed"] for r in dev).isdisjoint(r["seed"] for r in self.rows))
        for row in dev:
            self.assertEqual(row["reason"],"diagnostic_only")
            self.assertNotIn("TRANSPORT",row["states"].split("|"))
            self.assertEqual((row["transfer"],row["complete"]),("0","0"))
        plans = read(OUT/"dev5_plans.csv")
        for row in dev:
            group = [r for r in plans if r["seed"]==row["seed"]]
            self.assertEqual(sorted(r["camera"] for r in group),["minus","plus","top"])
            self.assertEqual(len({r["stamp"] for r in group}),1)
