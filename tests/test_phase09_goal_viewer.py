"""Offline verification of the dedicated 9p viewer. Never run a policy locally."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_goal_archive import KEYS, load, original, verify
from phase09_goal_viewer import Player


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tracks = load()

    def setUp(self):
        self.p = Player(self.tracks)

    def test_archive_matches_existing_records(self):
        self.assertEqual(len(self.tracks),14)
        for (k,s),d in self.tracks.items():
            original(d["meta"])
            self.assertEqual((d["meta"]["policy"],int(d["meta"]["seed"])),(k,s))
            self.assertEqual(d["meta"]["shape"],"square_bin" if s%2 else "round_bin")
            self.assertGreater(len(d["q"]),100)

    def test_same_approach_distinct_actions(self):
        for seed in (2963000,2963001):
            base = self.tracks["fsm",seed]
            for k in ("bc","act"):
                d = self.tracks[k,seed]
                self.assertEqual(base["meta"]["prefix"],d["meta"]["prefix"])
                self.assertEqual(d["meta"]["issued"],"50")
                self.assertEqual(d["meta"]["complete"],"1")
                close = d["state"][:-1]=="GRASP"
                self.assertEqual(close.sum(),50)
                a,b = [u["command"][u["state"][:-1]=="GRASP"] for u in (base,d)]
                np.testing.assert_array_equal(a[:,:5],b[:,:5])
                self.assertFalse(np.array_equal(a[:,5],b[:,5]))

    def test_default_and_change(self):
        p = self.p
        self.assertEqual((p.policy,p.seed),("act",2963000))
        for i,k in enumerate(KEYS,1):
            p.key(str(i))
            first = p.seed
            self.assertEqual(p.policy,k)
            p.key("X")
            self.assertTrue(p.paused)
            p.key("S")
            self.assertNotEqual(p.seed,first)
            self.assertEqual(p.index,0)
            self.assertFalse(p.paused)
            p.key("S")
            self.assertEqual(p.seed,first)
        with self.assertRaises(ValueError):
            Player(self.tracks,"goal",2951000)

    def test_goal_pair(self):
        p = self.p
        p.key("5")
        self.assertEqual(p.seed,2964001)
        before = p.data
        p.key("X")
        self.assertIn("no_support",str(p.overlay()))
        self.assertEqual(before["sensor"][-4:,2].max(),0)
        p.key("6")
        self.assertEqual(p.seed,2964001)
        self.assertEqual(before["meta"]["initial"],p.data["meta"]["initial"])
        self.assertEqual(before["meta"]["entry"],p.data["meta"]["entry"])
        p.key("X")
        for text in ("SUCCESS","Placement   YES","HOME   YES"):
            self.assertIn(text,str(p.overlay()))
        p.key("S")
        p.key("5")
        self.assertEqual(p.seed,2964000)

    def test_no_fabricated_success(self):
        p = self.p
        p.key("4")
        self.assertEqual(p.seed,2951004)
        p.key("X")
        self.assertIn("SUCCESS",str(p.overlay()))
        p.key("S")
        p.key("X")
        self.assertIn("no_contact",str(p.overlay()))
        p.key("7")
        for _ in range(2):
            p.key("P")
            self.assertEqual(p.index,0)
            p.key("X")
            self.assertIn("untested",str(p.overlay()))
            self.assertNotIn("SUCCESS",str(p.overlay()))
            self.assertEqual(p.data["meta"]["segment"],"1")
            p.key("S")

    def test_replay_controls(self):
        p = self.p
        p.key("]")
        p.tick(.5)
        self.assertAlmostEqual(p.elapsed,1.)
        p.key(" ")
        p.tick(2.)
        self.assertAlmostEqual(p.elapsed,1.)
        p.key("[")
        self.assertEqual(p.speed,1.)
        p.key("G")
        where = p.index
        p.key("P")
        self.assertGreater(p.index,where)
        p.tick(100.)
        self.assertTrue(p.paused)
        p.key(" ")
        self.assertEqual(p.index,0)
        p.key("X")
        p.key("R")
        self.assertEqual(p.index,0)
        self.assertFalse(p.paused)

    def test_bad_telemetry(self):
        d = self.p.data
        for key in ("time","cube","sensor","velocity","command","audit"):
            with self.assertRaises(ValueError):
                verify(d["meta"],dict(d,**{key:d[key][1:]}))
