"""Retrospective and mathematical checks. No local training or rollout."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))

from phase10_choice import ARMS, FIELDS, classify, legal
from phase10_hybrid_archive import load, CHOICE
from phase10_hybrid_baseline import csv_rows, OUT, transition, paired, winners
from phase10_hybrid_protocol import TEST, PILOT, manifest, frozen_gates, BASE, admit


class Selector(unittest.TestCase):
    def test_mask(self):
        self.assertFalse({"seed","scene","truth","complete","policy"} & set(FIELDS))
        x = np.zeros(len(FIELDS))
        x[4],x[-2],x[-1] = .028,.9,20
        card = dict(mean=x.copy(),std=np.ones_like(x),enabled=ARMS[:2],best=[0,1,3])
        self.assertEqual(classify(x,card,"best")[0],"transfer")
        x[6] = .005
        name,p = classify(x,card,"best")
        self.assertEqual(name,"expert")
        np.testing.assert_array_equal(p,[1,0,0])
        x[-1] = 0
        self.assertFalse(legal(x,ARMS).any())
        x[-1] = np.nan
        self.assertIsNone(classify(x,card,"best")[0])
        self.assertFalse(legal(x[:-1],ARMS).any())

    def test_matched_and_registered(self):
        self.assertEqual(len({s for g,s in TEST+PILOT}),126)
        self.assertFalse({s for g,s in TEST} & set(range(3101000,3101100)))
        for group in ("narrow","cube","bin","both"):
            for i in (0,1):
                self.assertEqual(sum(g==group and s%2==i for g,s in TEST),15)
        with self.assertRaises(ValueError):
            manifest("bad",["hybrid"],"dev")
        with self.assertRaises(ValueError):
            manifest("bad",["ft50"],"test")
        self.assertEqual(set(manifest("control",BASE,"test")["scenes"]),set(TEST))
        self.assertEqual(len(frozen_gates()),2)
        paired_rows = [dict(seed=s,policy="select",incident=0,complete=1) for g,s in PILOT]
        self.assertTrue(admit(paired_rows,"select"))
        self.assertFalse(admit(paired_rows[:-1],"select"))
        paired_rows[0]["incident"] = 1
        self.assertFalse(admit(paired_rows,"select"))

    def test_original(self):
        r = json.loads((OUT/"baseline.json").read_text())
        self.assertEqual(r["union_10h"],45)
        self.assertEqual(sum(r["furthest"].values()),75)
        self.assertEqual(transition(set(),set(range(6)))["exact_p"],.03125)
        self.assertEqual(transition({1},{1})["exact_p"],1)
        self.assertEqual(r["transition"]["loss"],0)
        self.assertEqual(len(csv_rows(OUT/"unresolved75.csv")),75)

    def test_archives(self):
        tracks = load("choice")
        self.assertEqual(len(tracks),72)
        for (g,s,a),d in tracks.items():
            e = tracks[g,s,"expert"]
            self.assertEqual(d["meta"]["features"],e["meta"]["features"])
            idx = [int(r["frame"]) for r in d["actions"] if int(r["applied"])]
            if idx:
                np.testing.assert_array_equal(d["command"][idx,:5],e["command"][idx,:5])
        table = csv_rows(CHOICE/"trials.csv")
        dev = [r for r in table if r["subset"]=="validation"]
        success = winners(paired(dev,6,3))
        self.assertEqual(len(set.union(*success.values())),4)
        self.assertEqual(len(success["expert"]),4)
        self.assertEqual(len([r for r in csv_rows(CHOICE/"summary.csv")
                              if r["method"]=="ppo" and r["completed"]=="4"]),3)
        self.assertNotIn("cards",json.loads((CHOICE/"eligibility.json").read_text()))
