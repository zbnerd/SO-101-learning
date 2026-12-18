"""Offline replay contracts. No training, weights or scene creation required."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
# The legacy digest module imports the entire inference stack. Isolate pure CPU features.
with patch.dict(sys.modules,{"phase09_transfer":SimpleNamespace(identity=None)}):
    from phase09_goal_bc import encode, predict, SPLIT, ARMS
    from phase09_goal_residual import template

DATA = ROOT/"results/phase09-goal-v1"


def rows(name):
    with (DATA/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def groups(name, modes, seeds, digest):
    records = rows(name)
    assert len(records)==len(seeds)*len(modes)
    assert {int(r["seed"]) for r in records}==set(seeds)
    for s in seeds:
        group = {r.get("mode",r.get("policy")):r for r in records if int(r["seed"])==s}
        assert set(group)==set(modes)
        assert len({r[digest] for r in group.values()})==1
        yield group


class Goals(unittest.TestCase):
    def test_only_current_features(self):
        xyz = np.array([.15,.12,.014])
        q = np.arange(54).reshape(9,6)*.001
        x = encode(q,xyz,0,.028,xyz+.01,"lower")
        y = encode(q,xyz,np.pi,.028,xyz+.01,"close")
        np.testing.assert_allclose(x[:63],y[:63],atol=1e-15)
        np.testing.assert_allclose(x[57:60],-.01)
        np.testing.assert_allclose(x[6:12],q[0]-q[1])
        np.testing.assert_equal(y[63:],[0,1])
        self.assertEqual(len(x),ARMS["goal_phase"])
        with self.assertRaises(ValueError):
            encode(q,xyz,np.nan,.028,xyz,"close")
        with self.assertRaises(ValueError):
            encode(q[:8],xyz,0,.028,xyz,"lower")

    def test_unseen_columns_cannot_change_control(self):
        x = np.arange(65,dtype=float)
        for n in ARMS.values():
            model = dict(mx=np.zeros(n),scale=np.ones(n),w=np.ones((n,300)),my=np.zeros(300))
            u = predict(model,x)
            masked = x.copy()
            masked[n:] = np.nan
            np.testing.assert_array_equal(predict(model,masked),u)
            self.assertEqual(u.shape,(300,))
        a = template(.47,.34,.30)
        self.assertEqual(len(a),50)
        self.assertTrue((np.diff(a)<=1e-12).all())
        np.testing.assert_allclose(a[-9:],.30)

    def test_paired_frozen_inputs(self):
        x = rows("chunk_trials")
        self.assertEqual(len(x),114)
        for seed in range(2951000,2951006):
            for policy in ("bc","act","diffusion"):
                paired = [r for r in x if r["seed"]==str(seed) and r["policy"]==policy]
                self.assertEqual(len(paired),5 if policy=="bc" else 7)
                self.assertEqual(len({r["initial"] for r in paired}),1)
                self.assertEqual(len({r["first_target"] for r in paired if r["case"]!="no_rgb"}),1)
                for r in paired:
                    self.assertEqual(r["expert_hold"],"90")
                    self.assertLessEqual(int(r["first_1mm"]),int(r["first_5mm"]))
        for group in groups("transfer",["fsm","bc","act","diffusion"],range(2951000,2951006),"prefix"):
            self.assertEqual({r["budget"] for r in group.values()},{group["fsm"]["budget"]})
            self.assertEqual(group["fsm"]["passed"],"1")
            for r in group.values():
                self.assertLessEqual(int(r["issued"]),int(r["budget"]))

    def test_episode_split_and_training_failures(self):
        ids = [s for block in [*SPLIT.values(),range(2963000,2963012),range(2964000,2964012)]
               for s in block]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertFalse(set(ids)&{11,23,37,53,71,*range(3101000,3101100)})
        records = {int(r["seed"]):r for r in rows("segments")}
        self.assertEqual(len(records),30)
        self.assertEqual(records[2960004]["success"],"0")
        for r in rows("prediction"):
            seed = int(r["seed"])
            self.assertIn(seed,SPLIT[r["split"]])
            self.assertEqual(records[seed]["success"],"1")
        for g in groups("goal_bc",ARMS,SPLIT["development"],"prefix"):
            for r in g.values():
                self.assertEqual(r["prefix"],records[int(r["seed"])]["prefix"])
                self.assertEqual(r["success"],str(int(r["same"]=="1" and r["reason"]=="segment_end")))

    def test_sealed_test_and_veto(self):
        pairs = [("jaw_test",["fsm","bc","act"],2963000,"command_sha"),
                 ("goal_test",["fsm","history","goal"],2964000,"entry")]
        for name,modes,start,key in pairs:
            for g in groups(name,modes,range(start,start+12),key):
                for mode,r in g.items():
                    self.assertEqual(r["fallback"],"0")
                    if mode=="history":
                        self.assertFalse(r["complete"])
                    elif r["complete"]=="1":
                        self.assertEqual(r["stop"],"COMPLETE")
                        self.assertEqual([r[k] for k in ("bilateral","lift","hold","placed")],["1"]*4)
                        self.assertEqual([r[k] for k in ("drop","collision","unexpected")],["0"]*3)
        for g in groups("residual",["nominal","residual"],SPLIT["development"],"prefix"):
            self.assertEqual(g["nominal"]["width_mm"],g["residual"]["width_mm"])
        for r in rows("residual_fit"):
            self.assertIn(r["split"],["train","validation"])

    def test_saved_notebooks(self):
        versions = json.loads((DATA/"runs.json").read_text())["versions"]
        for run in versions:
            self.assertTrue(run["is_private"])
            self.assertFalse(run["enable_gpu"] or run["enable_internet"])
            for name,sha in run["outputs"].items():
                if name!="chunk_trace.csv":
                    self.assertEqual(hashlib.sha256((DATA/name).read_bytes()).hexdigest(),sha)
        for file in ("video","jaw_video"):
            meta = json.loads((DATA/(file+".json")).read_text())
            self.assertEqual(meta["frames"],max(meta["source_frames"]))
            self.assertEqual(meta["fps"],15)
            self.assertLess(meta["max_mae_40x24"],8)

    def test_destination_crossover_and_support_veto(self):
        original = {r["seed"]:r for r in rows("goal_test") if r["mode"]=="goal"}
        paired = rows("shape")
        self.assertEqual(len(paired),17)
        swapped = {r["seed"] for r in paired if r["flip"]=="1"}
        self.assertEqual(swapped,set(original))
        self.assertEqual({r["seed"] for r in paired if r["flip"]=="0"},
                         {s for s,r in original.items() if r["complete"]=="0"})
        for r in paired:
            before = original[r["seed"]]
            self.assertEqual(r["shape"]!=before["shape"], r["flip"]=="1")
            for field in ("entry","complete","reason"):
                self.assertEqual(r[field],before[field])
            if r["reason"]=="no_support":
                self.assertEqual(r["trim"],"2")
                self.assertEqual(float(r["last_max"]),0.)
            if r["reason"]=="withdraw_margin":
                self.assertLess(float(r["pred_body"]),.75+float(r["step_bound"]))
