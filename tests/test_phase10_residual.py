"""Offline protocol and score contracts, with no local policy or physics execution."""
import csv
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
import phase10_residual_spec as cfg
from phase09_payload_protocol import fingerprint, RESERVED


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class ResidualSpec(unittest.TestCase):
    def test_no_leakage(self):
        ids,scenes = set(),set()
        for split,n in zip(cfg.START,(24,6,24,12)):
            items = list(cfg.cases(split))
            self.assertEqual(len(items),n)
            for group,seed,_ in items:
                scene = cfg.fixture(group,seed)
                ids.add(seed)
                scenes.add(fingerprint(scene))
        self.assertEqual(len(scenes),66)
        self.assertEqual(len(ids),66)
        self.assertFalse(ids.intersection(RESERVED))
        for source in ("trials","pilot_trials","expert_experts"):
            rows = read(ROOT/"results/phase09-payload-v1"/(source+".csv"))
            self.assertTrue(scenes.isdisjoint(r["scene"] for r in rows))
            self.assertTrue(ids.isdisjoint(int(r["seed"]) for r in rows))
        with self.assertRaises(ValueError):
            cfg.fixture("narrow",3101000)

    def test_softening_is_not_an_amplifier(self):
        path = np.zeros((50,6))
        path[:32,5] = .25
        path[32:42,5] = np.linspace(.249,.228,10)
        path[42:,5] = .228
        q = path[0].copy()
        old = path.copy()
        for x in (-100.,-1.,0.,.1,1.,100.):
            self.assertLessEqual(abs(cfg.transform(x,False)),cfg.BIAS)
            out = cfg.soften(path,cfg.transform(x,True))
            np.testing.assert_array_equal(out[:,:5],path[:,:5])
            np.testing.assert_array_equal(out[:32],path[:32])
            self.assertTrue((out[:,5]>=path[:,5]).all())
            self.assertTrue((np.diff(out[:,5])<=0).all())
            self.assertTrue((cfg.jaw_rates(q,out)<=cfg.jaw_rates(q,path)+1e-8).all())
        np.testing.assert_array_equal(path,old)
        for bad in (np.nan,-.001,.015,np.inf):
            with self.assertRaises(ValueError):
                cfg.soften(path,bad)
        with self.assertRaises(ValueError):
            cfg.transform(np.nan,True)
        with self.assertRaises(ValueError):
            cfg.soften(np.zeros_like(path),.001)

    def test_hazard_overrides_success(self):
        row = dict(qualified=1,gate=1,bilateral=1,hold=1,hold9j=1,states="GRASP",
                   duration=15.,peak_pad_n=6.,complete=1)
        self.assertEqual(cfg.partial_score(row,.5),(8.75,1.,.25))
        self.assertTrue(cfg.eligible([row]))
        for hazard in ("collision","wrong","drop","unexpected","recontact","overload"):
            bad = dict(row,**{hazard:1})
            self.assertEqual(cfg.partial_score(bad,.5),(-100.,0.,0.))
            self.assertFalse(cfg.eligible([row,bad]))
        for missing in ("qualified","hold9j","hold","gate","bilateral"):
            bad = dict(row,**{missing:0})
            self.assertEqual(cfg.partial_score(bad,.5),(-2.,0.,0.))
        self.assertFalse(cfg.eligible([]))
        self.assertFalse(cfg.eligible([dict(row,complete=0)]))
        self.assertFalse(cfg.eligible([dict(row,recontacts=1)]))

    def test_only_observations(self):
        x = cfg.observe(np.zeros(6), np.array([.1,.2,.043]), np.array([.1,.2]),
                        .12,.12,.028,True)
        self.assertEqual(x.shape,(13,))
        self.assertEqual(x[-1],1)
        np.testing.assert_array_equal(x[:10],0)
        with self.assertRaises(ValueError):
            cfg.observe(np.zeros(6), np.array([.1,.2,np.nan]), np.array([.1,.2]),
                        .12,.12,.028,True)


@unittest.skipUnless((ROOT/"results/phase10-residual-v1/freeze.json").exists(),
                     "Run the Kaggle archive verifier to install measured records")
class SavedResidual(unittest.TestCase):
    def test_split_and_actual_actions(self):
        from phase10_residual_archive import OUT,validate
        import json
        freeze = json.loads((OUT/"freeze.json").read_text())
        modes = {"train":[k+str(i) for k in "RW" for i in range(3)],
                 "validation":"EGRW","fault":"ER" if freeze["winner"] else "E",
                 "test":freeze["eligible"]}
        for split,cohort in modes.items():
            if cohort:
                name = "trials" if split=="test" else split
                validate(read(OUT/(name+".csv")),split,cohort)
        self.assertEqual(freeze["tests"],list(map(list,cfg.cases("test"))))
        if "R" in freeze["eligible"]:
            self.assertEqual(freeze["unsafe_faults"],0)
            self.assertIn(freeze["winner"],("R","W"))
            self.assertEqual(freeze["sha256"]["residual.pt"],
                             freeze["sha256"][freeze["winner"]+".pt"])

    def test_learning_count(self):
        from phase10_residual_archive import OUT
        data = read(OUT/"train.csv")
        updates = read(OUT/"updates.csv")
        self.assertEqual(len(data),144)
        self.assertEqual(len(updates),24)
        self.assertEqual(sum(int(r["decisions"]) for r in data),
                         sum(int(r["decisions"]) for r in updates))
        self.assertEqual({int(r["replica"]) for r in data},set(cfg.SEEDS))
        # At initialization the two force weights differ only after reward evaluation.
        matches = {}
        for r in data:
            if r["batch"]=="0":
                k = r["seed"],r["replica"]
                values = r["lower_delta"],r["close_delta"],r["initial"]
                self.assertEqual(matches.setdefault(k,values),values)
        self.assertEqual(len(matches),18)

    def test_saved_replay_terminal(self):
        from phase10_residual_archive import load
        tracks = load()
        self.assertTrue(tracks)
        for (g,s,k),f in tracks.items():
            self.assertEqual(f["meta"]["group"],g)
            self.assertEqual(f["meta"]["stop"],f["events"][-1]["state"])
            self.assertEqual(int(f["meta"]["steps"]),int(f["events"][-1]["commands"]))
            self.assertEqual(s,int(f["meta"]["seed"]))
            self.assertEqual(k,f["meta"]["policy"])
