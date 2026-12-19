"""Offline contracts. No local network optimization, policy inference or physics execution."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
import phase10_jaw_spec as cfg


class JawProtocol(unittest.TestCase):
    def test_bounds_and_splits(self):
        seeds = [*cfg.TRAIN,*cfg.VALID,*cfg.FAULT]
        self.assertEqual(len(set(seeds)),len(seeds))
        self.assertTrue(all(3610000<=s<=3619999 for s in seeds))
        self.assertEqual(cfg.method("jaw_scratch_sac"),("scratch","sac"))
        self.assertEqual(cfg.method("jaw_ppo"),("full","ppo"))
        for bad in ("future","other","jaw_bc"):
            with self.assertRaises(ValueError):
                cfg.method(bad)
        for z in (-1000.,-1.,0.,1.,1000.):
            hist = [.32]*3
            for i in range(50):
                a,d,peaks = cfg.propose(.32,hist[-3:],i,z)
                self.assertTrue(np.isfinite(peaks).all())
                self.assertLessEqual(abs(d),cfg.BOUND)
                self.assertTrue(np.all(np.array(peaks)<cfg.JAW_LIMITS))
                self.assertAlmostEqual(a-d,.32)
                if i<18 or z==0:
                    self.assertEqual(d,0.)
                hist.append(a)
        for val in (np.nan,np.inf):
            with self.assertRaises(ValueError):
                cfg.propose(.3,[.3]*3,19,val)

    def test_sensor_inputs(self):
        x = cfg.observe(np.zeros(6),np.array([.1,.2,.05]),np.array([.1,.2]),
                        .028,.0,[6.,3.],18)
        np.testing.assert_allclose(x[:10],0.)
        np.testing.assert_allclose(x[10:],[.5,.25,.36])
        for frame,pads in ((19,[0.,0.]),(34,[np.nan,0.]),(34,[0.])):
            with self.assertRaises(ValueError):
                cfg.observe(np.zeros(6),np.zeros(3),np.zeros(2),.028,.3,pads,frame)

    def test_costs_never_pay_for_a_drop(self):
        from phase10_jaw_report import sensitivity
        frame = dict(xy_mm=0.,left=0.,right=0.,jaw_delta=0.,jaw_jerk=0.,applied=1,gap_mm=39.)
        task = dict(seed=0,policy="jaw_ppo",score=-100.,complete=0,residual_cost=0.,commands=[frame]*3,
                    grip_drift_mm=0.,prelift_push_mm=0.,peak_pad_n=0.)
        costs = list(sensitivity([task]))
        self.assertEqual(len(costs),9)
        self.assertTrue(all(c["with_one_cost"]==-100. and c["applied_cost"]==0 for c in costs))
        self.assertEqual(next(c["normalized"] for c in costs if c["component"]=="bilateral"),1.)
        frame.update(left=12.,right=.2,jaw_delta=cfg.BOUND,jaw_jerk=1299.)
        task.update(score=98.,complete=1,residual_cost=1.,peak_pad_n=12.,grip_drift_mm=.3)
        costs = list(sensitivity([task]))
        self.assertTrue(all(98<=c["with_one_cost"]<=99 for c in costs))
        self.assertEqual(next(c["with_one_cost"] for c in costs if c["component"]=="energy"),98.)

    def test_screen(self):
        ok = dict(states="APPROACH",selected=1,complete=1,strict_complete=1,hold=1,pass_case=1)
        trains = [dict(ok,algo="ppo",seed=s,replica=r,decisions=2)
                  for s in cfg.TRAIN for r in cfg.SEEDS]
        valid = [dict(ok,policy=p,seed=s) for s in cfg.VALID for p in ("jaw_full","jaw_ppo")]
        faults = [dict(ok,policy="jaw_ppo",seed=s) for s in cfg.FAULT]
        self.assertEqual(cfg.permit(trains,valid,faults)[1],["jaw_full","jaw_ppo"])
        for bad in (faults[:-1],[dict(faults[0],unsafe=1),faults[1]],
                    [dict(faults[0],pass_case=0),faults[1]]):
            self.assertEqual(cfg.permit(trains,valid,bad)[1],["jaw_full"])
        for field in ("recontact","recontacts","collision","unexpected","wrong","overload","drop"):
            bad = [dict(trains[0],**{field:1}),*trains[1:]]
            self.assertEqual(cfg.permit(bad,valid,faults)[1],["jaw_full"])
        valid[-1]["complete"] = 0
        self.assertEqual(cfg.permit(trains,valid,faults)[1],["jaw_full"])


@unittest.skipUnless((ROOT/"results/phase10-jaw-v1/run.json").exists(),"Kaggle output pending")
class JawReceipt(unittest.TestCase):
    def test_records(self):
        from phase10_jaw_archive import load, OUT
        gate = json.loads((OUT/"jaw_gate.json").read_text())
        tracks = load()
        self.assertEqual(len([d for d in tracks.values() if d["meta"]["split"]=="train"]),36)
        self.assertTrue(set(gate["eligible"])<=set(cfg.METHODS))

    def test_decision_signals(self):
        from phase10_jaw_archive import load,read,OUT
        from phase10_jaw_report import decisions
        data = load()
        rows = list(decisions(data))
        self.assertEqual(rows and [{k:str(v) if v is not None else "" for k,v in r.items()} for r in rows],
                         read(OUT/"decisions.csv"))
        self.assertEqual([sum(r["split"]==s for r in rows) for s in ("train","validation")],[60,48])
        self.assertFalse(any(r["touch"] for r in rows))
        timing = read(OUT/"timing.csv")
        self.assertEqual(len(timing),24*32)
        self.assertEqual(sum(int(r["any_seen"]) for r in timing if r["step"]=="34"),8)
        first = [d["meta"] for d in data.values()
                 if d["meta"]["split"]=="train" and d["meta"]["batch"]=="0"]
        self.assertEqual(len(first),18)
        self.assertEqual({(r["seed"],r["replica"],r["sha256"]) for r in first if r["algo"]=="ppo"},
                         {(r["seed"],r["replica"],r["sha256"]) for r in first if r["algo"]=="sac"})
