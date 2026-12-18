"""Analytical contracts and saved CPU results. No local MuJoCo episode."""
import csv
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_withdraw_fusion import fusion
from phase09_withdraw_sweep import sat,refine,safe
from phase09_place_scan import rotation

OUT=ROOT/"results/phase09-place-stability-v1"


def read(name,folder=OUT):
    with (folder/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


class Contracts(unittest.TestCase):
    def test_axes_and_edge_contact(self):
        R=np.eye(3)
        R[:2,:2]=rotation(.38)
        pos=np.array([[.029,0,0],[.028,0,0],[.027,0,0]])@R.T
        half=np.full(3,.014)
        np.testing.assert_allclose(sat(pos,np.stack([R]*3),half,np.zeros(3),R,half),
                                   [.001,0.,-.001],atol=1e-9)

    def test_interval_and_ambiguity(self):
        self.assertEqual(refine(np.full(21,5.),np.full(20,.03),1),0)
        self.assertGreater(refine(np.full(21,.8),np.full(20,.03),1),0)
        good=dict(proxy_alarm=0,loss=.001,late_gap=2.,pred_right=3.,pred_body=2.,
                  wall_mm=4.,floor_mm=5.,step_bound=.1)
        self.assertTrue(safe(good))
        for k,x in dict(proxy_alarm=1,loss=.5,late_gap=.80,pred_right=0.,
                        pred_body=np.nan,wall_mm=.05,floor_mm=.8).items():
            self.assertFalse(safe(dict(good,**{k:x})))

    def test_no_verdict_on_missing_or_conflicting_signals(self):
        def call(a=.25,before=0.,visible=True,jaw=.48,f=.02):
            return fusion([before]*30,[a]*60,visible,jaw,[f,.01])["stable"]
        self.assertTrue(call())
        for opts in [dict(a=0),dict(before=.1),dict(a=np.nan),dict(visible=False),
                     dict(jaw=.46),dict(f=.15)]:
            self.assertFalse(call(**opts))
        self.assertFalse(fusion([0.]*30,np.linspace(.21,.29,60),True,.48,[0,0])["stable"])


class Archive(unittest.TestCase):
    def test_regression(self):
        def codes(d):
            return {x["seed"]:(x["end"],x["physical"],x["strict"]) for x in d}
        baseline=codes(read("test",ROOT/"results/phase09-place-v1"))
        self.assertEqual(len(baseline),30)
        self.assertEqual(codes(read("regression")),baseline)

    def test_no_overlap_and_matched_prefixes(self):
        test=read("test")
        self.assertEqual(len(test),60)
        known={r["seed"] for k in ("validation","regression","sensors","views","slip","challenge")
               for r in read(k)}
        pairs={r["seed"] for r in test}
        self.assertEqual(len(pairs),30)
        self.assertFalse(known & pairs)
        for seed in pairs:
            a,b=sorted([r for r in test if r["seed"]==seed],key=lambda r:r["policy"])
            self.assertEqual((a["policy"],b["policy"]),("A","D"))
            for k in ("shape","method","release","floor_mode","tx","ty","x","y"):
                self.assertEqual(a[k],b[k])
            if b["retry"]=="0" and b["extra_ik"]=="0":
                for k in ("started","permit","lift","hold","transfer","opened"):
                    self.assertEqual(a[k],b[k],(k,seed))
        self.assertEqual(sum(r["shape"]=="round_bin" for r in test),30)

    def test_live_approval_only_under_guard(self):
        for r in read("test")+read("retention")+read("validation"):
            if r["policy"]!="D" or r["withdraw"]!="1":
                continue
            self.assertTrue(safe({k:float(r[k]) for k in ("proxy_alarm","loss","late_gap",
                            "pred_right","pred_body","floor_mm","wall_mm","step_bound")}))
            self.assertTrue(float(r["left_peak"])<.15 and float(r["right_peak"])<.15)
            self.assertEqual(r["opened"],"1")
        for r in read("test"):
            if r["physical"]=="1":
                for k in ("opened","transfer","withdraw","stable60","hold"):
                    self.assertEqual(r[k],"1")
                for k in ("transport_drop","wrong","unexpected","pad_recontact"):
                    self.assertEqual(r[k],"0")

    def test_replay_matches_original_and_improved(self):
        import json
        meta=json.loads((OUT/"media.json").read_text())
        self.assertGreater(meta["demo"]["frames"],0)
        for k in ("continuous","comparison"):
            self.assertEqual(meta[k]["frames"],max(meta[k]["source_frames"]))
            self.assertLess(meta[k]["max_mae_40x24"],8)
            self.assertEqual(len(meta[k]["sha256"]),64)
        for r in read("replay"):
            prior=next(x for x in read("validation" if r["policy"]=="D" else "regression")
                       if x["seed"]==r["seed"])
            for k in ("physical","strict","end","nframes"):
                self.assertEqual(r[k],prior[k])
            for k in ("placement_mm","left_peak","release_mm","rotation_deg","duration"):
                self.assertAlmostEqual(float(r[k]),float(prior[k]),places=6)

    def test_sensor_controls(self):
        from phase09_withdraw_fusion import height_veto
        self.assertFalse(height_veto(False,27.93))
        self.assertFalse(height_veto(True,float("nan")))
        self.assertFalse(height_veto(True,28.5))
        controls=read("challenge")
        self.assertEqual(len({(x["seed"],x["case"]) for x in controls}),128)
        self.assertEqual(sum(int(r["truth"]) for r in controls),48)
        for r in controls:
            self.assertEqual(int(r["vetted"]),height_veto(int(r["stable"]),float(r["top_mm"] or "nan")))

    def test_trajectory_audit_keeps_more_than_first_sample(self):
        rows=read("example")
        for policy in ("A","D"):
            samples=[r for r in rows if r["policy"]==policy]
            self.assertGreater(len(samples),5)
            self.assertTrue(np.isfinite([float(r["sat_l"]) for r in samples]).all())
            self.assertGreater(int(samples[-1]["step"]),20)
