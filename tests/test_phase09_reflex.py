"""Replay and calculation checks only. Plant and all policy calls ran on Kaggle."""
from collections import Counter
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_reflex_control import A,J,V,Jaw,blend,statistics
from phase09_reflex_protocol import load,read,OUT,PAIR,SINGLE,SHARDS,RESERVED,digest,best,screen
from phase09_reflex_viewer import Reflex,tracks
from phase09_pair_collect import paired


class Controllers(unittest.TestCase):
    def test_delayed_one_sided_reaction(self):
        jaw=Jaw(.4)
        self.assertEqual(jaw.change("A3",.2,.4,.3,[[.149,.149]]),.2)
        self.assertAlmostEqual(jaw.change("A3",.2,.4,.3,[[.15,0],[0,0]]),.35)
        self.assertTrue(jaw.seen)
        self.assertFalse(jaw.both)
        self.assertAlmostEqual(jaw.change("A3",.2,.4,.3,[[0,0]]),.35)
        self.assertAlmostEqual(jaw.change("A3",.5,.4,.3,[[.2,.2]]),.5)
        self.assertTrue(jaw.both)

    def test_substep_events_include_last_abort(self):
        data=[[120,.2,0,0,.44,.3],[121,.2,.2,0,.41,.3],[122,12,.4,0,.4,.3]]
        self.assertIsNone(statistics(data)["overload_step"])
        s=statistics(data+[[123,12.1,0,0,.38,.3]])
        self.assertEqual((s["first_touch"],s["first_pair"],s["overload_step"]),(120,121,123))
        self.assertAlmostEqual(s["one_ms"],5)
        self.assertAlmostEqual(s["additional_rad"],.06)
        self.assertEqual(statistics([]),{})

    def test_temporal_ensemble_absolute_target(self):
        # The same 0.31 rad target was proposed at two different measured angles.
        q=np.array([.45,.33])
        delta=np.array([-.14,-.02])
        seq=np.repeat((q+delta)[:,None],6,axis=1)
        for mode in ("C4","C5","C6","C7"):
            np.testing.assert_allclose(blend(mode,seq,.36),.31)
        seq[1,5]=.39
        self.assertGreater(blend("C5",seq,.31)[5],.35)
        self.assertLess(blend("C7",seq,.31)[5],.35)

    def test_control_limits(self):
        jaw=Jaw(.4)
        u=[jaw.change("D4",t,.4,.4,[]) for t in [0]*30+[.8]*60+[-.1]*40+[1.5]*120]
        for order,bound in enumerate((V,A,J),1):
            self.assertLessEqual(abs(np.diff([.4]*3+u,n=order)*30**order).max(),bound+1e-8)
        self.assertLessEqual(abs(Jaw(.4).change("D10",.9,.4,.3,[])-.3),.0006+1e-12)
        self.assertNotIn("seed",inspect.signature(Jaw.change).parameters)

    def test_no_negative_safety_margin(self):
        for name in ("bc_D4","act_D9","diffusion_C7"):
            row=dict(policy=name,complete="1",strict_complete="0",reason="",peak_pad_n="11")
            for alarm in [dict(reason="overload"),dict(peak_pad_n="12.01"),dict(drop=1),
                          dict(recontact=1),dict(wrong=1),dict(reason="close_range")]:
                self.assertFalse(screen([row,dict(row,**alarm)])[name]["accepted"])
        self.assertIsNone(best(screen([dict(row,policy="bc_D10")]),"bc"))


class Data(unittest.TestCase):
    def test_preservation(self):
        p=load(OUT/"protocol.json")
        for name,sha in p["prior"].items():
            self.assertEqual(sha,digest(PAIR/name))
        self.assertEqual(len(set(p["scenes"].values())),132)
        self.assertFalse(set(p["scenes"])&set(load(PAIR/"protocol.json")["scenes"]))
        self.assertFalse(set(map(int,p["scenes"]))&set(RESERVED))
        self.assertEqual(len(p["development"]),12)
        self.assertEqual(set(Counter((group,seed%2) for group,seed in p["test"]).values()),{15})

    def test_baseline_equivalence(self):
        old={r["track"]:r for r in read(PAIR/"dev/trials.csv")}
        rows=read(OUT/"contact/trials.csv")
        self.assertEqual(len(rows),42)
        for r in rows:
            self.assertEqual(old[r["track"]]["sha256"],r["sha256"])
            if r["policy"].startswith(("act_","bc_")):
                self.assertEqual(r["reason"],"overload")
                self.assertGreaterEqual(float(r["one_ms"]),float(r["both_ms"]))
            if r["policy"]=="diffusion_real4367_jaw":
                self.assertEqual(r["peak_frame"],"158")

    def test_fixed_inputs(self):
        self.assertEqual(len(read(OUT/"joints/runs.csv")),4367)
        self.assertEqual(len(read(OUT/"plant/physics.csv")),108)
        r=read(OUT/"seeds/noise.csv")
        self.assertEqual(len(r),420)
        self.assertEqual(len({i["noise"] for i in r if i["noise"].isdigit()}),30)
        self.assertLess(load(OUT/"seeds/analysis.json")["max_error_rad"],1e-5)

    def test_rescreen(self):
        for key in SINGLE:
            rows=read(OUT/key/"trials.csv")
            self.assertEqual(screen(rows),load(OUT/key/"screen.json"))
            self.assertEqual(set(Counter(r["policy"] for r in rows).values()),{6})
            self.assertFalse(any(int(r["fallback"]) for r in rows))
            self.assertEqual(len({r["seed"] for r in rows}),6)

    def test_recording(self):
        b=tracks(["contact","slow"])
        viewer=Reflex(b,"narrow",3700000,"bc_A3")
        self.assertTrue(viewer.paused)
        viewer.key("C")
        self.assertGreater(viewer.elapsed,0)
        viewer.key("O")
        self.assertEqual(viewer.policy,"bc_real4367_jaw")
        viewer.key("O")
        self.assertEqual(viewer.policy,"bc_A3")
        viewer.key("Q")
        self.assertEqual(viewer.seed,3700003)
        viewer.key("C")
        first=int(viewer.data["meta"]["first_touch"])
        self.assertEqual(viewer.index,(first+19)//20)
        self.assertEqual(viewer.index,viewer.data["first"])
        at=viewer.elapsed
        viewer.key("O")
        self.assertEqual(at,viewer.elapsed)
        self.assertTrue(viewer.paused)
        self.assertEqual(viewer.data["meta"]["reason"],"overload")

    def test_observed_touch_and_exact_alarm(self):
        for job in ("contact","slow"):
            examples=read(OUT/job/"example.csv")
            for key in set(r["track"] for r in examples):
                trial,=[r for r in read(OUT/job/"trials.csv") if r["track"]==key]
                sensor=[[float(r[k]) for k in ("step","left","right","load","angle","target")]
                        for r in examples if r["track"]==key]
                np.testing.assert_array_equal(np.diff(np.array(sensor)[:,0]),1)
                measures=statistics(sensor)
                for k,v in measures.items():
                    if v is None:
                        self.assertFalse(trial[k])
                    else:
                        self.assertAlmostEqual(float(trial[k]),v)
                if job=="contact":
                    self.assertEqual(measures["overload_step"],sensor[-1][0])
                else:
                    self.assertEqual(trial["complete"],"1")

    def test_policy_combinations_and_preclose(self):
        reference=read(OUT/"joint/trials.csv")
        for key in SINGLE:
            reference.extend(read(OUT/("check-"+key)/"trials.csv"))
        paired(reference,load(OUT/"protocol.json")["development"],{r["policy"] for r in reference})
        def hashes(policy):
            return {r["seed"]:r["sha256"] for r in reference if r["policy"]==policy}
        self.assertEqual(hashes("act_D9"),hashes("act_A3_D9"))
        self.assertNotEqual(hashes("bc_D4"),hashes("bc_A3_D4"))

    def test_final_admission(self):
        spec=load(OUT/"freeze.json")
        for source,sha in spec["source"].items():
            self.assertEqual(digest(OUT.parents[1]/"research"/f"phase09_reflex_{source}.py"),sha)
        self.assertEqual(sorted(load(OUT/"protocol.json")["test"]),
                         sorted(v for job in SHARDS for v in spec["jobs"][job]))
        self.assertTrue(all(spec["selection"][s]["accepted"] for s in spec["labels"]))
        rows=[]
        for job in SHARDS:
            self.assertEqual(load(OUT/job/"study.json"),spec)
            trial=read(OUT/job/"trials.csv")
            paired(trial,spec["jobs"][job],spec["labels"])
            rows+=trial
        self.assertEqual(len(rows),120*len(spec["labels"]))
        self.assertEqual(len(set(r["seed"] for r in rows)),120)
        self.assertEqual(len(read(OUT/"transitions.csv")),120)
        hist=load(OUT/"joint/study.json")["selection"]
        self.assertEqual(dict(hist,**screen(read(OUT/"joint/trials.csv"))),spec["selection"])
        for name in spec["labels"][1:]:
            self.assertEqual(name,best(spec["selection"],name.split("_")[0]))
        for r in rows:
            self.assertLessEqual(int(r["steps"]),18000)
            self.assertEqual(int(r["fallback"]),0)
            if r["policy"]!="fsm" and int(r["complete"]):
                self.assertGreater(int(r["learned"]),0)

    def test_noise_diagnostic(self):
        scores=read(OUT/"rng_control.csv")
        self.assertEqual(len(scores),8)
        self.assertEqual(set((int(r["seed"]),r["scheme"]) for r in scores),
                         {(s,m) for s in range(803,807) for m in ("fixed","vary")})
        original={r["seed"]:r["sha256"] for r in read(OUT/"chunk/trials.csv")
                  if r["policy"]=="diffusion_C7"}
        traced={r["seed"]:r["sha256"] for r in read(OUT/"repeat/trials.csv")
                if r["policy"]=="diffusion_C7_trace"}
        self.assertEqual(len(original),6)
        self.assertEqual(original,traced)

    def test_independent_telemetry(self):
        for job in SHARDS:
            trials=read(OUT/job/"trials.csv")
            rows=read(OUT/job/"decisions.csv")
            self.assertEqual(sum(int(r["decisions"] or 0) for r in trials),len(rows))
            for d in rows:
                latest=float(np.float32(d["latest"]))
                self.assertEqual(int(d["blend_change"]),int(abs(latest-float(d["raw"]))>1e-8))
                self.assertEqual(d["filtered"],d["jaw_cmd"])
            ends={r["track"]:r for r in read(OUT/job/"events.csv")}
            for trial in trials:
                end=ends[trial["track"]]
                self.assertEqual(end["state"],trial["stop"])
                self.assertAlmostEqual(float(end["sim_s"]),float(trial["duration"]),places=4)
