"""Static geometry contracts and regression checks on measured records only."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_payload_protocol import development,cases,layout,fingerprint,SPLIT,TEST,RESERVED
from phase09_payload_archive import OUT,read,load,check_freeze
from phase09_payload_viewer import Viewer,best,cloud
from phase09_payload_cloud import explain,decide
from phase09_payload_motion import certificate


class Static(unittest.TestCase):
    def test_assignments(self):
        items = list(cases())
        self.assertEqual(len(items),120)
        self.assertEqual(Counter((g,layout(g,s).shape) for g,s in items),
            {(g,shape):15 for g in TEST for shape in ("round_bin","square_bin")})
        for k in SPLIT:
            items.extend(development(k))
        self.assertEqual(len({s for _,s in items}),len(items))
        self.assertEqual(len({fingerprint(layout(g,s)) for g,s in items}),len(items))
        self.assertFalse(set(s for _,s in items)&set(RESERVED))
        for f in ("sight-v1/trials","range-v1/trials","active-v1/views"):
            ids = {int(r["seed"]) for r in read(OUT.parent/("phase09-"+f+".csv"))}
            self.assertTrue(ids.isdisjoint(s for _,s in items))
        with self.assertRaises(ValueError):
            layout("narrow",3101000)

    def test_not_a_radius_cutoff(self):
        xyz = np.array([[[.014,0,.065],[.022,0,.065],[.010,0,.065],[0,0,.065]]])
        blank = xyz.copy()
        blank[:,:,:] *= 0
        fg = np.array([[True,True,True,False]])
        _,held = explain(xyz,fg,blank,np.array([0,0,.065]),np.eye(3),np.full(3,.014))
        np.testing.assert_array_equal(held,[[True,False,False,False]])

    def test_veto(self):
        v = dict(px=0,raw=[],kept=[])
        for other in (None,dict(v,px=1),dict(v,kept=[1])):
            self.assertNotEqual(decide(dict(top=v,other=other),"top",True)[0],"clear")
        dual = dict(top=v,other=dict(v,raw=[1]))
        self.assertEqual(decide(dual,"top",False)[0],"other_warning")
        self.assertEqual(decide(dual,"top",True)[0],"clear")

    def test_separation_requires_common_plane(self):
        b = SimpleNamespace(name="round_bin",outer=np.array([.2,.2]),height=.048,
                            center=np.zeros(2),uncertainty=.004)
        inside = np.array([[.1,0,.01],[-.1,0,.01]])
        self.assertLess(certificate(inside,b,.012)[1],0)
        # Both vertices are outside, but the line segment crosses the container.
        self.assertLess(certificate(inside*2,b,.012)[1],0)
        self.assertGreater(certificate(inside+[0,0,.12],b,.012)[1],0)


class Records(unittest.TestCase):
    def test_previous(self):
        old = read(OUT/"previous_views.csv")
        self.assertEqual(Counter(r["top"] for r in old),{"clear":61})
        self.assertEqual(Counter(r["chosen"] for r in old if int(r["plan_failure"])),
                         {"top":7,"minus":18,"plus":5})
        self.assertEqual(Counter(r["reason"] for r in read(OUT/"previous_losses.csv")),
                         {"plan_budget":11,"lower_link":4,"target_scene":1})

    def test_audit(self):
        rows = read(OUT/"pixels_parts.csv")
        self.assertEqual(len({r["seed"] for r in rows}),12)
        self.assertEqual(sum(int(r["n"]) for r in rows),594)
        self.assertTrue(all(json.loads(r["sources"])=={"block":int(r["n"])} for r in rows))
        self.assertTrue(all(float(r["raw_mm"])<0 for r in rows))
        self.assertTrue(all(int(r["transfer"])==0 for r in read(OUT/"pixels_trials.csv")))
        self.assertEqual(len(read(OUT/"link_options.csv")),36)

    def test_controls(self):
        for name,n in (("guard",6),("safety",9)):
            all_rows = read(OUT/(name+"_controls.csv"))
            rows = [r for r in all_rows if r["mode"]=="E"]
            self.assertEqual(len({(r["case"],r["seed"]) for r in rows}),13*n)
            self.assertTrue(all(int(r["deleted"])==0 for r in rows))
            self.assertTrue(all(int(r["pass_gate"])==(r["case"]=="clean") for r in rows))
            self.assertTrue(any(int(r["pass_gate"]) and r["case"]!="clean"
                                for r in all_rows if r["mode"]=="C"))

    def test_split(self):
        trials = read(OUT/"expert_experts.csv")
        self.assertEqual(len({r["scene"] for r in trials}),144)
        chosen = [r for r in trials if int(r["accepted"])]
        self.assertEqual(Counter(r["split"] for r in chosen),dict(train=28,val=5,offline=9))
        for r in chosen:
            self.assertTrue(all(int(r[k]) for k in ("bilateral","hold","hold9j","qualified")))
        self.assertEqual({int(r["seed"]) for r in read(OUT/"ridge_features.csv") if r["split"]!="prior"},
                         {int(r["seed"]) for r in chosen})
        for r in trials:
            self.assertEqual(fingerprint(layout(r["group"],int(r["seed"]))),r["scene"])

    def test_validation_selection(self):
        scores = read(OUT/"ridge_selection.csv")
        self.assertEqual(len(scores),80)
        best_row = min(scores,key=lambda x:(int(x["failures"]),float(x["mean_valid_deg"] or "inf")))
        chosen = json.loads((OUT/"sources.json").read_text())["ridge"]["runtime"]["chosen"]
        self.assertEqual((best_row["pool"],best_row["key"],float(best_row["alpha"])),
                         (chosen["pool"],chosen["key"],chosen["alpha"]))
        self.assertTrue(all(r["device"]=="cpu" and r["private"] for r in
                            json.loads((OUT/"sources.json").read_text()).values()))


class Replay(unittest.TestCase):
    def test_frozen_pilot(self):
        manifest = json.loads((OUT/"runs.json").read_text())
        run,freeze = manifest["run"],manifest["freeze"]
        v1 = json.loads((OUT/"sources.json").read_text())["pixels"]
        self.assertEqual((v1["id"],1,2),(run["id"],v1["version"],run["version"]))
        self.assertNotEqual(run["stripped_cells_sha256"],v1["stripped_cells_sha256"])
        self.assertTrue(run["private"] and run["device"]=="cpu")
        pilot = read(OUT/"pilot_trials.csv")
        check_freeze(pilot,freeze)
        pilot[0]["collision"] = "1"
        with self.assertRaises(AssertionError):
            check_freeze(pilot,freeze)

    def test_trial_denominators(self):
        freeze = json.loads((OUT/"runs.json").read_text())["freeze"]
        trials = read(OUT/"trials.csv")
        final = {s for g,s in cases()}
        self.assertEqual(len(read(OUT/"regression.csv")),10*len(freeze["eligible"]))
        for row in read(OUT/"stages.csv"):
            if row["scope"]!="all" or row["metric"]!="complete":
                continue
            g = row["group"]
            batch = [r for r in trials if int(r["seed"]) in final and r["policy"]==row["policy"]
                     and (g in ("all",r["group"]) or (g=="wide" and r["group"]!="narrow"))]
            self.assertEqual(int(row["n"]),len(batch))
            self.assertEqual(int(row["k"]),sum(int(r["complete"]) for r in batch))
            self.assertLessEqual(float(row["lo95"]),float(row["rate"])+1e-10)
            self.assertGreaterEqual(float(row["hi95"]),float(row["rate"])-1e-10)

    def test_switch_and_reset(self):
        tracks = load()
        p = Viewer(tracks,*best(tracks))
        # Same selected camera and recorded motion up to the transport decision.
        old,filtered = [tracks["cube",3172023,k] for k in "BC"]
        self.assertEqual(old["meta"]["reason"],"plan_budget")
        self.assertEqual(filtered["meta"]["strict_complete"],"1")
        for k in ("q","command","cube","velocity","time","sensor"):
            np.testing.assert_array_equal(old[k],filtered[k][:len(old[k])])
        for r in (old,filtered):
            self.assertEqual(r["meta"]["view"],"minus")
            self.assertEqual(len(r["minus_raw"]),2)
            self.assertEqual(len(r["minus_kept"]),0)
        self.assertLess(float(old["meta"]["min_mm"]),0)
        self.assertGreater(float(filtered["meta"]["min_mm"]),0)
        self.assertTrue(p.paused)
        seed = p.seed
        for k in "1234567":
            p.key(k)
            self.assertEqual(p.seed,seed)
            p.key("X")
            self.assertEqual(p.index,len(p.data["time"])-1)
            if p.depth_key:
                xyz,labels = cloud(p.data,p.depth_key)
                self.assertEqual(len(xyz),len(labels))
                self.assertTrue(np.isfinite(xyz).all())
            p.key("R")
            self.assertEqual(p.index,0)


if __name__=="__main__":
    unittest.main()
