"""Unit and archive checks only. Dynamics and scene tests run in Kaggle."""
import csv
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
import phase09_carry_stability as stability
import phase09_carry_plan as plan
import phase09_carry_bin as bins
import phase09_carry_check as check

OUT=ROOT/"results/phase09-path-v1"


class Safety(unittest.TestCase):
    def test_ramp_monotone_same_height(self):
        for mode in "ABCDE":
            u=stability.profile(mode)
            self.assertEqual(len(u),60)
            self.assertAlmostEqual(u[-1],1.)
            self.assertTrue((np.diff(u)>0).all())

    def test_geom(self):
        # The centred obstacles and carried object have one separating dimension.
        c=np.array([[0.,0.,0.]])
        e=np.full((1,3),.01)
        for off,want in [(.022,.002),(.018,-.002),(.020,0)]:
            self.assertAlmostEqual(plan.gap(c,e,c+[0,0,off],e)[0,0],want)
        rot=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        np.testing.assert_allclose(plan.extent(rot,[1,2,3]),[2,1,3])

    def test_sensing(self):
        def box(x,kind="round_bin",status="clear"):
            return SimpleNamespace(center=np.array([x,0]),height=.048,name=kind,status=status)
        for b,ok in [(None,False),(box(.032),True),(box(.06),False),(box(.0,"square_bin"),False),
                     (box(0,status="occupied"),False),(box(0,status="occluded"),False)]:
            self.assertEqual(bins.consistent(box(0),b),ok)

    def test_swept_motion_and_jaw(self):
        q=np.zeros(6)
        q[5]=.29
        state=SimpleNamespace(q=q,ctrl=q+[.001,0,0,0,0,-.008])
        chain=[q+[.1,0,0,0,0,0],q+[.1,.3,0,0,0,0]]
        u=plan.trajectory(state,chain)
        self.assertTrue((u[:,5]==state.ctrl[5]).all())
        np.testing.assert_allclose(u[-1],chain[-1]+state.ctrl-state.q)
        self.assertTrue((plan.arm.rates(state.ctrl,u)<=plan.arm.MAX_RATE).all())

    def test_contact_labels(self):
        for a,b,want in [("pad","payload",""),("arm","pad","self"),
                         ("table","payload","payload_table"),("bin","arm","robot_bin"),
                         ("payload","arm","payload_arm"),("obstacle","pad","robot_obstacle")]:
            self.assertEqual(check.category(a,b),want)
            self.assertEqual(check.category(b,a),want)

    def test_connect(self):
        q=np.zeros(6)
        goal=q+.5
        def search(f):
            return plan.connect(q,goal,f,np.random.default_rng(17),q-1,q+1,8)
        self.assertIsNone(search(lambda a,b:False))
        np.testing.assert_allclose(search(lambda a,b:True)[-1],goal)


def table(name):
    with (OUT/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


class Evidence(unittest.TestCase):
    def test_previous_9j_preserved(self):
        with (ROOT/"results/phase09-lift-v1/test_trials.csv").open() as stream:
            baseline=[r for r in csv.DictReader(stream) if r["method"]=="adaptive"]
        actual=table("regression")
        self.assertEqual(len(actual),30)
        for a,b in zip(baseline,actual,strict=True):
            for field in ("seed","status","qualified","permit","lift","hold","pipeline","result"):
                self.assertEqual(a[field],b[field],field)
            if a["permit"]=="1":
                for field in ("max_n","ascent_mm","slip_max","push_mm","recontacts"):
                    self.assertAlmostEqual(float(a[field]),float(b[field]),places=6)

    def test_splits_and_pairing(self):
        static=table("static_test")
        self.assertEqual(len(static),60)
        self.assertEqual([(r["seed"],r["mode"]) for r in static],
                         [(str(i),m) for i in range(2521000,2521030) for m in "AE"])
        self.assertTrue({r["seed"] for r in static}.isdisjoint(
            r["seed"] for r in table("regression")+table("ramp_validation")))

    def test_obb(self):
        p=np.array([[0.,0.,0.]])
        e=np.full((1,3),.01)
        for off in (.022,.018,.02):
            g=plan.separation(p[0],np.eye(3),e[0],p+[0,0,off],e)
            self.assertAlmostEqual(g[0],off-.02)

    def test_test_coverage_and_physical_gates(self):
        scene=table("sessions")
        self.assertEqual([int(s["seed"]) for s in scene],list(range(2551000,2551030)))
        self.assertEqual(sum(s["shape"]=="round_bin" for s in scene),15)
        self.assertTrue({r["seed"] for r in scene}.isdisjoint(r["seed"] for r in table("val_sessions")))
        paths=table("paths")
        views=table("views")
        self.assertEqual({v["case"] for v in views},set(check.world.CASES))
        for view in views:
            rows=[r for r in paths if r["seed"]==view["seed"] and r["case"]==view["case"] and r["rise"]=="0"]
            self.assertEqual([r["method"] for r in rows],list("ABCD"))
            if view["consistent"]=="0":
                self.assertTrue(all(r["planned"]=="0" for r in rows))
            for r in rows:
                if r["planned"]=="1":
                    self.assertEqual(r["checked"],"1")
                    self.assertGreater(float(r["clear_mm"]),0)
                if r["physical_ok"]=="1":
                    self.assertEqual(r["collision"],"0")
                    self.assertEqual(r["lost"],"0")
                    self.assertLessEqual(float(r["slip_mm"]),2)
                    self.assertLessEqual(float(r["turn_deg"]),5)
                    self.assertLessEqual(float(r["tcp_mm"]),5)
                    self.assertEqual(int(r["substeps"]),int(r["frames"])*20)

    def test_movie_matches_validation(self):
        import json
        data=json.loads((OUT/"val_movie.json").read_text())
        self.assertEqual(data["frames"],data["decoded"])
        for s in data["streams"]:
            r,=[r for r in table("val_paths") if r["seed"]==str(s["seed"]) and r["case"]==s["case"]
                and r["method"]==s["method"] and r["rise"]=="0"]
            for k in ("planned","physical_ok","contact","substeps","stop"):
                self.assertEqual(str(s[k]),r[k])

    def test_notebook_sources_and_archived_tables(self):
        import hashlib
        import json
        for run in json.loads((OUT/"versions.json").read_text())["versions"]:
            self.assertTrue(run["metadata"]["is_private"])
            self.assertFalse(run["metadata"]["enable_gpu"])
            for name,sha in run["outputs"].items():
                if name.endswith(("_steps.csv","_trace.csv")):
                    continue
                local=("val_" if run["version"]==5 else "")+name
                self.assertEqual(hashlib.sha256((OUT/local).read_bytes()).hexdigest(),sha)

    def test_visibility_boundary_is_never_more_permissive(self):
        trials=table("boundary")
        self.assertEqual(len(trials),13*13)
        for r in trials:
            self.assertLessEqual(int(r["guarded"]),int(r["old"]))
            if int(r["guarded"]):
                self.assertEqual(r["hidden"],"0")
        same,=[r for r in trials if r["seed"]=="2551007" and r["angle"]=="0.8"]
        self.assertEqual((same["old"],same["guarded"]),("1","0"))
        independent=[r for r in trials if r["split"]=="independent" and int(r["covered"])]
        self.assertEqual(len(independent),136)
        self.assertEqual(sum(int(r["guarded"]) for r in independent),2)
