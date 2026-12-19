"""Validate 10k safety predicates, mock handoff and saved measurements only."""
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
from phase10_routes import Routes, offsets, separate, admissible
from phase10_routes_paths import roadmap, tree, trace, compare


def fixture():
    return Obj(center=np.array([.14, -.21]), outer=np.array([.208,.182]),
               uncertainty=.004, yaw=.11, height=.048, name="square_bin")


class Planes(unittest.TestCase):
    def test_shared_witness_preserves_cushion(self):
        b = fixture()
        n = np.array([np.cos(b.yaw), np.sin(b.yaw)])
        contact = b.center + n*(b.outer[0]/2+.008+.012)
        low = np.r_[contact, .024]
        self.assertFalse(separate(np.array([low]),b,.012))
        outside = np.r_[contact+n*.001,.024]
        self.assertTrue(separate(np.array([outside]),b,.012))
        self.assertFalse(separate(np.array([outside]),b,.0135))
        # Opposite vertices can be outside yet the segment intersects.
        across = np.r_[b.center-n*.16,.024]
        self.assertFalse(separate(np.array([outside,across]),b,.012))
        # A common oblique plane can still certify a sloped part.
        top = np.r_[contact-n*.005,.090]
        lower = np.r_[contact+n*.012,.040]
        self.assertTrue(separate(np.array([top,lower]),b,.012))
        b.name = "round_bin"
        self.assertFalse(separate(np.array([top,lower]),b,.012))

    def test_offset_bound(self):
        pl = Obj(bin=fixture(),half=np.full(3,.014))
        choices = list(offsets(pl.bin.center))
        self.assertEqual(len(choices),9)
        self.assertTrue(np.array_equal(choices[0],[0,0]))
        self.assertTrue(all(admissible(pl, x) for x in choices))
        pl.bin.uncertainty += .002
        self.assertFalse(admissible(pl, choices[1]))
        self.assertTrue(admissible(pl, choices[2]))
        self.assertEqual(len(list(offsets(np.zeros(2)))), 1)

    def test_complete_shadow_dispatch(self):
        x,goal = np.zeros(6),np.array([1,0,0,0,0,0])
        class Planner:
            p = Obj(lo=-np.ones(6),hi=2*np.ones(6))
            state, tcp, goal_xy = Obj(q=x),x[:3],goal[:2]
            def waypoints(self,method,rise,seed):
                return ([goal/2,goal] if method=="B" else [goal]),"ok",.1
            def edge(self,a,b):
                return True
            def ik(self,prev,point):
                return prev
            def generate(self,method,seed):
                chain,_,_ = self.waypoints(method,0,seed)
                return dict(method=method),chain,[]
        plan = Planner()
        rows = list(compare(plan,7))
        self.assertEqual(len(rows),12)
        self.assertTrue(all(path[-1][5]==0 for _,path,_ in rows if path))
        self.assertEqual(plan.waypoints.__func__,Planner.waypoints)

    def test_bounded_search_rejection(self):
        p = Obj(p=Obj(lo=np.zeros(6),hi=np.ones(6)),edge=lambda *_: False)
        x = np.full(6,.1)
        goal = x + [.2,0,0,0,0,0]
        self.assertIsNone(roadmap(p,x,goal,7))
        for kind in ("rrt","star","informed"):
            self.assertIsNone(tree(p,x,goal,7,kind))
        self.assertEqual(trace([0,1,2,3],[-1,0,0,1],3),[1,3])


class LongHorizon(unittest.TestCase):
    def test_held_frame_in_paired_recordings(self):
        from io import BytesIO
        from zipfile import ZipFile
        from phase10_routes_archive import read, OUT, FIG
        from phase10_routes_diffusion import decision_frame, target
        rows = [r for r in read(OUT/"trials.csv") if r["policy"]=="E" and int(r["complete"])]
        self.assertEqual(len(rows),16)
        with ZipFile(FIG/"replay.zip") as z:
            for r in rows:
                with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as d:
                    u = d["command"]
                    i = decision_frame(u)
                    self.assertEqual(d["state"][i],"VERIFY_HOLD")
                    self.assertEqual(target(u,i).shape,(15,))

    def test_no_future_or_aperture_in_labels(self):
        from phase10_routes_diffusion import decision_frame, target, STEPS, OUT, WIDTH, encode
        u = np.zeros((190,6))
        u[:20,5] = .48
        u[20:,5] = .28
        i = decision_frame(u)
        self.assertEqual(i,72)
        u[i:,0] = np.linspace(0,1,len(u)-i)
        self.assertEqual(decision_frame(u),i)
        y = target(u,i)
        self.assertEqual(y.shape,(OUT,))
        np.testing.assert_allclose(y[::5],u[i+np.asarray(STEPS)-1,0])
        im = np.zeros((2,96,128,3),np.uint8)
        self.assertEqual(encode(u[i],u[i],u[i-1],im).shape,(WIDTH,))
        u[i+2,5] += .01
        with self.assertRaises(ValueError):
            target(u,i)
        with self.assertRaises(ValueError):
            decision_frame(np.full((100,6),.48))

    def test_planner_draft_contract(self):
        import tempfile
        import json
        from phase10_routes_draft import build
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            build(folder)
            meta = json.loads((folder/"kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"] or meta["enable_tpu"])
            self.assertEqual(len(meta["kernel_sources"]),3)
            cells = json.loads((folder/meta["code_file"]).read_text())["cells"]
            self.assertTrue(cells[-2]["source"].startswith("# 학습 진행률"))
            self.assertIn("show_training(",cells[-1]["source"])


class Records(unittest.TestCase):
    def test_cost_requires_hard_constraints(self):
        from phase10_routes_report import terms
        self.assertIsNone(terms({"planned":0}))
        self.assertIsNone(terms({"planned":1,"landing":"lower_link"}))
        clear=dict(planned=1,landing="clear",clear_mm=15,frames=100,v=1,
                   path_m=.5,plan_ms=500,a=2,jerk=5,joint_rad=4)
        self.assertEqual(terms(clear)["clearance"],.25)
        self.assertEqual(terms(dict(clear,clear_mm=30))["clearance"],0)

    def test_cpu_archive(self):
        from phase10_routes_archive import audit,verify_tracks,read,OUT,FIG,digest
        import json
        card = OUT/"run.json"
        meta = json.loads(card.read_text())
        self.assertTrue(meta["private"] and not meta["gpu"])
        for name,sha in meta["hashes"].items():
            base = FIG if name.endswith(".zip") else OUT
            self.assertEqual(digest((base/name).read_bytes()),sha)
        rows = read(OUT/"trials.csv")
        self.assertEqual(meta["gate"],audit(rows))
        verify_tracks(rows)
        self.assertEqual(len(read(OUT/"methods.csv")),12)

    def test_measured_shape_and_landing_veto(self):
        from phase10_routes_archive import read, OUT
        rows = read(OUT/"paths.csv")
        self.assertEqual(len({(r["track"],r["method"]) for r in rows}), 24*12)
        clear = {r["track"] for r in rows if r["landing"]=="clear"}
        self.assertEqual(clear,{r["track"] for r in rows if r["method"]=="B" and r["landing"]=="clear"})
        self.assertEqual(len(clear),16)
        wall = read(OUT/"clearances.csv")
        self.assertEqual({r["track"] for r in wall if r["first"]=="clear"},clear)
        self.assertTrue(all(r["first_wrist_link"]=="camera_mount" for r in wall if r["first"]=="link"))
        self.assertTrue(all(r["counterfactual_contact"]=="0" for r in wall))
        self.assertEqual(sum(int(r["wrist_zeros"]) for r in wall),17)

    def test_gpu_draft(self):
        import json
        card = ROOT/"results/phase10-routes-v1/planner_gpu.json"
        meta = json.loads(card.read_text())
        self.assertEqual(meta["machine"],"NvidiaTeslaT4")
        self.assertTrue(meta["is_private"])
        self.assertEqual(meta["submission"],"--no-run")
        self.assertTrue(meta["cells"]>4)


class Handoff(unittest.TestCase):
    def result(self, original, fresh=True, grip=True):
        q = np.zeros(6)
        state = Obj(q=q,velocity=q,ctrl=q)
        now = Obj(q=q,velocity=q if fresh else q+.01, ctrl=q)
        pl = Obj(state=state,bin=fixture(),half=np.full(3,.014),yaw=.15)
        def forecast(*args,offset=None):
            return "clear" if offset is not None and offset.any() else "lower_link"
        base = Obj(forecast=forecast,fb=Obj(Robot=Obj(read=lambda t:now)),
                   ctl=Obj(monitor=lambda *args: not grip))
        class Prior:
            def transfer(self,t,p,result,seed,method,rec,planner):
                base.forecast(pl, [1])
                return pl, [2] if original=="ready" else None, original

        class Expanded(Routes,Prior):
            pass

        a = Expanded()
        a.guard,a.tape,a.c = Obj(),Obj(last_force=[.5,.5]),Obj(grasp="bilateral_candidate")
        a.plans,a.summary,a.jaw = [],{},0
        with patch.dict(sys.modules, {"phase09_payload_task":base,
                       "phase09_payload_motion":Obj(clear=None,forecast=forecast)}):
            out = a.transfer(None,None,None,1,"B",{},None)
        return out[1:],a

    def test_only_lower_link_with_same_start_and_hold(self):
        val, _ = self.result("ready")
        self.assertEqual(val,([2],"ready"))
        for why in ("stale","forecast_lower_rate","budget","obscured_or_moving"):
            val, a = self.result(why)
            self.assertEqual(val,(None,why))
            self.assertFalse(a.plans)
        for fresh,grip in ((False,True),(True,False)):
            val,_ = self.result("forecast_lower_link",fresh,grip)
            self.assertEqual(val,(None,"stale"))
        val,a = self.result("forecast_lower_link")
        self.assertEqual(val,([1],"ready"))
        self.assertAlmostEqual(np.linalg.norm(a.route_delta), .012)


if __name__=="__main__":
    unittest.main()
