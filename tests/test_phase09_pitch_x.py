"""9x. Geometry invariants and archived-data checks. No simulator or hardware drivers."""
import ast
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_pitch_xbounds import support, trusted, reliable, regular
from phase09_pitch_xcpu import OUT, PITCH, sources, read, load, check_disjoint, probes
from phase09_pitch_collect import check, audit_proof, digest
from phase09_pitch_evidence import support_check, draws


def destination(**kw):
    default=dict(name="square_bin",status="clear",coverage=1.,center=np.zeros(2),
                 outer=np.array([.205,.181]),height=.05,yaw=.1,uncertainty=.004)
    return SimpleNamespace(**(default|kw))


class Support(unittest.TestCase):
    def test_paired_scene_resampling(self):
        strata={str(n):[float(n)]*15 for n in range(8)}
        np.testing.assert_array_equal(draws(strata),[3.5,3.5])
        strata["0"].pop()
        with self.assertRaises(AssertionError):
            draws(strata)

    def test_nominal_safety_distance_is_not_subtracted_twice(self):
        rows=[dict(track="r",dest_yaw=0.,shape="square_bin",dest_x=.002,dest_y=0.,complete="0")]
        step=dict(stage="extent",refined="1",track="r",forecast="0",bin_x=0.,bin_y=0.,
                  old_x=.15,old_y=.15,new_x=.118,new_y=.11,sigma=.004)
        result,=support_check(rows,[step,step])
        self.assertAlmostEqual(result["new_residual_mm"],0.)
        result,=support_check(rows,[dict(step,new_x=.117)])
        self.assertAlmostEqual(result["new_residual_mm"],-1.)

    def test_private_output_manifest(self):
        for root,job,folder in [(PITCH,"review","pitch"),(OUT,"x-audit","fusion")]:
            for path in root.glob("*/run.json"):
                info=load(path)
                self.assertTrue(info["private"])
                self.assertFalse(info["gpu"])
                for name,expected in info["sha256"].items():
                    self.assertIn(name,info["remote"])
                    p=path.parent/name
                    if name=="replay.zip":
                        p=ROOT/"figures"/"phase09"/folder/path.parent.name/name
                    self.assertEqual(digest(p),expected,p)
            if (root/job/"run.json").exists():
                audit_proof(root,root/job)

    def test_multibody_dispatch_never_enabled(self):
        seen=set()
        for job in ("x-shapes","x-multi"):
            if not (OUT/job/"run.json").exists():
                continue
            rows=read(OUT/job/"planning.csv")
            self.assertTrue(all(r["issued"]=="0" for r in rows))
            self.assertEqual(len({(r["scene"],r["method"]) for r in rows}),1320)
            scenes={r["scene"] for r in rows}
            self.assertEqual(len(scenes),110)
            self.assertFalse(seen.intersection(scenes))
            seen.update(scenes)

    def test_both_registered_boundaries_and_uncertainty(self):
        for name in ("round_bin","square_bin"):
            b=destination(name=name)
            self.assertTrue(trusted(b))
            axes,limits=support(b)
            for theta in np.linspace(-.12,.12,121):
                s,c=np.sin(theta),np.cos(theta)
                rect=np.array([[.104,.091],[.104,-.091],[-.104,.091],[-.104,-.091]])@np.array([[c,s],[-s,c]])
                lower=np.maximum(.105,(rect@axes).max(axis=0))
                self.assertTrue(np.all(limits+1.e-12>=lower+b.uncertainty+.004))

    def test_vetoes(self):
        for kw in (dict(name="cup"),dict(coverage=.91),dict(center=[0,np.nan]),dict(uncertainty=.03),
                   dict(height=.01),dict(status="occupied"),dict(outer=[.28,.18])):
            self.assertFalse(trusted(destination(**kw)))
        self.assertTrue(reliable(.028,[0,0],.028,[.003,0]))
        for width,pos,known in [(.014,.002,True),(.028,.005,True),(.028,0,False),(.028,np.nan,True)]:
            self.assertFalse(reliable(width,[0,0],.028,[pos,0],known))

    def test_unseen_side_not_certified(self):
        obj=SimpleNamespace(position=[0,0],history=[],radius=.064,confidence=.88,visible=False)
        p=regular(obj,np.array([[.003,.003,.01]]),np.empty((0,3)),.02)
        self.assertFalse(p["complete"])
        self.assertGreaterEqual(p["adaptive"],obj.radius)

    def test_separate_dispatch(self):
        for part in ("xbounds","xcontrol"):
            tree=ast.parse((ROOT/"research"/f"phase09_pitch_{part}.py").read_text())
            for n in ast.walk(tree):
                if isinstance(n,ast.ImportFrom):
                    self.assertNotIn(n.module,("phase09_gates_graph","phase09_pitch_xstudy","phase09_pitch_sensing"))
                if isinstance(n,ast.Attribute):
                    self.assertNotIn(n.attr,("seed_id","truth","oracle","detection_truth","geoms"))
        self.assertEqual(len(probes()),9)
        check_disjoint(probes(),load(PITCH/"freeze.json"))

    def test_frozen(self):
        for name in ("shadow","development","freeze"):
            path=OUT/(name+".json")
            if not path.exists():
                continue
            spec=load(path)
            self.assertEqual(spec["sources"],sources())
            if name=="shadow":
                self.assertFalse(spec["permit_dispatch"])
                self.assertEqual(len(set(map(tuple,spec["scenes"]))),110)
            if name=="freeze":
                all_rows=[s for job in spec["jobs"].values() for s in job]
                check_disjoint(all_rows,load(PITCH/"freeze.json"))
                check_disjoint(all_rows,load(OUT/"development.json"))
                self.assertEqual(Counter((r["group"],r["seed"]%2) for r in all_rows),
                                 {(g,k):15 for g in ("narrow","cube","bin","both") for k in range(2)})
                self.assertTrue(all(spec["eligibility"][k]["pass"] for k in spec["labels"]))
            for job in spec.get("jobs",{}):
                folder=OUT/job
                if (folder/"run.json").exists():
                    check(read(folder/"trials.csv"),read(folder/"receipts.csv"),
                          set(load(folder/"run.json")["remote"]),job)


if __name__=="__main__":
    unittest.main()
