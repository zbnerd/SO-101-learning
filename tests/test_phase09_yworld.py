"""9y sensor boundary and eligibility. No MuJoCo steps or training."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
from phase09_pitch_yworld import Scene, need, view_score
import phase09_pitch_ycpu as allocation


def obj(role="block", oid=0, **values):
    params=dict(object_id=oid,class_name=role,status="visible",confidence=.88,streak=3,
                position=[.18,.16,.014],orientation=.03,dimensions=[.028]*3,uncertainty_mm=2.,
                confirmed=True,bbox=[17,15,22,20])
    return SimpleNamespace(**(params | values))


def objects(**values):
    return [obj(**values),obj("square_bin",1,position=[.15,-.16,.024],dimensions=[.208,.182,.048])]


class TestScene(unittest.TestCase):
    def test_evidence(self):
        s=Scene()
        self.assertTrue(s.update(objects(),"square_bin",0.))
        self.assertFalse(s.ready(.033,2))
        self.assertTrue(s.update(objects(),"square_bin",.033))
        self.assertTrue(s.ready(.1,2))
        np.testing.assert_allclose(s.tracks["block"]["covariance_proxy"],np.eye(3)*.002**2)
        self.assertEqual(s.tracks["block"]["risk"],"path_check_required")
        self.assertIsNone(s.tracks["block"]["occlusion_fraction"])

    def test_veto_persists(self):
        for evidence in (objects(oid=5),objects(position=[.196,.165,.014]),objects(confirmed=False),
                         objects(streak=2),objects(uncertainty_mm=None),objects(status="occluded"),
                         objects(status="uncertain"),objects(confidence=.74),objects(dimensions=[0]*3),
                         objects()+[obj("block",3)],objects()+[obj("unknown",3)],objects()[:1],
                         [obj("block"),obj("round_bin",1)],[],objects(position=[np.nan]*3)):
            with self.subTest(evidence=evidence):
                s=Scene()
                s.update(objects(),"square_bin",0.)
                self.assertFalse(s.update(evidence,"square_bin",.033))
                self.assertFalse(s.update(objects(),"square_bin",.067))
                self.assertFalse(s.ready(.067,2))

    def test_expired_or_out_of_order(self):
        for delta in (-.001,.201,np.nan):
            s=Scene()
            self.assertTrue(s.update(objects(),"square_bin",1.))
            self.assertFalse(s.ready(1.+delta,1))
            self.assertFalse(s.update(objects(),"square_bin",1.+delta))

    def test_one_pixel_still_blocks(self):
        s=Scene()
        self.assertFalse(s.update(objects(),"square_bin",0.,orphan=1))
        self.assertIn("unknown_occupancy",s.report()["unknown"])
        self.assertFalse(s.ready(0.,1))

    def test_camera_local_id(self):
        s=Scene()
        s.update(objects(),"square_bin",0.,camera="left")
        self.assertTrue(s.update(objects(oid=4),"square_bin",.01,camera="right"))
        self.assertFalse(s.update(objects(oid=0),"square_bin",.02,camera="right"))

    def test_request_routes(self):
        self.assertEqual(need("blind_zone"),"bin_rim_and_floor")
        self.assertEqual(need("target_scene"),"target_identity")
        self.assertEqual(need("tamp_unverified"),"swept_volume")
        self.assertIsNone(need("collision"))
        self.assertIsNone(view_score(1,500,4,0,False))
        self.assertIsNone(view_score(float("nan"),500,4,0,True))
        self.assertGreater(view_score(.95,500,4,.2,True),view_score(.8,200,8,1,True))

    def test_sensor_boundary(self):
        for name in ("ycontrol","yworld"):
            text=(ROOT/f"research/phase09_pitch_{name}.py").read_text()
            attrs={n.attr for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Attribute)}
            self.assertFalse(attrs.intersection({"xpos","body","teacher","geom_xpos","geoms","label","qpos"}))
        self.assertFalse(any("ydetect" in s or "yblind" in s for s in allocation.CORE))

    def test_placement_confirmation_is_inherited(self):
        # The complete FSM calls self.confirm() with no arguments after placing.
        class Fusion:
            def confirm(self):
                return "placement"
        node=next(n for n in ast.parse((allocation.R/"phase09_pitch_ycontrol.py").read_text()).body
                  if isinstance(n,ast.ClassDef) and n.name=="Observer")
        env={"Fusion":Fusion}
        exec(compile(ast.Module(body=[node],type_ignores=[]),"Observer","exec"),env)
        self.assertEqual(env["Observer"]().confirm(),"placement")
        self.assertIs(env["Observer"].confirm,Fusion.confirm)
        self.assertTrue(hasattr(env["Observer"],"confirm_auxiliary_views"))

    def test_diagnostic_split(self):
        spec=allocation.load(allocation.allocate("y-probe"))
        self.assertFalse(spec["dispatch"])
        self.assertEqual(len(spec["blind"]),57)
        self.assertEqual(len(spec["detect"]),129)
        self.assertEqual(len(spec["validation"]),8)
        allocation.verify_disjoint(allocation.unique(spec["detect"]+spec["blind"]))
        self.assertEqual(spec["sources"],allocation.probe_sources())


if __name__=="__main__":
    unittest.main()
