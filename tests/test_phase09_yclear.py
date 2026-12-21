"""Independent numerical bounds on analytic minimal distances. No simulator."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_pitch_yclear import interval,projection


class TestConvexDistance(unittest.TestCase):
    def test_boxes(self):
        def cube(v):
            return np.sign(v)*.01
        for distance in (0.,.01,.02,.028,.05):
            offset=np.array([distance,.008,0])
            lo,hi,_=interval(cube,lambda v:cube(v)+offset,[0,0,1])
            actual=max(0,distance-.02)
            self.assertLessEqual(lo,actual+1e-10)
            self.assertGreaterEqual(hi,actual-1e-10)
            self.assertLess(hi-lo,1e-7)

    def test_round(self):
        def ball(v):
            return v*.025
        for d in (0.,.02,.058,.15):
            lo,hi,_=interval(ball,lambda v:ball(v)+[d,0,0],[.7,-.01,.5])
            self.assertAlmostEqual(hi,max(d-.05,0),6)
            self.assertLessEqual(lo,hi+1e-9)

    def test_degenerate(self):
        p,_=projection([[0,0,.2],[0,0,.2],[0,0,.5]])
        self.assertAlmostEqual(p[-1],.2)


class TestClearanceAudit(unittest.TestCase):
    def test_raw_zero_does_not_decide_contact(self):
        from phase09_pitch_ybounds import join, counts
        original=dict(scene="s",seed="1",prior_mm="0",candidate="yaw")
        checked=dict(**original,dispatch="0",raw_mm="0",minimum_mm="9",upper_mm="9.00001",
                     contact_mm="",status="above_margin",link="shoulder",gap_mm="6",obb_mm="10",teacher_obb_mm="")
        join([original],[checked])
        self.assertEqual(counts([checked])["zero"],{"above_margin":1})
        for changes in (dict(dispatch="1"),dict(status="penetration"),dict(minimum_mm="nan"),
                        dict(contact_mm="-1"),dict(candidate="elbow"),dict(raw_mm="5")):
            with self.assertRaises(ValueError):
                join([original],[{**checked,**changes}])
        with self.assertRaises(ValueError):
            join([original],[])
