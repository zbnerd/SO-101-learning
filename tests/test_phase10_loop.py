"""No model or physical execution. Check the geometry seam and versioned Kaggle outputs."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research"))
from phase10_loop_sensor import destination, propose
from phase10_loop_cpu import OUT, FINAL, DEV, JOBS, digest, load, read, sources
from phase10_loop_collect import observations


class Segmentation(unittest.TestCase):
    def setUp(self):
        self.component = lambda f: [f]
        self.api = SimpleNamespace(components=self.component)
        self.bins = SimpleNamespace(cam=SimpleNamespace(policy=SimpleNamespace(ins=self.api)),
                                    consistent=lambda u,v: u.name == v.name)
        self.mask = np.zeros((96,128), bool)
        self.mask[30:60,30:60] = True
        self.region = SimpleNamespace(name="round_bin", center=np.zeros(2))

    def test_mask_never_fills_unseen_floor(self):
        raw = np.ones((192,256), bool)
        raw[74,74] = False
        rim = propose(raw, self.mask)
        self.assertTrue(rim[72,72])
        self.assertFalse(rim[74,74] or rim[0,0])
        self.assertFalse(raw[74,74])

    def test_independent_proposal_and_no_fallback(self):
        calls = []
        def fit(packet, width):
            calls.append(self.api.components is self.component)
            return (None, "uncertain") if calls[-1] else (self.region, "clear")
        result = destination(self.bins, fit, None, self.mask, 1, .032)
        self.assertIs(result[0], self.region)
        self.assertEqual(calls, [False,True])
        self.assertIs(self.api.components, self.component)
        for n in (0,2):
            answer = destination(self.bins, lambda *a:(self.region,"clear"), None, self.mask, n, .032)
            self.assertIsNone(answer[0])

    def test_full_scene_veto(self):
        for reason in ("occupied","ambiguous","occluded","blocked_view","unobserved"):
            def fit(*a):
                return self.region, reason if self.api.components is self.component else "clear"
            self.assertEqual(destination(self.bins,fit,None,self.mask,1,.032)[:2], (None,reason))

    def test_no_cross_call_leak(self):
        def broken(*args):
            raise RuntimeError("depth")
        with self.assertRaises(RuntimeError):
            destination(self.bins,broken,None,self.mask,1,.032)
        self.assertIs(self.api.components,self.component)


if __name__ == "__main__":
    unittest.main()
