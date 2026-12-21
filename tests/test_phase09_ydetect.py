"""가상 배열과 CSV만 사용해 추적, 점수, 독립 진단 경계를 검사한다."""
import ast
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import phase09_pitch_ydetect as det
from phase09_pitch_yap import aggregate, tables


def item(x, identity=0, confidence=.95):
    return SimpleNamespace(class_name="block", position=np.array([x, 0., .014]), object_id=identity,
                           confidence=confidence, uncertainty_mm=2., streak=3, confirmed=True)


class Tracking(unittest.TestCase):
    def test_unauthorized_old_estimate(self):
        for frame in ([], [item(.1), item(.1, 1)]):
            pts, meta = det.track([[item(.1)], [item(.1)], frame], np.ones(3))
            self.assertFalse(meta["confirmed"])
            self.assertTrue(all(v is None for v in pts.values()))

    def test_identity_jump_or_motion_discards_prefix(self):
        for x in (item(.102, 1), item(.13)):
            pts, meta = det.track([[item(.10)], [item(.10)], [x]], None)
            self.assertEqual(meta["tail"], 1)
            self.assertFalse(meta["confirmed"])
            np.testing.assert_allclose(pts["bayes"], x.position)
            self.assertIsNone(pts["multiview"])

    def test_strict_window_and_filters(self):
        pts, meta = det.track([[item(.100)], [item(.100)], [item(.109, confidence=.5)]], None)
        self.assertEqual(meta["confirmed"], 1)
        self.assertAlmostEqual(pts["bayes"][0], .103)
        self.assertLess(pts["confidence"][0], pts["bayes"][0])
        self.assertAlmostEqual(pts["ema"][0], .1045)
        _, meta = det.track([[item(.1)]]*5, None)
        self.assertEqual(meta["confirmed"], 0)

    def test_unknown_mask_has_no_oracle_id(self):
        truth = {"block":(np.array([1,0], bool), None, 0), "bin":(np.array([0,1], bool), None, 0)}
        self.assertEqual(det.assign(np.array([1,0], bool), truth), "block")
        self.assertIsNone(det.assign(np.ones(2, bool), truth))
        self.assertIsNone(det.assign(np.zeros(2, bool), truth))


class Metrics(unittest.TestCase):
    def test_missed_bin_and_wrong_object_in_denominator(self):
        gt = [dict(name="block", cls=1, box=[1,1,5,5]), dict(name="round_bin", cls=8, box=[6,6,8,8])]
        pred = [[1,1,5,5,.99,1], [6,6,8,8,.85,9]]
        r = dict(gt=json.dumps(gt), pred=json.dumps(pred), available="1", cutoff=".75", count="2",
                 cube_size_mm="3", cube_yaw_deg="10", ms="12", cube_occ="0", bin_occ=".3",
                 cube_hit="1", bin_hit="0", cube_mask_iou="1", bin_mask_iou="0",
                 cube_error_mm="1", bin_error_mm="")
        report = aggregate([r])
        self.assertEqual((report["tp"], report["fp"], report["fn"]), (1,1,1))
        self.assertEqual(report["map50_95"], .5)
        self.assertEqual(report["bin_heavy_hit_rate"], 0.)
        self.assertIsNone(report["bin_xyz_rmse_mm"])
        json.dumps(report, allow_nan=False)

    def test_unavailable_not_a_miss(self):
        self.assertEqual(aggregate([dict(available=0, missing="weights")]),
                         dict(available=0, reason="weights"))

    def test_table_rejects_missing_method(self):
        with TemporaryDirectory() as root:
            with (Path(root)/"detect.csv").open("w") as f:
                csv.writer(f).writerows([["seed","scene","method","dispatch"], [1,"a","A",0]])
            with self.assertRaises(ValueError):
                tables(Path(root))

    def test_no_motor_path_and_truth_after_inference(self):
        tree = ast.parse(Path(det.__file__).read_text())
        calls = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)]
        self.assertTrue(set(calls).isdisjoint({"mj_step", "step", "dispatch", "train", "execute"}))
        source = Path(det.__file__).read_text().split("def probe(")[1]
        self.assertLess(source.index("detectors("), source.index("= frame_truth("))
        self.assertLess(source.index("= frame_truth("), source.index("= oracle_rows("))
