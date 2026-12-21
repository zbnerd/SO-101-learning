"""9y-b/g. Pure geometry and dispatch boundaries, no simulator or Kaggle fixtures."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
import phase09_pitch_yblind as blind


class Envelope(unittest.TestCase):
    def test_teacher_box_and_cylinder_support(self):
        size = np.array([.12, .04, .01])
        np.testing.assert_allclose(blind.projected_extent(np.eye(3), size, np.eye(2), "box"), size[:2])
        np.testing.assert_allclose(blind.projected_extent(np.eye(3), size, np.eye(2), "cylinder"), .12)
        tilted = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
        np.testing.assert_allclose(blind.projected_extent(tilted, size, np.eye(2), "cylinder"), [.04, .12])
        with self.assertRaises(ValueError):
            blind.projected_extent(np.eye(3), size, np.eye(2), "other")

    def test_projection_matches_upright_box(self):
        pos = np.array([[.113, 0., .04], [.23, 0., .08]])
        box = np.array([[.002, 0., 0., .01, .01, .01]]*2)
        axes = np.array([[1., 0., -1., 0.], [0., 1., 0., -1.]])
        a, c, n = blind.margins(pos, np.array([np.eye(3)]*2), box, axes, np.full(4, .1))
        np.testing.assert_allclose(a, [.005, .122])
        np.testing.assert_allclose(c, [.152-np.hypot(.125, .01), .041])
        np.testing.assert_allclose(n, a)

    def test_oriented_support_keeps_arm_box_and_bin_bounds(self):
        r = 2**-.5
        rot = np.array([[[r, -r, 0.], [r, r, 0.], [0., 0., 1.]]])
        a, _, n = blind.margins(np.array([[.12*r, .12*r, .04]]), rot,
                                np.array([[0., 0., 0., .01, .04, .01]]),
                                np.array([[r], [r]]), np.array([.10]))
        self.assertAlmostEqual(a.item(), -.02)
        self.assertAlmostEqual(n.item(), .01)
        self.assertLessEqual(a.item(), .008)
        self.assertGreater(n.item(), .008)

    def test_initial_vs_sweep_and_empty_contact(self):
        # This is an instrument interface stub. No simulated movement.
        class Module:
            def mj_step(self, m, d):
                d.qpos[0] += .01

            def mj_forward(self, m, d):
                pass

        model = SimpleNamespace(body=lambda i: SimpleNamespace(id=0, name="shoulder"),
                                geom_bodyid=np.array([1]),
                                geom_aabb=np.array([[0., 0., 0., .01, .01, .01]]),
                                opt=SimpleNamespace(timestep=1/600))
        data = SimpleNamespace(qpos=np.zeros(6), ncon=1, geom_xpos=np.array([[.08, 0., .04]]),
                               geom_xmat=np.eye(3)[None], warning=SimpleNamespace(number=np.zeros(1)))
        idx = np.arange(6)
        p = SimpleNamespace(empty=(Module(), model, data, None, (idx, idx, -np.ones(6), np.ones(6))))
        fb = SimpleNamespace(old=SimpleNamespace(robot_ids=lambda m: np.array([0])))
        for gate, n in (("blind_zone", 0), ("blind_sweep", 2)):
            def preview(detached, state, commands, row, packet):
                mj, m, d, *_ = detached.empty
                d.qpos = d.qpos.copy()
                mj.mj_forward(m, d)
                for _ in range(n):
                    mj.mj_step(m, d)
                return gate
            motion = SimpleNamespace(preview=preview, fb=fb, Stop=ValueError)
            row = {}
            pose, _ = blind._evaluate(p, motion, None, None, None, (np.eye(2), np.array([.1, .1])), row)
            self.assertEqual(row["gate"], gate)
            self.assertEqual(row["eligible"], 0)
            self.assertEqual(row["checks_600"], n)
            self.assertEqual(row["cause"], "empty_contact|bin")
            self.assertAlmostEqual(pose[0], .01 if n else 0.)
            self.assertEqual(data.qpos[0], 0.)


class View(unittest.TestCase):
    def test_camera_sign_foreground_and_frustum(self):
        cam = SimpleNamespace(origin=np.array([0., 0., 1.]), rotation=np.eye(3), fovy=90.)
        ref = np.full((5, 5), 2.)
        ref[1, 3] = .5
        xyz = np.array([[.4, .4, 0.], [.4, -.4, 0.], [0., 0., 2.], [3., 0., 0.], [0., 0., 1.]])
        np.testing.assert_array_equal(blind.visibility(cam, ref, xyz), [False, True, False, False, False])

    def test_new_cells_and_lost_cells_not_equivalent(self):
        a, b = np.array([1, 0, 0, 1], bool), np.array([0, 1, 1, 1], bool)
        target = np.array([1, 1, 0, 0], bool)
        obs = blind.coverage(a, b, target, ~target, 1., 2.)
        self.assertEqual((obs["added"], obs["lost"]), (2, 1))
        self.assertEqual(obs["score"], .25)

    def test_veto_overrides_gain_and_truth(self):
        rows = [dict(kind=k, score=s, eligible=ok, actual_mm=truth)
                for k, s, ok, truth in (("arm", 4, 0, 100), ("arm", .2, 1, 20), ("virtual", .4, 1, 30),
                                        ("arm", .3, 1, 18), ("arm", .3, 1, 52), ("home", 1, 1, 13))]
        blind.nominate(rows)
        self.assertEqual([x["proposed"] for x in rows], [0, 0, 1, 1, 0, 0])
        for row in rows:
            row["score"] = 0.
        blind.nominate(rows)
        self.assertFalse(any(x["proposed"] for x in rows))

    def test_no_dispatch_and_posthoc_teacher(self):
        code = Path(blind.__file__).read_text()
        tree = ast.parse(code)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        for call in calls:
            self.assertNotIn(ast.unparse(call.func), ("motion.turn", "t.mj.mj_step", "a.authorize"))
        self.assertLess(code.index("    nominate(rows)"), code.index("    _teacher(t, r,"))


if __name__ == "__main__":
    unittest.main()
