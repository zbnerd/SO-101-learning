"""Read-only 9o contract and archive checks. No local generation of physical trials."""

from collections import Counter
from hashlib import sha256
import json
from importlib.util import find_spec
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
from phase09_fleet_protocol import jobs, rank, OBJECTS, HISTORICAL
from phase09_fleet_report import (
    OUT,
    FIG,
    read,
    ok,
    wilson,
    fingerprint,
    stage_counts,
    pairing,
)
from phase09_fleet_viewer import Viewer, read as clips
from phase09_randomized import RESERVED, archived


class Protocol(unittest.TestCase):
    def test_schedule(self):
        dev = list(jobs("dev"))
        shape = list(jobs("shape"))
        test = list(jobs("test"))
        self.assertEqual((len(dev), len(shape), len(test)), (240, 30, 745))
        self.assertTrue(set(shape) < set(dev))
        self.assertEqual(len({s for g, n, s in dev + test}), 985)
        self.assertTrue({s for g, n, s in dev + test}.isdisjoint(RESERVED))
        self.assertEqual(
            Counter((n, s % 2) for g, n, s in test if g == "solo"),
            {(n, b): 15 for n in OBJECTS for b in (0, 1)},
        )
        self.assertEqual({s for g, n, s in test if g == "legacy"}, set(HISTORICAL))
        self.assertEqual(
            Counter(g for g, n, s in test),
            dict(
                solo=510,
                multiple=120,
                duplicate=30,
                absent=30,
                by_id=30,
                mixed=10,
                twin=10,
                legacy=5,
            ),
        )
        with self.assertRaises(ValueError):
            list(jobs("new"))

    def test_order_with_completed_and_unseen_targets(self):
        def track(i, x):
            return SimpleNamespace(
                role="non_target",
                object_id=i,
                status="visible",
                confirmed=True,
                streak=3,
                position=np.array([x, 0.0, 0.02]),
                confidence=0.8 + i * 0.01,
                uncertainty_mm=0.5,
            )

        objs = [track(i, 0.1 * i) for i in range(1, 6)]
        objs[3].status = "occluded"
        objs[4].role = "destination"
        start = np.zeros(2)
        b = np.array([0.18, -0.22])
        proposals = rank(objs, start, b, 3, finished={1})
        self.assertEqual(proposals["closest"], 2)
        self.assertEqual(proposals["requested_id"], 3)
        self.assertEqual(proposals["confident"], 3)
        self.assertTrue(set(proposals.values()) <= {2, 3})
        self.assertFalse(rank(objs, start, b, 3, finished={1, 2}))

    def test_rate_and_failures_kept(self):
        self.assertEqual(wilson(0, 0), (None, None, None))
        self.assertGreater(wilson(0, 30)[2], 0.1)
        self.assertLess(wilson(30, 30)[1], 0.9)
        with self.assertRaises(ValueError):
            wilson(1, 0)
        rows = [dict(selected=1, plan=1), dict(selected=0, plan=0)]
        stats = {r["stage"]: r for r in stage_counts(rows)}
        self.assertAlmostEqual(stats["plan"]["conditional"], 1.0)
        self.assertAlmostEqual(stats["plan"]["p"], 0.5)

    def test_development_gate(self):
        dev = read(OUT / "dev_trials.csv")
        shape = read(OUT / "shape_trials.csv")
        self.assertEqual(
            {int(r["seed"]) for r in dev if ok(r, "collision")}, {3200301, 3200308}
        )
        for name in OBJECTS[:3]:
            rows = [r for r in shape if r["name"] == name]
            self.assertEqual(len(rows), 10)
            self.assertTrue(any(ok(r, "strict_complete") for r in rows))
            self.assertFalse(
                any(
                    ok(r, k)
                    for r in rows
                    for k in ("collision", "unexpected", "wrong", "drop", "lost")
                )
            )
        pairs = pairing(dev, shape)
        self.assertEqual(
            [sum(x["change"] for x in pairs if x["name"] == n) for n in OBJECTS[:3]],
            [0, 6, 6],
        )


@unittest.skipUnless(find_spec("cv2"), "OpenCV optional outside the camera notebook")
class Geometry(unittest.TestCase):
    def test_profiles_and_axis_period(self):
        from phase09_fleet_policy import goal_for

        # Synthetic unit fixtures only, no simulated episode.
        def obs(name):
            xy = np.array(
                [
                    (x, y)
                    for x in np.linspace(-0.011, 0.011, 6)
                    for y in np.linspace(-0.022, 0.022, 8)
                ]
            )
            return SimpleNamespace(
                item=SimpleNamespace(class_name=name, top=[0.0, 0.0, 0.032]),
                xyz=np.c_[xy, np.full(len(xy), 0.032)],
                pixel_pitch=0.001,
            )

        short = SimpleNamespace(yaw=0.0, key=0)
        long = SimpleNamespace(yaw=np.pi / 2, key=0)
        target = goal_for(obs("brick"), short)
        self.assertAlmostEqual(target.width, 0.023)
        self.assertAlmostEqual(target.yaw, 0.0)
        self.assertIsNone(goal_for(obs("brick"), long))
        self.assertIsNone(goal_for(obs("yellow_tube"), short))
        self.assertIsNone(goal_for(obs("cup"), short))
        self.assertIsNone(goal_for(obs("can"), long))

    def test_second_increment_is_advisory(self):
        from phase09_fsm_repeat import incremental

        b = np.full(30, 0.255)
        self.assertTrue(incremental(b, 2 * b, True, True, True))
        self.assertFalse(incremental(b, 2 * b, False, True, True))
        self.assertFalse(incremental(b, 2 * b, True, False, True))
        self.assertFalse(incremental(b, 2 * b, True, True, False))
        self.assertFalse(
            incremental(b, b + np.linspace(0, 0.255, 30), True, True, True)
        )

    def test_wrong_pose_after_track_loss(self):
        from phase09_scene_view import Tracker, choose

        def point(x):
            return SimpleNamespace(
                position=np.array([x, 0.22, 0.014]),
                class_name="block",
                class_id=1,
                streak=1,
                status="visible",
                role="non_target",
                confirmed=True,
            )

        tracker = Tracker()
        for _ in range(3):
            pair = tracker.update([point(0.18), point(0.29)])
        self.assertEqual(choose(pair, "block")[1], "need_id")
        first = pair[0].object_id
        self.assertEqual(choose(pair, "block", first)[1], "allow")
        tracker.update([point(0.29)])
        replaced = tracker.update([point(0.18), point(0.29)])
        self.assertNotEqual(replaced[0].object_id, first)
        self.assertEqual(choose(replaced, "block", first)[1], "not_observed")


class Output(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = json.loads((OUT / "summary.json").read_text())
        cls.rows = read(OUT / "test_trials.csv")
        cls.lookup = {
            int(r["seed"]): r
            for split in ("dev", "shape", "test")
            for r in read(OUT / f"{split}_trials.csv")
        }

    def test_versions(self):
        for version, run in enumerate(self.files["runs"], 1):
            self.assertEqual(run["version"], version)
            self.assertTrue(run["private"] and not run["gpu"] and not run["internet"])
            for name, digest in run["files"].items():
                self.assertEqual(fingerprint(OUT / (run["split"] + "_" + name)), digest)
            if version == 3:
                for name, digest in run["sources"].items():
                    self.assertEqual(fingerprint(ROOT / "research" / name), digest)
        self.assertEqual(len(self.rows), 745)
        self.assertEqual(len({r["scene"] for r in self.rows}), len(self.rows))
        self.assertEqual(
            {(r["mode"], r["name"], int(r["seed"])) for r in self.rows},
            set(jobs("test")),
        )
        self.assertTrue(
            {r["scene"] for r in self.rows}.isdisjoint(
                {r["scene"] for r in read(OUT / "dev_trials.csv")}
            )
        )

    def test_boundaries(self):
        for r in self.rows:
            if r["mode"] in ("legacy", "multiple", "by_id", "duplicate", "absent"):
                self.assertEqual(ok(r, "steps"), 0)
            if r["name"] not in OBJECTS[:3]:
                self.assertFalse(
                    ok(r, "down") or ok(r, "admitted") or ok(r, "complete")
                )
            self.assertLessEqual(int(r["steps"]), 18000)
            if ok(r, "complete"):
                self.assertTrue(
                    all(
                        ok(r, k)
                        for k in (
                            "verified",
                            "home",
                            "withdraw",
                            "seated",
                            "stable60",
                            "physical",
                            "hold",
                            "lift",
                            "opened",
                        )
                    )
                )
                self.assertFalse(
                    any(
                        ok(r, k)
                        for k in ("wrong", "unexpected", "collision", "drop", "lost")
                    )
                )
                self.assertLessEqual(float(r["rest_error"]), 0.01)
                self.assertLessEqual(float(r["rest_speed"]), 0.02)
                self.assertGreaterEqual(float(r["hold_min_mm"]), 45.0)
                self.assertLessEqual(float(r["slip_max"]), 2.0)
                self.assertLessEqual(float(r["turn_max"]), 5.0)
            self.assertEqual(
                ok(r, "strict_complete"), ok(r, "strict") * ok(r, "complete")
            )

    def test_independent_stage_counts(self):
        solo = [
            r for r in self.rows if r["mode"] == "solo" and r["name"] in OBJECTS[:3]
        ]
        for key, counts in {
            "selected": [30, 30, 30],
            "hold": [24, 21, 25],
            "opened": [24, 21, 25],
            "seated": [24, 5, 25],
            "complete": [21, 5, 25],
            "strict_complete": [16, 5, 25],
        }.items():
            self.assertEqual(
                [sum(ok(r, key) for r in solo if r["name"] == n) for n in OBJECTS[:3]],
                counts,
            )
        guards = [r for r in self.rows if r["mode"] in ("absent", "duplicate")]
        self.assertEqual(len(guards), 60)
        self.assertFalse(any(ok(r, "selected") or ok(r, "steps") for r in guards))

    def test_diagnostics_reproduce_prior_failures(self):
        meta = json.loads((OUT / "diagnostic.json").read_text())
        self.assertEqual(meta["version"], 4)
        self.assertTrue(meta["private"] and not (meta["gpu"] or meta["internet"]))
        for name, digest in meta["sources"].items():
            self.assertEqual(fingerprint(ROOT / "research" / name), digest)
        for name, digest in meta["files"].items():
            self.assertEqual(fingerprint(OUT / name), digest)
        checks = read(OUT / "clearance.csv")
        self.assertEqual({int(r["seed"]) for r in checks}, set(range(3200100, 3200110)))
        for r in [*checks, *read(OUT / "counterpart.csv")]:
            previous = self.lookup[int(r["seed"])]
            for key in ("scene", "steps", "reason", "complete", "opened", "withdraw"):
                self.assertEqual(r[key], previous[key])
            if ok(r, "opened"):
                self.assertAlmostEqual(
                    float(r["measured_mm"]), float(previous["pred_body"])
                )
                self.assertGreater(float(r["corrected_mm"]), float(r["margin_mm"]))
        self.assertIn("box", meta["excluded_from_verdict"])
        (contact,) = read(OUT / "offending_contact.csv")
        self.assertEqual(contact["seed"], "3203105")
        self.assertEqual(
            {contact["a_geom"], contact["b_geom"]}, {"right_pad", "block_shape"}
        )
        self.assertGreater(float(contact["force_n"]), 0.0)
        self.assertEqual(clips()[3203105]["reason"], "lower_collision")

    def test_two_object_guard(self):
        tests = [r for r in self.rows if r["mode"] in ("mixed", "twin")]
        self.assertEqual(len(tests), 20)
        for row in tests:
            self.assertEqual(ok(row, "assigned"), 2)
            self.assertEqual(ok(row, "episode_complete"), 0)
            self.assertEqual(ok(row, "second_dispatch"), 0)
            if ok(row, "first_ok"):
                self.assertLessEqual(float(row["other_mm"]), 2.0)
                self.assertGreater(float(row["retained_n"]), 0.17)
                self.assertEqual(ok(row, "next_carry_allowed"), 0)
                self.assertEqual(ok(row, "advice_known"), 1)
                self.assertFalse(
                    any(
                        ok(row, "advice_" + x)
                        for x in ("unknown", "hidden", "missing", "drift", "moved")
                    )
                )

    def test_legacy_coordinates_and_rotations(self):
        replay = clips()
        for seed in HISTORICAL:
            old = archived(seed, cube_only=False)
            record = replay[seed]
            self.assertEqual(len(record["time"]), 1)
            self.assertEqual(len(record["names"]), 5)
            for name, x, y, angle in (*old.items, ("round_bin", *old.bin_pose)):
                index = list(record["names"]).index(name)
                pose = record["xyz"][0, index]
                np.testing.assert_allclose(pose[:2], [x, y], atol=1.0e-9)
                np.testing.assert_allclose(
                    pose[3:], [np.cos(angle / 2), 0, 0, np.sin(angle / 2)], atol=1.0e-9
                )

    def test_no_static_inference_credit(self):
        assigned = [
            r
            for r in read(OUT / "instances.csv")
            if r["mode"] == "multiple" and r["truth"] != "-"
        ]
        self.assertEqual(
            Counter(r["truth"] for r in assigned), {k: 120 for k in OBJECTS[:4]}
        )
        for r in read(OUT / "stages.csv"):
            self.assertLessEqual(int(r["k"]), int(r["n"]))
            if int(r["opportunities"]) == 0:
                self.assertEqual(r["conditional"], "")

    def test_native_replay(self):
        tracks = clips()
        self.assertEqual(fingerprint(FIG / "replay.zip"), self.files["replay_sha256"])
        self.assertEqual(len(tracks), self.files["clips"])
        self.assertTrue(set(HISTORICAL) < set(tracks))
        v = Viewer(tracks)
        self.assertTrue(v.paused and v.index == 0 and int(v.data["success"]))
        for seed, t in tracks.items():
            row = self.lookup[seed]
            self.assertEqual(
                sha256(t["xyz"][0].astype("<f8").tobytes()).hexdigest(), row["scene"]
            )
            self.assertEqual(str(t["reason"]), row["reason"])
            self.assertEqual(int(t["success"]), ok(row, "complete"))
            self.assertAlmostEqual(t["time"][-1], float(row["duration"]))
            v.select(seed)
            v.key("X")
            self.assertEqual(v.index, len(t["time"]) - 1)
            v.key("R")
            self.assertEqual(v.index, 0)
        v.key("Q")
        self.assertIn(str(v.data["mode"]), ("mixed", "twin"))
        v.key("M")
        self.assertGreater(len(v.data["names"]), 2)


if __name__ == "__main__":
    unittest.main()
