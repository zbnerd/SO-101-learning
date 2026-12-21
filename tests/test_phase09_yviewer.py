"""9y replay contracts using synthetic arrays only. No OpenGL, training or physical rollout."""
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
import phase09_pitch_yviewer as replay


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample(root, fig, job="y-dev", change=False):
    folder = fig/job
    folder.mkdir(parents=True)
    rows = []
    with ZipFile(folder/"replay.zip", "w") as archive:
        for k in "ABG":
            row = dict(group="cube", seed=17, policy=k, track="cube_17_"+k, steps=0, frames=0,
                       scene="s", initial=k if change else "start", shape="square_bin", cube_x=0, cube_y=0,
                       dest_x=0, dest_y=0, split="validation", duration=0, complete=0, strict_complete=0,
                       strict=0, reason="blind_zone", stop="SAFE_STOP", failure="observe", top="occluded",
                       select_ok=0)
            buf = BytesIO()
            np.savez(buf, q=np.zeros((1, 6)), velocity=np.zeros((1, 6)), cube=[[0., 0., 0., 1., 0., 0., 0.]],
                     bin=np.zeros(7), others=np.zeros((3, 7)), time=[0.], state=["SAFE_STOP"],
                     command=np.zeros((0, 6)), sensor=np.zeros((0, 3)), audit=np.zeros((0, 4)))
            archive.writestr(row["track"]+".npz", buf.getvalue())
            rows.append(row)
    write(root/job/"trials.csv", rows)
    write(root/job/"requests.csv", [dict(track="cube_17_G", phase="fixed_view", result="uncertain")])
    write(root/"y-probe/blind.csv", [dict(group="cube", seed=17, scene="s", legacy_first=0,
          candidate="top", gate="uncertain", added="0", lost="0", proposed="0")])


class Recordings(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)/"data"
        self.fig = Path(folder.name)/"fig"

    def test_diagnostic_bracket_needs_exact_pose(self):
        base=dict(scene="s",seed=17,candidate="yaw",gate="blind_zone",inspected_q="[0,1]")
        write(self.root/"y-probe/blind.csv",[base])
        dest=self.root/"y-dev/clearance_posthoc.csv"
        write(dest,[dict(base,dispatch=0,minimum_mm=11)])
        tables=replay.probe_tables(self.root)
        self.assertEqual(tables["blind"]["s"][0]["posthoc"]["minimum_mm"], "11")
        for changed in ({"dispatch":1},{"seed":18},{"inspected_q":"[0,0]"},{"candidate":"yaw2"}):
            write(dest,[dict(base,dispatch=0,minimum_mm=11)|changed])
            with self.assertRaises(ValueError):
                replay.probe_tables(self.root)

    def test_disjoint_and_matching(self):
        sample(self.root, self.fig)
        with self.assertRaises(ValueError):
            replay.bank(self.root, self.fig)
        tracks = replay.bank(self.root, self.fig, True)
        self.assertEqual(len(tracks), 3)
        self.assertEqual(len(tracks["cube", 17, "G"]["blind"]), 1)
        self.assertEqual(replay.inspect(self.root, 17)["blind"][0]["gate"], "uncertain")
        with self.assertRaises(ValueError):
            replay.inspect(self.root, 18)
        sample(self.root, self.fig, job="y-final-a")
        # Probe and independent results cannot mix even for a deliberately duplicated fixture.
        self.assertFalse(replay.bank(self.root, self.fig)["cube", 17, "G"]["blind"])

    def test_initial_mismatch(self):
        sample(self.root, self.fig, change=True)
        with self.assertRaisesRegex(ValueError, "Initial states"):
            replay.bank(self.root, self.fig, True)

    def test_summary_and_controls(self):
        sample(self.root, self.fig)
        tracks = replay.bank(self.root, self.fig, True)
        player = replay.Player(tracks, *replay.example(tracks))
        self.assertTrue(player.paused)
        self.assertIn("fixed_view", player.overlay()[0][2])
        self.assertNotIn("GT cube", player.overlay()[0][2])
        player.key("D")
        self.assertIn("GT cube", player.overlay()[0][2])
        player.key("O")
        self.assertEqual(player.policy, "B")
        for k in player.demo:
            player.key(k)
            player.overlay()

    def test_prioritize_verified_recovery_over_stale_log_reason(self):
        sample(self.root, self.fig)
        tracks = replay.bank(self.root, self.fig, True)
        target = "cube", 17, "G"
        tracks[target]["meta"].update(complete="1", physical="1", home="1", lift="1")
        self.assertEqual(replay.example(tracks), target)
        tracks[target]["meta"]["home"] = "0"
        self.assertNotEqual(replay.example(tracks), target)
        with self.assertRaises(ValueError):
            replay.example(tracks, seed=99)

    def test_teacher_checksum(self):
        path = self.root/"17.npz"
        self.root.mkdir()
        x = np.zeros((2, 2), bool)
        np.savez(path, block=x, block_without_arm=~x, square_bin=x, square_bin_without_arm=x)
        row = dict(seed=17, shape="square_bin", mask_sha256=sha256(path.read_bytes()).hexdigest())
        np.testing.assert_array_equal(replay.masks(self.root, row)[0, 0], [255, 89, 20])
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            replay.masks(self.root, row)


class Images(unittest.TestCase):
    def test_unclassified_pixel_and_truth_overlay(self):
        m = np.zeros((4, 4), bool)
        m[0, 0] = True
        packet = dict(top=np.full(m.shape, .85), top_ref=np.full(m.shape, .87),
                      top_cal=np.r_[0., 0., .87, np.eye(3).ravel(), 48.])
        events = [dict(kind="camera", data=dict(index=0, step=60, source="depth")),
                  dict(kind="observation", data=dict(camera=0, source="mask", unclassified=15,
                       prediction=[dict(class_name="block", confidence=.9, object_id=1, bbox=[0, 0, 1, 1])]))]
        data = {"sensor.jsonl": "\n".join(map(json.dumps, events)), "depth": packet, "mask": {"mask0": m}}
        images, points, _, caption, detail = replay.pixels(data, 0, True, False)
        self.assertIn("0.100s", caption)
        self.assertIn("15 px", detail)
        self.assertEqual(points.shape[1], 3)
        np.testing.assert_array_equal(images[0][2, 2], [255, 50, 40])
        data["truth/seg0.npz"] = {"block": m}
        images = replay.pixels(data, 0, True, True)[0]
        np.testing.assert_array_equal(images[0][0, 0], [198, 110, 245])
        data["sensor.jsonl"] = json.dumps(events[0])
        images, *_, detail = replay.pixels(data, 0, True, False)
        self.assertIn("unavailable", detail)
        self.assertFalse(np.array_equal(images[0][2, 2], [255, 50, 40]))


if __name__ == "__main__":
    unittest.main()
