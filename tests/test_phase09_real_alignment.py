"""Input-contract regressions. No training, GPU or SO-101 data required."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
from phase09_real_stream import (VIEWS, LIMIT, Camera, Streams, apply_issues, clock_issues,
                                 tensors, video_index)
from phase09_real_notebook import build

INFO = {"video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}


def metadata(ep, n, overhead, wrist):
    row = dict(episode_index=ep, length=n)
    for v, interval in zip(VIEWS, (overhead, wrist)):
        prefix = "videos/observation.images."+v+"/"
        for key, val in zip(("chunk_index", "file_index", "from_timestamp", "to_timestamp"),
                            (0, 14, *interval)):
            row[prefix+key] = val
    return row


class TestRealAlignment(unittest.TestCase):
    def test_reported_duration_and_next_episode(self):
        start, end = 243.39999999999998, 284.16666666666663
        rows = [metadata(1, 2, (7300/30, start), (0, 2/30)),
                metadata(2, 680, (start, end), (2/30, 682/30)),
                metadata(3, 2, (end, end+2/30), (682/30, 684/30))]
        src, _, issues = video_index(rows, INFO, [215560, 215562, 216242], [2,680,2], [1,2,3])
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["video_frames"], 1223)
        self.assertEqual(issues[0]["reason"], "duration")
        self.assertEqual(src[0][0][1], 7300)
        self.assertIsNone(src[1][0])
        self.assertEqual(src[1][1][1], 2)
        self.assertEqual(src[2][0][1], 8525)

    def test_overlap_neither_owner_can_use_shared_pixels(self):
        rows = [metadata(1, 2, (0, 2/30), (0, 2/30)),
                metadata(2, 2, (1/30, 3/30), (2/30, 4/30))]
        src, _, issues = video_index(rows, INFO, [0, 2], [2, 2], [1, 2])
        self.assertTrue(all(p[0] is None and p[1] for p in src))
        self.assertEqual([x["reason"] for x in issues], ["overlap"]*2)
        with self.assertRaises(ValueError):
            video_index(rows, INFO, [0, 2], [2, 3], [1, 2])

    def test_quarantined_views_still_train_all_joint_anchors(self):
        rows = [metadata(1, 2, (0, 3/30), (0, 2/30)),
                metadata(2, 2, (3/30, 6/30), (2/30, 5/30))]
        src, _, _ = video_index(rows, INFO, [0, 2], [2, 2], [1, 2])
        mask = np.array([[item is not None for item in pair] for pair in src])
        q = np.arange(24).reshape(4, 6)
        data = dict(q=q, a=q+1, tid=np.arange(4), sizes=np.array([2,2]), starts=np.array([0,2,4]),
                    views=mask)
        x, y, valid, _, frames = tensors(data, 0, 2)
        np.testing.assert_array_equal(frames, [[False, True]]*2+[[False, False]]*2)
        np.testing.assert_array_equal(y[:,0], np.ones((4,6)))
        np.testing.assert_array_equal(valid.sum(1), [2,1,2,1])
        self.assertFalse(x[2, 6:].any())

    def test_decode_shorter_than_interval_and_cross_camera_skew(self):
        with TemporaryDirectory() as temp:
            tmp = Path(temp)
            rows = dict(starts=np.array([0, 3, 6]), ep=[99, 100], sizes=np.array([3,3]),
                        sources=[[("a",0,0), ("b",0,0)], [("a",3,.1), ("b",3,.1)]],
                        stamp=np.tile(np.arange(3)/30, 2), spans=[(0,2)], views=np.ones((2,2), bool))
            streams = Streams.__new__(Streams)
            streams.rows, streams.directory, streams.cameras = rows, tmp, []
            for v, rel in enumerate(("a","b")):
                c = Camera(v, tmp, [])
                c.active = rel
                c.pts = np.arange(4 if not v else 6)/30
                c.pixels = np.ones((6,1,1,1), np.uint8)
                streams.cameras.append(c)
            events = streams.block(0)
            self.assertEqual(len(events), 1)
            apply_issues(rows, json.loads(json.dumps(events)))
            np.testing.assert_array_equal(rows["views"], [[True,True],[False,True]])
            rgb = np.load(tmp/"batch0.npy")
            self.assertFalse(rgb[3:,0].any())
            self.assertTrue(rgb[:,1].all())
            a = np.zeros(6)
            a[0] = LIMIT*.6
            skew = clock_issues(rows, 0, 2, (a,-a))
            self.assertEqual([e["reason"] for e in skew], ["cross_view"]*2)

    def test_embedded_sources(self):
        with TemporaryDirectory() as temp:
            for kind in ("diffusion", "act", "bc"):
                build(kind, Path(temp))
                folder = next(Path(temp).glob("*"+kind+"-v2"))
                meta = json.loads((folder/"kernel-metadata.json").read_text())
                self.assertTrue(meta["is_private"] and meta["enable_gpu"])
                cells = json.loads((folder/meta["code_file"]).read_text())["cells"]
                self.assertIn("학습 진행률", cells[-2]["source"])
                for cell in cells:
                    if cell["source"].startswith("%%writefile"):
                        name, source = cell["source"].split("\n", 1)
                        self.assertEqual(source, (ROOT/"research"/Path(name).name).read_text())

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_av1_frame_clock(self):
        encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
        if "libaom-av1" not in encoders:
            self.skipTest("AV1 test encoder unavailable")
        with TemporaryDirectory() as temp:
            tmp = Path(temp)
            clip = tmp/"mock.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "color=c=white:s=640x480:r=30", "-frames:v", "6", "-c:v",
                            "libaom-av1", "-cpu-used", "8", "-threads", "2", str(clip)],
                           check=True)
            cam = Camera(0, tmp, [])
            with patch("phase09_real_stream.acquire", return_value=clip), \
                    patch.dict("phase09_real_stream.MEDIA", {"mock.mp4": (clip.stat().st_size, "")}):
                cam.open("mock.mp4", 6)
            np.testing.assert_allclose(cam.pts, np.arange(6)/30, atol=1e-6)
            self.assertEqual(cam.pixels.shape, (6, 96, 128, 3))


if __name__ == "__main__":
    unittest.main()
