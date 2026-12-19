"""No training. Check v2 batch continuity, notebook contents and concurrent AV1 input."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
from phase09_resume_state import indices, position, restore, sha, V2
from phase09_resume_feed import Ahead, Camera, download, Streams, SPEC, MEDIA
from phase09_resume_notebook import build
from phase09_resume_progress import panel_lines


class Resume(unittest.TestCase):
    def test_no_checkpoint_no_restart(self):
        with TemporaryDirectory() as temp, patch.dict(sys.modules, torch=MagicMock()):
            root = Path(temp)
            with self.assertRaisesRegex(FileNotFoundError, "2913"):
                restore(root, root/"missing.pt", dict(source=V2), {})
            with self.assertRaisesRegex(ValueError, "source"):
                restore(root, root/"missing.pt", dict(source={}), {})

    def test_download_resume_and_rate_limit(self):
        with TemporaryDirectory() as temp, patch("phase09_resume_feed.requests.get") as get:
            dest = Path(temp)/"mock.mp4"
            part = dest.with_suffix(".part")
            dest.write_bytes(b"abcdef")
            meta = {"mock.mp4": [6, sha(dest)]}
            dest.unlink()
            part.write_bytes(b"ab")
            reply = get.return_value.__enter__.return_value
            with patch.dict(MEDIA, meta), patch.dict(SPEC["files"], meta):
                reply.status_code = 429
                with self.assertRaisesRegex(RuntimeError, "429"):
                    download("mock.mp4", dest, MagicMock())
                self.assertEqual(get.call_count, 1)
                self.assertEqual(part.read_bytes(), b"ab")
                reply.status_code = 206
                reply.headers = {"Content-Range": "bytes 2-5/6"}
                reply.iter_content.return_value = iter([b"cdef"])
                download("mock.mp4", dest, MagicMock())
                self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=2-")
                self.assertEqual(dest.read_bytes(), b"abcdef")
                self.assertFalse(part.exists())

    def test_metrics_start_from_restored_position(self):
        event = dict(frames=733728+252, step=2914, loss=.12, session_hours=9.5,
                     episodes=1004, paired=732282+252, mean=.1556, lr=.0005,
                     saved=2913, checkpoint="original", status="DDP", tmp="",
                     nccl_ms=1.2, metrics=[
                         dict(new=126, samples=n+126, forward_ms=1., backward_ms=2., data_wait_s=3.)
                         for n in (367635, 366093)])
        panel = "\n".join(panel_lines(event, 102, 42, 100, 733728, 0))
        self.assertIn("126.0 frame/s", panel)
        self.assertEqual(panel.count("126 samples"), 2)
        self.assertIn("2,914", panel)
        self.assertIn("2,913", panel)

    def test_cursor_and_odd_tails(self):
        starts = np.array([0, 8193, 16402, 24658])
        rows = dict(starts=starts, spans=[(i, i+1) for i in range(3)])
        count, ranks = 0, [0, 0]
        for cursor, n in enumerate(np.diff(starts)):
            batches = indices(n, cursor)
            want = np.random.default_rng([43, 0, cursor]).permutation(n)
            np.testing.assert_array_equal(np.concatenate(batches), want)
            for batch in batches:
                count += 1
                for r in (0, 1):
                    self.assertTrue(0 < len(batch[r::2]) <= 128)
                    ranks[r] += len(batch[r::2])
            self.assertEqual(position(rows, cursor+1), (count, starts[cursor+1], cursor+1, ranks))

    def test_manual_gpu_sources(self):
        with TemporaryDirectory() as temp:
            d = build(Path(temp))
            meta = json.loads((d/"kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertEqual(len(meta["kernel_sources"]), 3)
            cells = json.loads((d/meta["code_file"]).read_text())["cells"]
            self.assertIn("--nproc_per_node=2", cells[-1]["source"])
            self.assertIn("phase09_resume_train.py", cells[-1]["source"])
            self.assertIn("학습 진행률", cells[-2]["source"])
            for name, expected in V2.items():
                self.assertEqual(sha(ROOT/"research"/name), expected)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_prefetch_both_cameras_and_reuse_slot(self):
        with TemporaryDirectory() as t:
            d = Path(t)
            clip = d/"mock0.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=s=256x192:r=30", "-frames:v", "6", "-c:v", "libaom-av1",
                            "-cpu-used", "8", "-threads", "2", str(clip)], check=True)
            paths = [f"mock{n}.mp4" for n in range(6)]
            for path in paths[1:]:
                shutil.copyfile(clip, d/path)
            files = {p: [clip.stat().st_size, sha(clip)] for p in paths}
            rows = dict(lengths={p: 6 for p in paths},
                        sources=[[(p, 0, 0) for p in paths[i:i+2]] for i in range(0, 6, 2)],
                        spans=[(i, i+1) for i in range(3)], sizes=np.array([6]*3),
                        starts=np.arange(4)*6, ep=np.arange(3), stamp=np.tile(np.arange(6)/30, 3))
            with patch.dict(MEDIA, files), patch.dict(SPEC["files"], files), \
                    ThreadPoolExecutor(2) as fetch, ThreadPoolExecutor(2) as pool:
                st = Streams.__new__(Streams)
                st.rows, st.directory = rows, d
                st.cameras = [Ahead(Camera(v, d, [d]), rows, 0, fetch, pool) for v in range(2)]
                for n in range(3):
                    self.assertEqual(st.block(n), [])
                    x = np.load(d/f"batch{n%2}.npy")
                    self.assertTrue(np.array_equal(x[:, 0], x[:, 1]) and x.any())
