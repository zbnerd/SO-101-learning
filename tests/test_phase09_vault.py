"""Small software contract tests. No dataset, model, network or GPU required."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research"))
from phase09_vault_codec import FORMAT, Reader, SIZE, TILE, combined, pack, raw_hash
from phase09_vault_metrics import cpu, delta
from phase09_vault import MEDIA, split
import phase09_vault_notebook as notebooks
from phase09_vault_send import transfer


class Vault(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual((len(MEDIA), sum(v[0] for v in MEDIA.values())), (290, 59608057019))
        keys = list(MEDIA)[84:]
        parts = split(keys)
        self.assertEqual(sum(parts, []), keys)
        self.assertEqual(len(set(sum(parts, []))), 206)

    def test_roundtrip(self):
        # Odd tail, complete and masked views, and wraparound at uint8 limits.
        rng = np.random.default_rng(43)
        rgb = rng.integers(0, 256, (TILE*2+3, 2, *SIZE), dtype=np.uint8)
        rgb[4:19,0] = 0
        rgb[TILE-1] = 255
        rgb[TILE] = 0
        with TemporaryDirectory() as folder:
            path = Path(folder)/"rgb-097.bin"
            pack(path, rgb)
            out = np.empty_like(rgb)
            reader = Reader(path)
            reader.unpack(out, path.read_bytes())
            self.assertEqual(raw_hash(rgb), raw_hash(out))
            for k, tile in zip([2,0,1], reader.tiles([2,0,1]), strict=True):
                np.testing.assert_array_equal(tile, rgb[k*TILE:(k+1)*TILE])
            with self.assertRaises(ValueError):
                reader.unpack(out[:-1])
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                Reader(path)

    def test_unfinished_disabled(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                combined(Path(folder))

    def test_upload_contract(self):
        with TemporaryDirectory() as folder, patch("phase09_vault_send.requests.put") as put:
            path = Path(folder)/"file-020.mp4"
            x = np.arange(32, dtype=np.uint8)
            path.write_bytes(x.tobytes())
            with self.assertRaisesRegex(ValueError, "Hash"):
                transfer(path, (32,"bad"), "https://www.googleapis.com/test")
            with self.assertRaises(ValueError):
                transfer(path, (32,raw_hash(x)), "https://example.org")
            self.assertFalse(put.called)
            put.return_value.status_code = 200
            transfer(path, (32,raw_hash(x)), "https://www.googleapis.com/test")
            self.assertEqual(put.call_args.kwargs["headers"]["Content-Range"], "bytes 0-31/32")
            self.assertFalse(put.call_args.kwargs["allow_redirects"])

    def test_job_boundaries(self):
        indices = [k for start,stop in notebooks.PARTS for k in range(start,stop)]
        self.assertEqual(indices, list(range(289)))
        with TemporaryDirectory() as folder, patch.object(notebooks, "BASE", Path(folder)):
            with self.assertRaises(ValueError):
                notebooks.gpu(dict(index={}))
            prep = notebooks.preprocess(0,48)
            upload = notebooks.upload_raw()
            job = notebooks.gpu(dict(index={"timeline.npz":"0"*64, "rgb-part-000.json":"0"*64},
                                     entries="1"*64, checkpoint="2"*64, frames=2465943))
            for root in (upload,prep,job):
                meta = json.loads((root/"kernel-metadata.json").read_text())
                self.assertTrue(meta["is_private"])
                self.assertEqual(meta["enable_internet"], root == upload)
                self.assertEqual(meta["enable_gpu"], root == job)
                cells = json.loads((root/meta["code_file"]).read_text())["cells"]
                for c in cells:
                    if c["cell_type"] == "code" and not c["source"].startswith("%%"):
                        compile(c["source"], "inline", "exec")
            self.assertEqual(meta["dataset_sources"], [notebooks.RGB])
            self.assertNotIn(notebooks.AV1, meta["dataset_sources"])
            self.assertEqual(len(meta["kernel_sources"]), 2)
            self.assertIn("--cache-only", cells[-1]["source"])
            self.assertNotIn("phase09_resume_feed.py", {Path(c["source"].splitlines()[0]).name
                               for c in cells if c["source"].startswith("%%")})

    def test_counters(self):
        e = delta(cpu())
        for key in ("voluntary", "involuntary", "wall_s", "process_cpu_s"):
            self.assertGreaterEqual(e[key],0)
