"""Small software contract tests. No dataset, model, network or GPU required."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research"))
from phase09_vault_codec import FORMAT, Reader, SIZE, TILE, combined, pack, raw_hash
from phase09_vault_metrics import cpu, delta
from phase09_vault import MEDIA, split
import phase09_vault_notebook as notebooks
import phase09_vault_manual as manual
from phase09_resume_state import V2, sha
from phase09_vault_send import transfer
from phase09_vault_progress import Progress, show_audit


class Vault(unittest.TestCase):
    def test_01_receipt_and_resume_identity(self):
        from phase09_vault_state import COUNTS, V4_SHA256
        data = notebooks.HERE.parent/"results/phase09-vault-v1"
        anchor = json.loads((data/"anchor.json").read_text())
        inventory = json.loads((data/"inventory.json").read_text())
        self.assertEqual(anchor["sha256"], V4_SHA256)
        self.assertEqual(tuple(anchor[k] for k in ("step","rows","episodes","samples")), COUNTS)
        self.assertEqual(inventory["dataset"], notebooks.AV1)
        self.assertTrue(inventory["private"] and inventory["receipt_matches_source"])
        self.assertEqual(inventory["failed_transfers"], 0)
        for view, totals in inventory["views"].items():
            sizes = [v[0] for k,v in MEDIA.items() if f"/observation.images.{view}/" in k]
            self.assertEqual(totals, dict(files=len(sizes), bytes=sum(sizes)))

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

    def test_offline_draft_pins_verified_parts_and_stops_on_change(self):
        with TemporaryDirectory() as temp, patch("builtins.print"):
            root = Path(temp)
            with patch.object(notebooks, "BASE", root/"generated"):
                manual.offline(root)
            meta = json.loads((root/"kernel-metadata.json").read_text())
            self.assertEqual(meta["machine_shape"], "NvidiaTeslaT4")
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"] or meta["dataset_sources"])
            self.assertEqual(meta["kernel_sources"], [
                "geekdele/so101-cache-cpu-4367-repair-01/2",
                *(f"geekdele/so101-cache-cpu-4367-part-{n:02d}/2" for n in range(2,7)),
                notebooks.SAVED[0]+"/2", notebooks.SAVED[1]+"/4"])
            notebook = json.loads((root/meta["code_file"]).read_text())
            src = "".join(notebook["cells"][-1]["source"])
            embedded = self._boot(src, root, True)
            self.assertNotIn("phase09_resume_feed.py", embedded)
            self.assertIn("--cache-only", src)
            self.assertLess(src.index("pin_inputs()"), src.index("expected = "))
            gate = src[src.index("expected = "):src.index("sys.path.insert(0,str(work))")]
            contract = notebooks.HERE.parent/"results/phase09-vault-v1/contract.json"
            runtime = root/"vault-contract.json"
            runtime.write_bytes(contract.read_bytes())
            exec(gate, {"json":json, "work":root})
            altered = json.loads(runtime.read_text())
            altered["index"]["rgb-part-000.json"] = "0"*64
            runtime.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "Repair 01"):
                exec(gate, {"json":json, "work":root})

    def test_manual_files_and_pinned_sources(self):
        with TemporaryDirectory() as temp, patch("builtins.print"):
            root = Path(temp)
            manual.build(root)
            files = sorted(root.glob("*.ipynb"))
            self.assertEqual(len(files), 8)
            with zipfile.ZipFile(root/"SO101_3316_Notebooks.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(set(z.namelist()), {p.name for p in files} | {"README_KO.txt"})
            for p in files:
                nb = json.loads(p.read_text())
                cfg = nb["metadata"]["kaggle"]
                self.assertEqual(cfg["isInternetEnabled"], p == files[0])
                self.assertEqual(cfg["isGpuEnabled"], p == files[-1])
                embedded = {}
                if p != files[0]:
                    self.assertEqual(sum(c["cell_type"]=="code" for c in nb["cells"]), 1)
                for cell in nb["cells"]:
                    src = "".join(cell["source"])
                    if src.startswith("%%writefile "):
                        header, _, body = src.partition("\n")
                        name = Path(header).name
                        self.assertEqual(body, (notebooks.HERE/name).read_text())
                        embedded[name] = body
                    elif cell["cell_type"] == "code":
                        compile(src, p.name, "exec")
                        if p != files[0]:
                            self.assertNotIn("%%writefile", src)
                            embedded = self._boot(src, root, p == files[-1])
                if p == files[-1]:
                    for name, digest in V2.items():
                        self.assertIn(name, embedded)
                        self.assertEqual(sha(notebooks.HERE/name), digest)
                    self.assertNotIn("phase09_resume_feed.py", embedded)
                    self.assertIn("pin_inputs()", p.read_text())
                    self.assertIn("캐시 검증 진행률", p.read_text())
                    self.assertIn("GPU 학습 진행률", p.read_text())
                    self.assertIn("phase09_vault_progress.py", embedded)
                    self.assertIn("--cache-only", src)
                elif p != files[0]:
                    lo, hi = notebooks.PARTS[files.index(p)-1]
                    self.assertIn(f"START_BLOCK, STOP_BLOCK = {lo}, {hi}", p.read_text())
                    self.assertIn("전처리 진행률", p.read_text())
                    self.assertIn("phase09_vault_progress.py", embedded)
            files[0].write_text("existing raw notebook")
            manual.build(root, keep_raw=True)
            self.assertEqual(files[0].read_text(), "existing raw notebook")

    def test_repair_notebook_and_copy_checks(self):
        from phase09_vault_preprocess import copy_verified
        with TemporaryDirectory() as temp, patch.object(notebooks, "BASE", Path(temp)), patch("builtins.print"):
            root = Path(temp)
            path, target = root/"input.bin", root/"out.bin"
            path.write_bytes(b"intact")
            entry = [6, sha(path)]
            self.assertTrue(copy_verified(path, target, entry))
            path.write_bytes(b"broken")
            self.assertFalse(copy_verified(path, target, entry))
            self.assertEqual(target.read_bytes(), b"intact")
            path.write_bytes(b"small")
            self.assertFalse(copy_verified(path, target, entry))
            path.unlink()
            self.assertFalse(copy_verified(path, target, entry))
            ref = root/"rgb-part-000.json"
            data = dict(start=0, stop=1, complete=True, format=FORMAT, revision="test", files={},
                        blocks=[dict(index=0, episodes=[0,1], frames=1, issues=[], rgb_sha256="a"*64)])
            ref.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                manual.second(root,1,0,48,repair_manifest=ref)
            manual.second(root,1,0,1,repair_manifest=ref)
            notebook = json.loads((root/"02_SO101_Repair_CPU_01.ipynb").read_text())
            source = "".join(notebook["cells"][-1]["source"])
            embedded = self._boot(source, root, False)
            self.assertEqual(json.loads(embedded["phase09_repair.json"])["manifest_sha256"], sha(ref))
            self.assertIn("repair=reference", source)

    def test_repair_reuses_prefix_and_checks_rebuilt_pixels(self):
        import phase09_vault_preprocess as prep
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.zeros((1,2,*SIZE), dtype=np.uint8)
            first = root/"rgb-001.bin"
            pack(first, pixels)
            rows = {"spans":[(0,1), (1,2), (2,3)], "starts":[0,1,2,3]}
            ref = dict(start=1, stop=3, complete=True, format=FORMAT, revision=prep.REVISION,
                       files={f"rgb-{i:03d}.bin":[first.stat().st_size,sha(first)] for i in (1,2)},
                       blocks=[dict(index=i, episodes=[i,i+1], frames=1, issues=[],
                                    rgb_sha256=raw_hash(pixels)) for i in (1,2)])
            source = root/"rgb-part-001.json"
            source.write_text(json.dumps(ref))
            ref["manifest_sha256"] = sha(source)

            def decode(streams, k):
                self.assertEqual(k, 2)
                np.save(streams.directory/f"batch{k%2}.npy", pixels)
                return []

            with (patch.object(prep, "MEDIA", {}), patch.object(prep, "read_rows", return_value=rows),
                  patch.object(prep, "OUT", root/"out"), patch.object(prep.Path, "rglob", return_value=[source]),
                  patch.object(prep, "TemporaryDirectory", side_effect=lambda dir: TemporaryDirectory(dir=tmp)),
                  patch.object(prep.Streams, "block", decode), patch("builtins.print")):
                prep._build(1, 3, Mock(), ref)
                output = json.loads((prep.OUT/source.name).read_text())
                self.assertTrue(output["complete"])
                self.assertEqual(output["repair"]["reused"], [1])
                self.assertEqual(output["repair"]["rebuilt"], [2])
                self.assertEqual(output["files"], ref["files"])
                pixels.fill(1)
                with self.assertRaisesRegex(ValueError, "Rebuilt RGB"):
                    prep._build(1, 3, Mock(), ref)

    def _boot(self, source, root, gpu):
        """Run only notebook startup in an isolated interpreter without repository imports."""
        with TemporaryDirectory(dir=root) as tmp:
            runtime = Path(tmp)
            (runtime/"working").mkdir()
            for name in ["so101_bench_sample/meta/info.json",
                         "videos/observation.images.wrist/chunk-000/file-020.mp4",
                         "timeline.npz", "real_diffusion/real4367_diffusion_resume.pt",
                         "real_diffusion_continue/real4367_diffusion_resume.pt"]:
                path = runtime/"input"/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            marker = "show_audit([" if gpu else "build(START_BLOCK,"
            init, sep, _ = source.partition(marker)
            self.assertTrue(sep)
            if not gpu:
                init = init.replace("shutil.which(\"ffmpeg\")", "True")
                init += "\nimport phase09_real_media\nassert len(phase09_real_media.MEDIA) == 290\n"
            script = runtime/"start.py"
            script.write_text(init.replace("/kaggle/", str(runtime)+"/"))
            run = subprocess.run([sys.executable, "-I", str(script)], cwd=runtime, text=True,
                                 capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr[-600:])
            code_dir, = [d for d in (runtime/"temp").glob("so101_*")
                         if (d/"phase09_real_media.py").exists()]
            files = {p.name:p.read_text() for p in code_dir.iterdir() if p.is_file()}
            for name, text in files.items():
                if name == "phase09_repair.json":
                    self.assertIn("repair=reference", source)
                    continue
                self.assertEqual(text, (notebooks.HERE/name).read_text())
            return files

    def test_progress_counts_verified_frames_separately_from_decode(self):
        with patch("phase09_vault_progress.monotonic", return_value=0) as clock:
            p = Progress("02 · 전처리 구간", 48)
            p.update(done=0, frames=0, total=6000, size=0, free=2_000_000_000)
            p.camera(0, "top.mp4", "AV1 디코딩", 250, 500)
            p.camera(1, "wrist.mp4", "AV1 디코딩", 100, 500, 2)
            clock.return_value = 10
            panel = p.render()
            for word in ("0/48", "0/6,000", "첫 블록 검증 후 계산", "상단", "손목",
                         "50.0%", "20.0%", "재시도 1", "변화 없음 10초"):
                self.assertIn(word, panel)
            p.update(done=1, frames=1000)
            self.assertIn("100.0 frame/s", p.render())
            self.assertIn("ETA 00:50", p.render())
            p.update(done=48, frames=6000)
            self.assertIn("ETA 00:00", p.render())

    def test_audit_progress_and_error_propagation(self):
        with TemporaryDirectory() as temp, patch("builtins.print") as out, \
                patch.dict(sys.modules, {"IPython.display":None}):
            show_audit([sys.executable, "-c", "print('CACHE_INDEX 289')"], Path(temp))
            self.assertIn("289/289", out.call_args.args[0])
            with self.assertRaises(subprocess.CalledProcessError):
                show_audit([sys.executable, "-c", "raise SystemExit(2)"], Path(temp))
            self.assertIn("중단", out.call_args.args[0])

    def test_interrupted_and_overlapping_outputs(self):
        from phase09_vault_codec import REVISION
        with TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root/"rgb-part-097.json"
            part = dict(revision=REVISION, format=FORMAT, complete=True, start=97, stop=99,
                        blocks=[{"index":97}, {"index":97}])
            manifest.write_text(json.dumps(part))
            with self.assertRaisesRegex(ValueError, "unordered"):
                combined(root)
            part["complete"] = False
            manifest.write_text(json.dumps(part))
            with self.assertRaisesRegex(ValueError, "Uncommitted"):
                combined(root)
