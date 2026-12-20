"""Small software checks for packaging, cache supply and interrupted writes. No GPU or training."""
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research"))
from phase09_pair_notebook import build, FILE, MODULES
from phase09_pair_feed import producer, read_packed
from phase09_pair_progress import lines
import phase09_pair_state as state
from phase09_resume_state import sha, position
from phase09_vault_codec import pack, raw_hash, SIZE


class PairTests(unittest.TestCase):
    def test_standalone(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            build(folder)
            meta = json.loads((folder/"kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["machine_shape"],"NvidiaTeslaT4")
            self.assertEqual(meta["kernel_sources"],["geekdele/so101-cache-cpu-4367-"+k+"/2"
                              for k in ["repair-01"]+[f"part-{i:02}" for i in range(2,7)]])
            nb = json.loads((folder/FILE).read_text())
            src, = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
            self.assertEqual(src.count("--nproc_per_node=2"),1)
            payload, = [a.value.value for a in ast.parse(src).body
                        if isinstance(a,ast.Assign) and getattr(a.targets[0],"id","")=="_payload"]
            content = json.loads(zlib.decompress(base64.b64decode(payload)))
            self.assertEqual(set(content), {"phase09_"+m for m in MODULES})
            for name,body in content.items():
                self.assertEqual(body,(Path(__file__).resolve().parents[1]/"research"/name).read_text())
                if name.endswith(".py"):
                    for item in ast.parse(body).body:
                        if isinstance(item,ast.ImportFrom) and item.module.startswith("phase09_"):
                            self.assertIn(item.module+".py",content)
            self.assertEqual(state.KINDS,("bc","act"))

    def test_prefetch_does_not_overwrite_busy_buffer(self):
        with TemporaryDirectory() as directory, ThreadPoolExecutor(1) as pool:
            folder,stop = Path(directory),Event()
            blocks = {}
            for k in range(3):
                path = folder/f"{k}.bin"
                pixels = np.full((65,2,*SIZE),k,np.uint8)
                pack(path,pixels)
                blocks[k] = path,dict(frames=65,rgb_sha256=raw_hash(pixels),issues=[]),sha(path)
            job = pool.submit(producer,folder,blocks,0,stop)
            try:
                start = monotonic()
                while not (folder/"1.ready").exists() and not job.done() and monotonic()-start < 10:
                    sleep(.01)
                self.assertTrue((folder/"1.ready").exists())
                self.assertFalse((folder/"2.ready").exists())
                self.assertTrue((np.load(folder/"batch0.npy")==0).all())
                (folder/"0.done").touch()
                job.result(timeout=10)
                self.assertTrue((np.load(folder/"batch0.npy")==2).all())
                with self.assertRaises(ValueError):
                    read_packed(path,"0"*64)
            finally:
                stop.set()

    def test_interrupted_write(self):
        with TemporaryDirectory() as directory, patch.object(state,"ROOT",Path(directory)):
            def save(obj,path):
                path.write_text(str(obj["step"]))
            def fail(obj,path):
                path.write_text("partial")
                raise OSError("interrupted")
            from types import SimpleNamespace
            with patch.dict(sys.modules,torch=SimpleNamespace(save=save)):
                state.output("bc").mkdir()
                old = state.save_checkpoint("bc",dict(step=32),None)
                new = state.save_checkpoint("bc",dict(step=65),old)
                self.assertEqual(state.path_for("bc","previous").read_text(),"32")
                self.assertNotEqual(new,state.path_for("act"))
                with patch.object(sys.modules["torch"],"save",fail), self.assertRaises(OSError):
                    state.save_checkpoint("bc",dict(step=99),new)
                self.assertEqual(new.read_text(),"65")
                self.assertEqual(state.path_for("bc","previous").read_text(),"65")

    def test_cursor_checks(self):
        rows=dict(starts=[0,8193,16390],spans=[(0,1),(1,2)])
        for num in (1,2):
            step,n,episodes,samples=position(rows,num)
            ck=dict(epoch=int(num==2),cursor=num%2,frames=n,episodes=episodes,rank_samples=samples,
                    step=step,sum_loss=n*.01,history=[dict(step=step,mean=.01)]*num)
            state.validate_cursor(ck,rows)
            for key in ("frames","episodes","step","cursor","sum_loss"):
                with self.assertRaises(ValueError):
                    state.validate_cursor(dict(ck,**{key:ck[key]+1}),rows)

    def test_restore_after_crash(self):
        from types import SimpleNamespace
        rows = dict(starts=[0,8193,16390], spans=[(0,1),(1,2)])
        spec = {"kind":"bc"}

        def load(path, *, map_location, weights_only):
            self.assertEqual(map_location, "cpu")
            self.assertTrue(weights_only)
            cursor = int(path.read_text())
            step, frames, episodes, ranks = position(rows, cursor)
            return dict(spec=spec, epoch=int(cursor==2), cursor=cursor%2,
                        step=step, frames=frames, episodes=episodes, rank_samples=ranks,
                        sum_loss=frames, history=[dict(step=step, mean=1.)]*cursor,
                        rng=[None,None], scheduler={"last_epoch":step}, model={})

        with TemporaryDirectory() as directory, patch.object(state, "ROOT", Path(directory)), \
                patch.dict(sys.modules, torch=SimpleNamespace(load=load)):
            inputs = Path(directory)/"input"
            inputs.mkdir()
            source = inputs/state.path_for("bc").name
            backup = inputs/state.path_for("bc","previous").name
            source.write_text("2")
            backup.write_text("1")
            ck, path = state.restore("bc", inputs, spec, rows, {})
            self.assertEqual((path, ck["epoch"]), (source,1))
            self.assertEqual(state.restore("act", inputs, {"kind":"act"}, rows, {}), (None,None))
            with self.assertRaises(ValueError):
                state.restore("bc", inputs, {"kind":"different"}, rows, {})
            source.write_text("partial")
            ck, path = state.restore("bc", inputs, spec, rows, {})
            self.assertEqual((path, ck["cursor"]), (backup,1))
            backup.write_text("broken")
            with self.assertRaises(RuntimeError):
                state.restore("bc", inputs, spec, rows, {})

    def test_model_boundary_and_eta(self):
        e=dict(frames=0,kind="act",episodes=0,paired=0,step=0,steps=9793,metrics=[],
               loss=None,mean=0.,lr=.0005,objective="masked MAE",session_hours=9.5,
               saved=0,saved_at=None,checkpoint="test",status="ready",tmp="")
        output = lines(e,0.,20,0)
        self.assertIn("50.0%",output[1])
        self.assertIn("0.0%",output[2])
        self.assertIn("ACT",output[0])
        e.update(frames=2465943,step=9793,saved=9793,saved_at="2026-12-20T06:00:00+00:00")
        output = lines(e,950,45,0)
        self.assertIn("100.0%",output[1])
        self.assertIn("15:00:00 KST",output[6])


if __name__=="__main__":
    unittest.main()
