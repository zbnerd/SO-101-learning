"""9r-f. Synthetic progress, paired design, and notebook packaging. No GPU jobs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
import phase09_adapt_notebook as previous
import phase09_extend_notebook as notebook
import phase09_extend_progress as progress


class Extend(unittest.TestCase):
    def test_paired(self):
        spec = notebook.plan()
        known = {name for source in spec["reuse"].values() for name in source}
        fresh = {r["name"] for r in spec["new"]}
        self.assertEqual(len(known), 4)
        self.assertTrue(known.isdisjoint(fresh))
        self.assertTrue(all(r["order_seed"] == r["seed"] for r in spec["new"]))
        self.assertEqual(known | fresh, {f"diffusion_{m}_{n}_{s}" for m in ("scratch","full")
                                        for n in (17,50,100) for s in (43,47,53)})

    def test_builder(self):
        def template(base, out, slug, entry):
            meta = dict(code_file="sample.ipynb", is_private=True, enable_internet=False)
            (out/"kernel-metadata.json").write_text(json.dumps(meta))
            cells = [dict(cell_type=k, source="") for k in ("markdown","code","code")]
            (out/"sample.ipynb").write_text(json.dumps(dict(cells=cells)))

        with tempfile.TemporaryDirectory() as folder, patch.object(previous, "create", template):
            out = Path(folder)
            notebook.build(None, out)
            meta = json.loads((out/"kernel-metadata.json").read_text())
            cells = json.loads((out/meta["code_file"]).read_text())["cells"]
            self.assertTrue(meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"])
            self.assertEqual(meta["id"], "geekdele/so101-phase09-extend-ddpm")
            self.assertEqual(cells[-2]["source"].splitlines()[0], "# 학습 진행률")
            self.assertIn("phase09_extend_gpu.py", cells[-1]["source"])
            self.assertIn("--nproc_per_node=2", cells[-1]["source"])
            self.assertEqual(json.loads(cells[-4]["source"].split("\n", 1)[1]), notebook.plan())
            compile(cells[-5]["source"].split("\n",1)[1], "gpu", "exec")

    def test_resumed_progress(self):
        name = "diffusion_full_17_53"
        events = [dict(total=14, updates=800, batch=128), dict(reused=4),
                  dict(name=name, step=300, n=14566, begin=True),
                  dict(name=name, step=320, running_loss=.5),
                  dict(name=name, step=400, loss=.4, validation_loss=.2, val_deg=.5, f1=.2),
                  dict(name=name, verified=1)]
        lines = ["SO101_PROGRESS "+json.dumps(e) for e in events]
        display = Mock()
        with patch.dict(sys.modules, {"IPython.display": SimpleNamespace(display=display)}), \
                patch.object(progress, "gpu_status", return_value="VRAM"):
            progress.show_training([sys.executable, "-c", f"for s in {lines!r}: print(s)"], ROOT)
            with self.assertRaises(subprocess.CalledProcessError):
                progress.show_training([sys.executable, "-c", "raise SystemExit(1)"], ROOT)
        panels = [c.args[0]["text/plain"] for c in display.return_value.update.call_args_list]
        self.assertIn("300/800", panels[2])
        for label in ("Epoch", "Train Loss 0.4", "Validation Loss 0.2", "0/14", "400/800", "VRAM"):
            self.assertIn(label, panels[4])
        self.assertIn("5/18", panels[5])
