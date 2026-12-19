"""Notebook display tests use synthetic log lines only, without launching training."""
import io
import hashlib
import json
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import phase09_adapt_notebook as notebook
from phase09_adapt_progress import show_training
from phase09_adapt_pair_report import verify_pair
from phase09_adapt_design import design, gpu_check_pair
from phase09_adapt_selection import WINNER, TRANSFER


class Progress(unittest.TestCase):
    def test_training_header_and_isolated_copy(self):
        def template(base, out, slug, entry):
            meta = dict(code_file="sample.ipynb", id="geekdele/so101-phase09-"+slug,
                        is_private=True, enable_internet=False)
            (out/"kernel-metadata.json").write_text(json.dumps(meta))
            cells = [dict(cell_type=k, source="") for k in ("markdown","code","code")]
            (out/"sample.ipynb").write_text(json.dumps(dict(cells=cells)))

        with TemporaryDirectory() as folder, patch.object(notebook, "create", template):
            out = Path(folder)
            notebook.prepare(None, out, "gpu-progress")
            meta = json.loads((out/"kernel-metadata.json").read_text())
            self.assertEqual(meta["id"], "geekdele/so101-phase09-adapt-progress")
            self.assertTrue(meta["enable_gpu"] and meta["is_private"])
            cells = json.loads((out/"sample.ipynb").read_text())["cells"]
            self.assertEqual(cells[-2]["cell_type"], "markdown")
            self.assertEqual(cells[-2]["source"].splitlines()[0], "# 학습 진행률")
            self.assertIn("def show_training(", cells[-3]["source"])
            self.assertIn("show_training(", cells[-1]["source"])
            self.assertIn("--nproc_per_node=2", cells[-1]["source"])
            self.assertNotIn("--check-pair", cells[-1]["source"])
            notebook.prepare(None, out, "gpu-check")
            cells = json.loads((out/"sample.ipynb").read_text())["cells"]
            self.assertIn("Verified checkpoints 2", cells[-2]["source"])
            self.assertIn("--check-pair", cells[-1]["source"])

    def test_pair_outside_current_draft(self):
        grid = set(design(WINNER, TRANSFER, TRANSFER))
        self.assertEqual(len(grid), 40)
        self.assertEqual(gpu_check_pair(), [(17, "diffusion", 47, "scratch"),
                                           (17, "diffusion", 47, "full")])
        self.assertTrue(grid.isdisjoint(gpu_check_pair()))

    def test_reject_missing_worker_or_mismatched_weights(self):
        split = dict(train=list(range(17)), validation=list(range(17,30)), source="fixture")
        sha = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
        split.update(split_sha256=sha, train_frames=1700)
        runs = [dict(name=f"{kind}_{mode}_{size}_{seed}", size=size, kind=kind,
                     mode=mode, seed=seed, split=sha, seen=1700, sha256="a"*64,
                     curve=[dict(step=i) for i in range(100,801,100)],
                     workers=[dict(rank=i, same=True, rows=51200, device="Tesla T4", peak_mib=1)
                              for i in (0,1)]) for size,kind,seed,mode in gpu_check_pair()]
        doc = dict(study="diffusion_pair", batch=128, updates=800, splits={"17": split}, runs=runs)
        verify_pair(doc)
        for bad in (dict(same=False), dict(rank=0), dict(rows=0)):
            with patch.dict(runs[1]["workers"][1], bad), self.assertRaises(AssertionError):
                verify_pair(doc)

    def test_step_completion_is_not_verification(self):
        events = [dict(total=40, updates=800), dict(name="bc", step=0),
                  dict(name="bc", step=800, loss=.001, val_deg=.15, f1=.3),
                  dict(verified=1), dict(name="act", step=0)]
        lines = ["SO101_PROGRESS "+json.dumps(e) for e in events] + ["ordinary log"]
        display = Mock()
        with patch.dict(sys.modules, {"IPython.display": SimpleNamespace(display=display)}), \
                redirect_stdout(io.StringIO()) as log:
            show_training([sys.executable, "-c", f"for s in {lines!r}: print(s)"], ROOT)
        self.assertIn("ordinary log", log.getvalue())
        display.assert_called_once()
        panels = [c.args[0]["text/plain"] for c in display.return_value.update.call_args_list]
        self.assertIn("800/800", panels[2])
        self.assertIn("0/40", panels[2])
        self.assertIn("1/40", panels[3])
        self.assertIn("0/800", panels[4])
        self.assertNotIn("Loss", panels[4])
        self.assertIn("act", panels[4])

    def test_process_failure_propagates(self):
        with patch.dict(sys.modules, {"IPython.display": SimpleNamespace(display=Mock())}), \
                self.assertRaises(subprocess.CalledProcessError):
            show_training([sys.executable, "-c", "raise SystemExit(1)"], ROOT)
