"""Synthetic numerical checks only. No dataset, training job or weight downloads."""
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import unittest
import sys
import json
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase10_resume_amp import guarded_step
from phase10_resume_book import continuation,BASE,OUT
from phase10_full_saved import config,identity


class Recovery(unittest.TestCase):
    def test_draft(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            continuation(root)
            meta=json.loads((root/"kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"])
            self.assertIn("geekdele/so101-rpl-full-real/2",meta["kernel_sources"])
            self.assertEqual(meta["machine_shape"],"NvidiaTeslaT4")
            inv=json.loads((BASE/"inventory.json").read_text())
            receipt=json.loads((OUT/"resume-audit/audit.json").read_text())
            signature=identity([identity(config("full-real")),identity([b["digest"] for b in inv["blocks"]])])
            self.assertEqual(signature,receipt["signature"])

    def check_retry(self,mode):
        # One scalar gradient and a mutable buffer. Do not run a model or change parameters.
        stub=torch.nn.Module()
        stub.register_parameter("x",torch.nn.Parameter(torch.ones(1)))
        stub.register_buffer("calls",torch.zeros(1))
        opt=torch.optim.SGD(stub.parameters(),lr=0)
        scaler=torch.amp.GradScaler("cpu",init_scale=64.)
        events=[]
        randoms=[]
        raw={"img":torch.ones(1)}
        def forward(net,data):
            self.assertIs(data["img"],raw["img"])
            data["img"]=None
            net.calls.add_(1)
            randoms.append(torch.rand(1).item())
            val=net.x.sum()
            if mode=="permanent" or (mode=="overflow" and len(randoms)==1):
                val.register_hook(lambda g:torch.full_like(g,float("inf")))
            return val,torch.zeros(4),None
        statuses=[2,0] if mode=="other_rank" else None
        with patch.object(opt,"step",return_value=None) as update, patch("phase10_resume_amp.consensus",
                  side_effect=statuses or (lambda x:int(x))):
            args=(stub,raw,opt,scaler,1.,16326,forward,events.append)
            if mode=="permanent":
                with self.assertRaises(FloatingPointError):
                    guarded_step(*args)
                self.assertEqual(events[-1]["action"],"stop")
                self.assertEqual(stub.calls.item(),0)
                update.assert_not_called()
            else:
                _,_,retried=guarded_step(*args)
                self.assertEqual(retried,mode!="clean")
                self.assertEqual(stub.calls.item(),1)
                update.assert_called_once()
            self.assertEqual(len(randoms),1 if mode=="clean" else 2)
            self.assertEqual(randoms[0],randoms[-1])
            self.assertEqual(scaler.get_scale(),64 if mode=="clean" else 32)

    def test_retry(self):
        for mode in ("overflow","other_rank","permanent","clean"):
            with self.subTest(mode=mode):
                self.check_retry(mode)

    def test_recovery_lineage(self):
        from phase10_full_saved import verify
        spec=config("full-continue")
        self.assertEqual(spec["original"],config("full-real"))
        self.assertEqual(spec["parent"],"geekdele/so101-rpl-full-real/2")
        self.assertIn("phase10_resume_amp",spec["sources"])
        self.assertNotEqual(spec["sources"]["phase10_full_train"],
                            spec["original"]["sources"]["phase10_full_train"])
        # The parent must never satisfy the continuation's completion test.
        with TemporaryDirectory() as name:
            path=Path(name)
            files=["progress.json","history.jsonl","resume-0.pt","resume-1.pt","recovery.json"]
            (path/"files.txt").write_text("\n".join(files))
            for k in files[:2]:
                (path/k).write_bytes((BASE/k).read_bytes())
            (path/"recovery.json").write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,"completion marker"):
                verify("full-continue",path)
            (path/"recovery.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Recovery manifest"):
                verify("full-continue",path)
