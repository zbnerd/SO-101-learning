"""No dataset or weight updates. Guarded action reduction and saved GPU identities."""
from pathlib import Path
from unittest.mock import patch
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase10_resume_amp import guarded_step
from phase10_action_train import policy_loss
from phase10_full_saved import config


class Finish(unittest.TestCase):
    def test_policy_retry(self):
        # Independently clip the four objectives, including after a remote rank's fault.
        net=torch.nn.Module()
        groups=torch.nn.ModuleList([torch.nn.ParameterList([torch.nn.Parameter(torch.ones(1))])
                                     for _ in range(4)])
        net.add_module("groups",groups)
        seen=[]
        def forward(x):
            seen.append(x)
            return torch.stack([x*v[0] for v in groups],dim=1)
        net.forward=forward
        opt=torch.optim.SGD(net.parameters(),lr=0)
        scale=torch.amp.GradScaler("cpu",init_scale=64.)
        events=[]
        batch=(torch.tensor([20.,20.]),)
        with patch.object(opt,"step",return_value=None) as step, patch(
                "phase10_resume_amp.consensus",side_effect=[2,0]):
            _,loss,retried=guarded_step(net,batch,opt,scale,.5,4,policy_loss,events.append,groups=groups)
            step.assert_called_once()
        self.assertTrue(retried)
        self.assertEqual(len(seen),2)
        self.assertIs(seen[0],seen[1])
        self.assertEqual(loss.shape,(2,4))
        self.assertEqual(events[0]["step"],4)
        for g in groups:
            self.assertAlmostEqual(g[0].grad.item(),10.,places=4)

    def test_preserved(self):
        self.assertEqual(config("actions-real")["batch"],128)
        self.assertEqual(config("full-continue")["original"]["epochs"],1)

    def test_screen(self):
        from phase10_mix_data import trials,report_by_rank
        from phase10_finish_book import screen
        from tempfile import TemporaryDirectory
        from phase09_adapt_archive import source
        plan=list(trials())
        self.assertEqual(len({s["kind"] for s in plan}),26)
        self.assertEqual(sum(s["ratio"]==100 for s in plan),2)
        with TemporaryDirectory() as folder:
            screen(Path(folder),True)
            meta,cells=source(Path(folder))
            self.assertTrue(meta["enable_gpu"] and meta["is_private"] and not meta["enable_internet"])
            self.assertEqual(meta["machine_shape"],"NvidiaTeslaT4")
            self.assertIn("phase10_rpl_train.py",cells[-1])
        hit=([0],[(0,.8,.9)])
        absent=([],[])
        false_alarm=([],[(0,.9,0.)])
        rows=[hit,hit,absent,absent]*120+[hit,hit,absent,false_alarm]*120+[hit]*215
        scores=report_by_rank(rows[::2],rows[1::2])
        self.assertEqual(scores["real_proxy"]["hits"],215)
        self.assertEqual(scores["stock"]["false_alerts"],0)
        self.assertEqual(scores["randomized"]["false_alerts"],120)
        with self.assertRaises(ValueError):
            report_by_rank(rows[::2],rows[1:-2:2])

    def test_selection(self):
        import numpy as np
        from phase10_mix_select import pick
        ep=np.array([3,3,3,5,7,7])
        use=np.array([True,False,True,False,False,True])
        ids=pick(ep,use,803)
        self.assertTrue(use[ids].all())
        self.assertEqual(ep[ids].tolist(),[3,7])
        self.assertEqual(ids.tolist(),pick(ep,use,803).tolist())

    def test_matched(self):
        from phase10_finish_report import scores,OUT,read
        rows=read(OUT/"full-shift/shift.csv")
        stats,changes=scores(rows)
        self.assertEqual((len(stats),len(changes)),(15,10))
        with self.assertRaises(ValueError):
            scores(rows[:-1])
        rows[-1]["mask_px"]="-1"
        with self.assertRaises(ValueError):
            scores(rows)

    def test_notebook_receipts(self):
        from phase09_adapt_archive import source
        from phase10_finish_book import shift,screen,select,OUT
        from phase10_full_book import actions
        from phase10_full_saved import receipt_draft
        from tempfile import TemporaryDirectory
        from hashlib import sha256
        import json
        jobs={"actions-guard":lambda path:actions(path,True),"full-shift":shift,
              "full-twins":lambda path:shift(path,True),"mix-select":select,"mix-inputs":screen}
        if (OUT/"mix-screen/run.json").is_file():
            jobs["mix-screen"]=lambda path:screen(path,True)
        with TemporaryDirectory() as where:
            root=Path(where)
            run=OUT/"full-continue-v2"
            for name in ("files.txt","progress.json","history.jsonl","recovery.json"):
                (root/name).write_bytes((run/name).read_bytes())
            (root/"inventory.json").write_bytes((OUT/"full-real-v2/inventory.json").read_bytes())
            jobs["full-continue-receipt-v2"]=lambda path:receipt_draft("full-continue",root,2,path)
            for name,generate in jobs.items():
                generate(root/name)
                meta,cells=source(root/name)
                expected=json.loads((OUT/name/"run.json").read_text())
                self.assertEqual(expected["source"],sha256(json.dumps(cells).encode()).hexdigest(),name)
                self.assertEqual(expected["inputs"],meta["kernel_sources"])
                self.assertTrue(meta["is_private"] and not meta["enable_internet"])
