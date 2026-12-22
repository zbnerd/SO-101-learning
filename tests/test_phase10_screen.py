"""Only archived metrics, isolated notebook construction and synthetic indices."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_adapt_archive import source
from phase10_screen_book import receipt,horizon,repeats,OUT,load
from phase10_screen_saved import audit,check,configs
from phase10_screen_report import screen,matched
from phase10_mix_data import repeats as plan,configure


class Screen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history,cls.data=audit()

    def test_completion(self):
        self.assertEqual(sum(x["step"] for x in self.data.values()),3250)
        self.assertEqual(self.history[-1]["rank_samples"],[960960,960959])
        self.assertEqual(self.history[-1]["val_candidates"],36603)
        self.assertEqual(len(self.history),172)

    def test_reject_corruption(self):
        cfg=next(configs())
        row=self.data[cfg["kind"]]
        for bad in (dict(completed=False),dict(rank_samples=[2000,0]),dict(curve=row["curve"][:-1]),
                    dict(signature=self.history[-1]["signature"]),dict(world_size=1)):
            with self.assertRaises(AssertionError):
                check(dict(row,**bad),cfg)

    def test_no_overlap(self):
        trials=list(plan())
        self.assertEqual(len(trials),16)
        self.assertEqual(len({s["kind"] for s in trials}),16)
        self.assertFalse(set(self.data)&{s["kind"] for s in trials})
        for spec in trials:
            configure(dict(spec,repeat=True))
            with self.assertRaises(ValueError):
                configure(dict(spec,repeat=True,seed=803))
        self.assertEqual(*[{(s["init"],s["ratio"],s["dr"]) for s in trials if s["seed"]==seed}
                           for seed in (804,805)])

    def test_panel_keeps_short_episodes(self):
        from phase10_actions_horizon import panel
        x=np.zeros((12,5),int)
        x[:,1]=np.arange(12)
        x[:2,3]=1
        x[2:,3]=2
        self.assertEqual(panel(x)[:,1].tolist(),[0,1,2,5,8,11])
        y=load(OUT/"actions-horizon/horizon.json")
        self.assertEqual(y["validation"]["hold_q"]["all"]["n"],243613)
        self.assertEqual(y["panel"]["act"]["n"],1748)
        self.assertEqual(len(y["panel"]["diffusion"]["horizons"]),8)

    def test_pairs(self):
        rows=screen(self.data)
        res=matched(rows)
        self.assertEqual(len(res),42)
        self.assertTrue(all(r["current"]-r["E"]==r["gain"]-r["loss"] for r in res))

    def test_source(self):
        from phase10_full_saved import receipt_draft
        def actions(p):
            receipt_draft("actions-guard",OUT/"actions-guard-v2",2,p)
        with TemporaryDirectory() as tmp:
            for job,fn in (("actions-guard-receipt-v2",actions),("mix-screen-audit",receipt),
                           ("actions-horizon",horizon),("mix-repeat",repeats)):
                root=Path(tmp)/job
                fn(root)
                meta,cells=source(root)
                self.assertTrue(meta["is_private"] and not meta["enable_internet"])
                self.assertEqual(meta["enable_gpu"],job=="mix-repeat")
                info=load(OUT/job/"run.json")
                self.assertEqual(sha256(json.dumps(cells).encode()).hexdigest(),info["source"])
                self.assertEqual(info["inputs"],meta["kernel_sources"])
