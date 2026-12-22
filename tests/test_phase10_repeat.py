"""Archive and interface tests only. No local learning, rendering or model inference."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_adapt_archive import source
from phase10_repeat_report import summaries,compare,align,ALL,OUT,ROOT,load
from phase10_repeat_book import draft
from phase10_negative_book import recheck,panel,negative
from phase10_mix_vote import vote
from phase10_vote_report import verify_scores
from phase10_mix_negative import select,trials


class Repeat(unittest.TestCase):
    def test_saved_runs(self):
        data,rows,scores=summaries()
        self.assertEqual(len(data),24)
        self.assertEqual(sum(p["step"] for tag,p in data.items() if tag.endswith(("_s804","_s805"))),2000)
        pairs,events,votes=compare(rows,scores)
        self.assertEqual(len(pairs),144)
        self.assertEqual(len(events),544)
        self.assertTrue(all(r["current"]-r["E"]==r["gain"]-r["loss"] for r in pairs+votes))
        self.assertTrue(all(r.get("cpu_minus_gpu_hit",0)==r.get("cpu_minus_gpu_false_alarm",0)==0 for r in rows))
        self.assertEqual([x["current"] for x in votes[:3]],[61,239,0])
        self.assertEqual(load(ROOT/"overlap.json")["false_alarm"]["frequency"],{"0":227,"1":13})

    def test_refuse_mismatches(self):
        a=dict(uid="q",domain="real",present="1",shape="square",group="a",mask_px="120",
               confidence=".28",detections="1",top_iou=".51",hit="1",false_alarm="0")
        for rows in ([],[a,a],[dict(a,shape="round")],[dict(a,hit="0")],[dict(a,confidence=".239")]):
            with self.assertRaises(ValueError):
                align(rows,{"q":a},False)

    def test_presence_only(self):
        self.assertIsNone(vote([0,.99,0]))
        self.assertEqual(vote([.25,.25,0]),0)
        self.assertEqual(vote([.28,.3,.95]),2)
        with self.assertRaises(ValueError):
            vote([.5,.7])

    def test_new_pairs(self):
        rows,models=verify_scores()
        self.assertEqual(len(models),4)
        self.assertEqual(sum(x["n"] for x in rows if x["group"]=="all"),240)
        self.assertTrue(all(x["current"]-x["E"]==x["gain"]-x["loss"] for x in rows))

    def test_train_only(self):
        keys={str(i) for i in range(2000)}
        slots={i:str(i) for i in range(1500)}
        scores={k:int(k)/2000 for k in keys}
        self.assertEqual(len(list(trials())),6)
        for seed in ALL:
            a,b=[select(slots,keys,scores,seed,k) for k in ("random","hard")]
            self.assertEqual(a.keys(),b.keys())
            kept={v for i,v in slots.items() if i not in a}
            for s in (a,b):
                self.assertEqual(len(set(s.values())),150)
                self.assertFalse(set(s.values())&kept)
            self.assertEqual(set(b.values()),{str(i) for i in range(1850,2000)})
        for invalid in (dict(scores,test=1.),dict(scores,**{"5":float("nan")})):
            with self.assertRaises(ValueError):
                select(slots,keys,invalid,803,"hard")

    def test_archived_cells(self):
        with TemporaryDirectory() as tmp:
            for job,fn in (("repeat-804",lambda f:draft(f,804)),("repeat-805",lambda f:draft(f,805)),
                           ("mix-neg-check",recheck),("mix-vote",panel),("mix-negative",negative)):
                folder=Path(tmp)/job
                fn(folder)
                meta,cells=source(folder)
                self.assertTrue(meta["is_private"] and not meta["enable_internet"])
                self.assertEqual(meta["enable_gpu"],job=="mix-negative")
                ref=load(OUT/job/"run.json")
                self.assertEqual(sha256(json.dumps(cells).encode()).hexdigest(),ref["source"])
                self.assertEqual(meta["kernel_sources"],ref["inputs"])
                if job=="mix-negative":
                    self.assertFalse(any("panel" in x or "vote" in x for x in ref["inputs"]))


if __name__=="__main__":
    unittest.main()
