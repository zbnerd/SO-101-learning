"""Synthetic schema fixtures only, no robot data or policy execution."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_expert import Episode
from phase09_expert_convert import views,parquet,rank_sets,catalog
from phase09_expert_pack import pack,unpack


class Storage(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.db=Episode(self.base/"original",dict(id="fixture",seed=3951111,split="train",scene="scene"))
        self.path=self.db.dst

    def finish(self,completed=True,recovered=False):
        db=self.db
        db.event("task",goal="Place the block")
        db.event("candidate",status="budget",cost=0)
        db.event("candidate",status="feasible",cost=2)
        db.event("candidate",status="feasible",cost=1)
        if recovered:
            db.event("recovery",reason="scene")
        fsm=["OBSERVE","RECOVERY" if recovered else "PLAN","HOME","COMPLETE"]
        db.arrays("sensor","control",q=np.ones((4,6)),time=np.arange(4)/30,
                  command=np.ones((3,6)),fsm=fsm)
        db.arrays("sensor","physics",ctrl=np.ones((60,6)),pad=np.zeros((60,2)))
        db.arrays("sensor","rgb",top=np.zeros((4,96,128,3),np.uint8))
        db.arrays("labels","audit",flags=np.ones((3,4)))
        db.arrays("truth","contacts",x=np.empty((0,10)))
        db.event("evaluation",channel="labels",result=dict(complete=completed,strict_complete=0,
                 stop="COMPLETE" if completed else "SAFE_STOP"))
        return db.finish(physics=60,frames=4)

    def test_indices(self):
        meta=self.finish()
        data=list(views(self.path,meta,2))
        self.assertIsNone(data[0][1]["feasible"])
        self.assertEqual([k for k,_ in data].count("C"),1)
        self.assertEqual([k for k,_ in data].count("B"),2)
        for k,r in data:
            if k=="G":
                self.assertEqual(r["terminated"],r["action_index"]==2)
                self.assertFalse(r["truncated"])
                self.assertNotIn("outcome",r["observation"])
        self.assertEqual(parquet(self.path,self.base/"test.parquet",0,0),3)
        with self.assertRaises(ValueError):
            list(views(self.path,dict(meta,split="regression")))

    def test_failed(self):
        self.assertFalse({"A","B","C","F"}&{tag for tag,_ in views(self.path,self.finish(False),1)})

    def test_recovered(self):
        keys={tag for tag,_ in views(self.path,self.finish(recovered=True),1)}
        self.assertIn("F",keys)
        self.assertFalse({"A","B","C"}&keys)

    def test_references(self):
        self.finish()
        dst=self.base/"result"
        pack(self.path,dst)
        self.assertEqual(len(catalog([self.path.parent])),1)
        with self.assertRaises(FileExistsError):
            pack(self.path,dst)
        with self.assertRaises(OSError):
            pack(self.path,self.base/"short",1)
        self.assertFalse((self.base/"short").exists())
        (dst/"payload.zst").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            list(unpack(dst))

    def test_require_remote_receipt(self):
        from phase09_expert_block import inventory,confirm,partition
        self.finish()
        dst=self.base/"out"
        data=catalog([self.path.parent])
        anchor,left=partition(data,dst)
        seen=set(inventory(dst))|{"block.json"}
        self.assertEqual(left,0)
        self.assertTrue(confirm(dst,seen,anchor)["complete"])
        with self.assertRaises(ValueError):
            confirm(dst,[*seen,"block.json"],anchor)
        with self.assertRaises(ValueError):
            partition(data,self.base/"next",[(dst,[],anchor)])
        (dst/"fixture/index.json").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            confirm(dst,seen,anchor)

    def test_two_blocks_require_a_verified_chain(self):
        from phase09_expert_block import inventory,partition
        meta=self.finish()
        self.db=Episode(self.path.parent,dict(id="second",seed=3951112,split="train",scene="next"))
        self.finish()
        data=catalog([self.path.parent])
        limit=2*meta["raw"]+1_000_000
        prior=[]
        for n in (1,2):
            root=self.base/str(n)
            stamp,left=partition(data,root,prior,limit)
            self.assertEqual(left,2-n)
            prior.append((root,set(inventory(root))|{"block.json"},stamp))
        with self.assertRaisesRegex(ValueError,"discontinuity"):
            partition(data,self.base/"wrong",prior[::-1])
        with self.assertRaisesRegex(ValueError,"no remaining"):
            partition(data,self.base/"third",prior)

    def test_direct_observation_read(self):
        from phase09_expert_reader import ObservationReader
        from phase09_expert import filehash
        self.finish()
        dst=self.base/"packed"/"fixture"
        pack(self.path,dst)
        receipts=[dict(id="fixture",name=p.name,bytes=p.stat().st_size,sha256=filehash(p)) for p in dst.iterdir()]
        for opts in (dict(split="train",blocked={3951111}),dict(split="test"),dict(split="regression")):
            with self.assertRaises(ValueError):
                ObservationReader(dst,receipts,**opts)
        with ObservationReader(dst,receipts,split="train") as r:
            sample=r.observation(2,2,("top",))
            self.assertEqual(set(sample),{"q","time","top"})
            self.assertEqual(sample["top"].shape,(2,96,128,3))
            np.testing.assert_equal(sample["time"],np.array([1,2])/30)
            with self.assertRaises(ValueError):
                r.observation(1,1,("truth",))
            for frame in (-1,0,3,4):
                with self.assertRaises(IndexError):
                    r.observation(frame,2)
        (dst/"index.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"receipt mismatch"):
            ObservationReader(dst,receipts,split="train")

    def test_protected_source_and_partial_directory(self):
        from phase09_expert_block import main,receipt
        from contextlib import redirect_stdout
        import io
        import json
        self.finish()
        protected=self.base/"protected.json"
        dst=self.base/"block-a"
        flags=[str(dst),str(self.path.parent),"--blocked",str(protected)]
        for data in ("[]",'["3951111"]','["scene"]'):
            protected.write_text(data)
            with self.assertRaises(ValueError):
                main(flags)
        prior=self.base/".block-a-past.partial"
        prior.mkdir()
        (prior/"task").write_text("preserved")
        protected.write_text("[3802005]")
        out=io.StringIO()
        with redirect_stdout(out):
            main(flags)
        result=json.loads(out.getvalue())
        self.assertEqual((prior/"task").read_text(),"preserved")
        self.assertEqual(result["remaining"],0)
        self.assertGreater(result["bytes"],0)
        listing=self.base/"listing"
        listing.write_text("")
        with self.assertRaises(ValueError):
            receipt(dst,listing,result["sha256"])
