import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_expert import Episode, verify, unique_split


class Ledger(unittest.TestCase):
    def setUp(self):
        self.root=tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.key=dict(id="abc",scene="same",split="train",seed=3951000)
        self.db=Episode(self.root.name,self.key)

    def test_atomic_resume(self):
        self.db.arrays("sensor","joint",q=np.zeros((3,6)))
        self.assertFalse(self.db.dst.exists())
        data=self.db.finish(frames=3)
        self.assertEqual(verify(self.db.dst),data)
        with self.assertRaises(FileExistsError):
            Episode(self.root.name,self.key)
        (self.db.dst/"sensor/joint.npz").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            verify(self.db.dst)

    def test_split(self):
        for tag in (dict(seed=3101001),dict(oracle=True)):
            with self.assertRaises(ValueError):
                unique_split([{**self.key,**tag}])
        with self.assertRaises(ValueError):
            unique_split([self.key,dict(self.key,seed=2,id="b",split="test")])
        with self.assertRaises(ValueError):
            unique_split([self.key],[3951000])

    def test_unknown(self):
        key=self.db.event("query")
        self.db.event("candidate",key,status="budget")
        with self.assertRaises(ValueError):
            self.db.event("candidate",key,status="budget",success=False)
        with self.assertRaises(KeyError):
            self.db.event("query","other")
