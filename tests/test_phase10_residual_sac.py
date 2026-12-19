"""No model loading, fitting or robot execution. Verify matched v3 metrics."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))

from phase10_residual_sac_archive import compare,check,match,OUT,digest,read,cfg


class StudyDesign(unittest.TestCase):
    def test_matched_assignment(self):
        old = dict(policy="R2",seed=3500000,replica=397,batch=0,force_weight=0.,scene="a",
                   lower_state="b",initial="c",lower_prefix="d",shape="round_bin",split="train")
        sac = dict(old,policy="S2")
        match(old,sac)
        for key in ("replica","seed","scene","lower_state","lower_prefix","batch",
                    "force_weight","initial","shape","group","policy"):
            with self.assertRaises(ValueError):
                match(old,dict(sac,**{key:"changed"}))
        with self.assertRaises(ValueError):
            match(dict(old,split="test"),dict(sac,split="test"))
        with self.assertRaises(ValueError):
            match(dict(old,force_weight=.5),dict(sac,force_weight=.5))

    def test_v1_handoff_unchanged(self):
        v1 = json.loads((OUT/"freeze.json").read_text())
        v2 = json.loads((OUT/"v2_residual_gate.json").read_text())
        self.assertEqual(v1["eligible"],"EG")
        self.assertEqual(v2["eligible"],"R")
        self.assertEqual(v1["sha256"]["residual.pt"],v2["weights_sha256"])
        self.assertEqual(v2["unsafe"],0)


@unittest.skipUnless((OUT/"sac_run.json").exists(),"v3 archive not yet verified")
class SavedSAC(unittest.TestCase):
    def setUp(self):
        self.run = json.loads((OUT/"sac_run.json").read_text())
        self.release = json.loads((OUT/"sac_protocol.json").read_text())

    def test_hashes_and_gate(self):
        self.assertTrue(self.run["private"])
        self.assertEqual(self.run["device"],"cpu")
        self.assertEqual(self.run["matched_ppo"],144)
        self.assertEqual(self.run["outputs"]["residual_gate.json"],
                         digest((OUT/"v2_residual_gate.json").read_bytes()))
        self.assertFalse(self.release["safety_audit"])
        self.assertEqual(self.run["tracks"],216+6*int(self.release["validated"]))
        for name,h in self.run["outputs"].items():
            if name.startswith("sac_"):
                self.assertEqual(h,digest((OUT/name).read_bytes()))

    def test_transitions_and_prefix(self):
        data,updates = read(OUT/"sac_train.csv"),read(OUT/"sac_updates.csv")
        pairs = check(data,updates,self.release)
        self.assertEqual(len(pairs),72)
        changed = [dict(r) for r in updates]
        changed[0]["replay"] = 999
        with self.assertRaises(AssertionError):
            check(data,changed,self.release)
        self.assertEqual({r["seed"] for r in data},{str(i) for _,i,_ in cfg.cases("train")})
        if self.release["validated"]:
            self.assertEqual(self.release["first_matches"],18)
            val = read(OUT/"sac_validation.csv")
            self.assertEqual(cfg.eligible(val),self.release["pilot_clear"])
            pairs.extend(compare(val,"validation"))
        self.assertEqual({p["track"] for p in pairs},{p["track"] for p in read(OUT/"sac_pairs.csv")})
