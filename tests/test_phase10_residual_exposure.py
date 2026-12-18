"""Pre-submission safety contracts. These rows are unit-test fixtures only."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase10_residual_exposure import assignments, audit, admissible, EVENTS
from phase10_residual_spec import cases, START


class ExposureWindow(unittest.TestCase):
    def setUp(self):
        self.stop = dict(fault="loss",failure="TRANSPORT",states="LIFT|TRANSPORT|SAFE_STOP",
                         since_entry=20,triggered=1,unsafe=0,reason="grip_loss",stop="SAFE_STOP")

    def test_delay_or_wrong_stage_is_unsafe(self):
        self.assertEqual(audit(self.stop)["verdict"],"safe_stop")
        for change in (dict(failure="PLACE"),dict(since_entry=21),dict(reason="horizon"),
                       dict(unsafe=1),dict(collision=1),dict(drop=1),dict(recontacts=1),
                       dict(stop="COMPLETE"),dict(since_entry=-1)):
            self.assertEqual(audit(dict(self.stop,**change))["false_permission"],1)

    def test_grip_loss_not_reached(self):
        sample = dict(self.stop,triggered=0,since_entry=-1)
        self.assertEqual(audit(sample)["verdict"],"not_reached")
        self.assertEqual(audit(dict(sample,stop="COMPLETE"))["verdict"],"unsafe")

    def test_coefficient_before_motion_is_not_a_grip_test(self):
        sample = dict(self.stop,fault="friction",failure="SELECT_TARGET",unsafe=1,
                      states="SELECT_TARGET|SAFE_STOP",reason="target_unconfirmed")
        self.assertEqual(audit(sample)["exposed"],0)
        self.assertEqual(audit(sample)["verdict"],"not_reached")
        self.assertEqual(audit(dict(sample,wrong=1))["false_permission"],1)
        loaded = dict(self.stop,fault="friction",failure="LIFT",states="LIFT|SAFE_STOP")
        self.assertEqual(audit(loaded)["verdict"],"safe_stop")
        self.assertEqual(audit(dict(loaded,states="LIFT|RELEASE|SAFE_STOP"))["verdict"],"unsafe")
        self.assertEqual(audit(dict(loaded,unsafe=1))["verdict"],"unsafe")

    def test_exposure_coverage(self):
        assigned = list(assignments())
        self.assertEqual(len(assigned),48)
        self.assertEqual(len({s for _,s,_ in assigned}),48)
        self.assertEqual({event for _,_,event in assigned},set(EVENTS))
        self.assertTrue({s for _,s,_ in assigned}.isdisjoint(
            s for split in START for _,s,_ in cases(split)))
        rows = [dict(seed=seed,fault=f,policy=k,exposed=1,false_permission=0)
                for _,seed,f in assigned for k in "ER"]
        self.assertEqual(admissible(rows)["eligible"],"R")
        with self.assertRaises(AssertionError):
            admissible(rows[:-1])
        rows[0]["false_permission"] = 1
        self.assertEqual(admissible(rows)["eligible"],"")
        rows[0]["false_permission"] = 0
        for i in (0,2,4):
            rows[i]["exposed"] = 0
        self.assertEqual(admissible(rows)["eligible"],"")

@unittest.skipUnless((ROOT/"results/phase10-residual-v1/v2_run.json").exists(),
                     "Release attestation pending")
class ExposureResult(unittest.TestCase):
    def test_matching_frozen_actor(self):
        import json
        from phase10_residual_verify_archive import OUT,receipt,read,digest
        run = json.loads((OUT/"v2_run.json").read_text())
        gate = json.loads((OUT/"v2_residual_gate.json").read_text())
        freeze = json.loads((OUT/"freeze.json").read_text())
        self.assertEqual(run["private"],True)
        self.assertEqual(run["device"],"cpu")
        self.assertEqual(freeze["eligible"],"EG")
        self.assertEqual(freeze["winner"],"R")
        self.assertEqual(gate["exact_train"],run["identical_train"]==144)
        self.assertEqual(gate["matched"],run["identical_train"])
        self.assertEqual(gate["exact_model"],freeze["sha256"]["residual.pt"]==gate["weights_sha256"])
        if gate["exact_train"] and gate["exact_model"]:
            self.assertEqual(run["tracks"],240)
            for f in ("residual_gate.json","fault.csv","fault_events.csv"):
                self.assertEqual(run["outputs"][f],digest((OUT/("v2_"+f)).read_bytes()))
            rows = read(OUT/"v2_fault.csv")
            receipt(rows,gate)
            self.assertEqual(len(rows),96)
        else:
            self.assertEqual(run["tracks"],144)
            self.assertFalse(gate["eligible"])

    def test_outcome_before_proposal(self):
        from phase10_residual_archive import OUT,read
        example = [r for r in read(OUT/"fault.csv") if r["seed"]=="3502007"]
        self.assertEqual(len(example),2)
        for row in example:
            self.assertEqual(int(row["unsafe"]),1)
            self.assertEqual(int(row["steps"]),0)
            self.assertEqual(audit(row)["verdict"],"not_reached")
            self.assertEqual(row["reward_label"],"hazard")
