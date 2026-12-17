"""Pure control contracts and recomputation of saved summary metrics. No local MuJoCo execution."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
import phase09_pinch as arm

OUT=ROOT/"results/phase09-contact-v1"


def rows(name):
    with (OUT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


class Contacts(unittest.TestCase):
    def test_incomplete_and_single_jaw(self):
        for seq in ([(28,2.,0)]*3,[(28,0,2.)]*3,[(28,2.,2.)]*2,
                    [(28,2.,2.),(28,0,0),(28,2.,2.)],[(28,2.,2.),(24,2.,2.),(28,2.,2.)]):
            self.assertNotEqual(arm.verdict(seq,39,28),"bilateral_candidate")

    def test_empty_and_overload(self):
        self.assertEqual(arm.verdict([(24,0,0)]*3,39,28),"empty")
        self.assertEqual(arm.verdict([(28,2,2)]*3,39,28),"bilateral_candidate")
        for force in (13.,float("nan")):
            self.assertEqual(arm.verdict([(28,force,2)]*3,39,28),"unsafe")

    def test_gap_and_initialization(self):
        a=rows("aperture")
        self.assertEqual(len(a),49)
        self.assertTrue(all(int(v["contacts"])==0 for v in a))
        self.assertTrue(np.all(np.diff([float(v["measured_mm"]) for v in a])>0))
        self.assertLess(max(abs(float(v["measured_mm"])-float(v["nominal_mm"])) for v in a),.01)
        b=rows("ik_levels")
        self.assertEqual(sum(int(v["ik"]) for v in b),54)
        self.assertEqual([(v["z_mm"],v["tilt"]) for v in b if int(v["contacts"])],[("14","0.16")]*2)

    def test_command_interpolation(self):
        f=arm.ramp(40)
        self.assertTrue((np.diff(f)>0).all())
        self.assertAlmostEqual(f[-1],1.)
        q=np.zeros(6)
        self.assertTrue(np.all(arm.rates(q,np.zeros((10,6)))==0))
        self.assertGreater(arm.rates(q,np.ones((10,6)))[0],arm.MAX_RATE[0])


    def test_held_out_settings(self):
        configs=[json.loads((OUT/n).read_text()) for n in ("v5_contact.json","contact.json")]
        va,te=configs
        self.assertEqual((va["split"],te["split"]),("validation","test"))
        for k in va.keys()-{"split","seeds"}:
            self.assertEqual(va[k],te[k],k)
        for n,sha in te["scripts"].items():
            # The locked notebook contains an extra final LF in the pinch cell.
            data=(ROOT/"research"/n).read_bytes()
            notebook=data+b"\n" if n=="phase09_pinch.py" else data
            self.assertEqual(hashlib.sha256(notebook).hexdigest(),sha)
        cases=[{int(x["seed"]) for x in rows(k)} for k in ("v5_contact","contact")]
        self.assertFalse(cases[0]&cases[1])
        for c,ids in zip(configs,cases):
            a,n=c["seeds"]
            self.assertEqual(ids,set(range(a,a+n)))

    def test_pairs_and_denominators(self):
        data=rows("contact")
        methods=json.loads((OUT/"contact.json").read_text())["methods"]
        self.assertEqual(len(data),16*len(methods))
        for seed in set(r["seed"] for r in data):
            pair=[r for r in data if r["seed"]==seed]
            self.assertCountEqual([r["method"] for r in pair],methods)
            self.assertEqual(len({r["pre_s"] for r in pair}),1)
        closed={(r["seed"],r["method"]) for r in data if int(r["classified"])}
        negative=rows("empty")
        self.assertEqual(len(negative),len(closed))
        self.assertEqual(closed,{(x["seed"],x["method"]) for x in negative})
        self.assertTrue(all(float(x["peak_n"])==0 and x["status"]=="ok" for x in negative))
        for group in rows("summary"):
            part=[r for r in data if r["method"]==group["method"]]
            self.assertEqual(len(part),int(group["total"]))
            for key in ("qualified","descended","hit","overload","collision","wrong"):
                self.assertEqual(sum(int(r[key]) for r in part),int(group[key]))

    def test_acceptance_requires_all_gates(self):
        for r in rows("contact"):
            if not int(r["down"]):
                self.assertFalse(int(r["qualified"]))
                continue
            descent=float(r["error_mm"])<=5 and float(r["deg"])<=10 and not int(r["early"])
            self.assertEqual(bool(int(r["descended"])),descent)
            accepted=(descent and r["status"]=="finished" and int(r["hit"])==1
                and r["prediction"]=="bilateral_candidate" and not int(r["collision"])
                and not int(r["wrong"]) and float(r["push_mm"])<=2 and float(r["turn_deg"])<=5)
            self.assertEqual(bool(int(r["qualified"])),accepted)
            if accepted:
                self.assertLessEqual(float(r["peak_n"]),arm.FORCE_MAX)
                self.assertTrue(np.all([float(r[k])<=limit for k,limit in zip(
                    ("speed","accel","jerk"),arm.MAX_RATE)]))

    def test_video_pair_and_sensor_prediction(self):
        meta=json.loads((OUT/"replay.json").read_text())
        self.assertLess(meta["max_error_m"],1e-6)
        self.assertEqual(meta["decoded"],max(meta["frame_counts"]))
        for m,n in zip(meta["methods"],meta["frame_counts"]):
            seq=[r for r in rows("sequence") if r["method"]==m]
            sample=next(r for r in rows("contact") if r["method"]==m and int(r["seed"])==meta["seed"])
            self.assertEqual(len(seq),n)
            self.assertEqual([r["stage"] for r in seq],["approach"]*40+["lower"]*48+["close"]*(n-88))
            history=[[float(r[k]) for k in ("gap_mm","left","right")] for r in seq[88:]]
            self.assertEqual(arm.verdict(history,float(seq[87]["gap_mm"]),float(sample["width_mm"])),
                             sample["prediction"])
            self.assertEqual(int(sample["hit"]),all(int(x["same_cube"]) for x in seq[-3:]))


if __name__=="__main__":
    unittest.main()
