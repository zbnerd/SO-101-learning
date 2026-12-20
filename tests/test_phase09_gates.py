"""Saved outputs only. No robot, policy or simulation execution."""
import csv
import json
import unittest
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/phase09-gates-v1"


def read(path):
    with (OUT/(path+".csv")).open() as f:
        return list(csv.DictReader(f))


class Attribution(unittest.TestCase):
    def test_reconstruct(self):
        info=json.loads((OUT/"baseline.json").read_text())
        self.assertEqual((info["trials"],info["transitions"],info["review"],info["recovered"]),(480,6414,31,8))
        data=read("seeds")
        self.assertEqual(len({x["scene"] for x in data}),120)
        failed=[r for r in data if r["common"]=="1"]
        self.assertEqual(len(failed),55)
        self.assertTrue(all(x["steps"]=="0" for x in failed))

    def test_orphans(self):
        data=read("pixels/audit")
        self.assertEqual(sum(int(x["match"]) for x in data),120)
        self.assertEqual(sum(int(x["orphan_only"]) for x in data),0)
        self.assertEqual(Counter(x["body"] for x in read("pixels/orphans")),{"block":3,"square_bin":3})
        for x in read("pixels/orphans"):
            self.assertGreater(float(x["delta_mm"]),2.)
            self.assertEqual(int(x["area"]),1)

    def test_shadow_only(self):
        rows=read("shadow/shadow")
        self.assertEqual(len({(x["seed"],x["rule"]) for x in rows}),160*28)
        lookup={(x["rule"],x["seed"]):int(x["approve"]) for x in rows if x["case"]=="old"}
        for x in read("pixels/audit"):
            for rule in ("baseline","orphan_off","one_pixel","p75","n3","rim96"):
                self.assertEqual(lookup[rule,x["seed"]],int(x["initial"]=="ready"))
        self.assertEqual(sum(x["case"]=="obstacle" and x["rule"]=="no_count" and x["approve"]=="1" for x in rows),4)

    def test_detection_denominator(self):
        for x in read("methods"):
            self.assertEqual(int(x["tp"])+int(x["fn"]),240)
            self.assertLessEqual(int(x["xyz_n"]),int(x["tp"]))
            self.assertGreaterEqual(float(x["map50"]),float(x["map5095"]))

    def test_preview(self):
        plans=read("paths/plans")
        self.assertEqual(len(plans),81)
        first=[x for x in plans if x["method"]=="B" and float(x["rise"])==float(x["offset"])==0]
        self.assertEqual([sum(int(x[k]) for x in first) for k in ("start_valid","goal_valid")],[7,3])
        self.assertTrue(all(x["status"]=="envelope" for x in first))
        entries=read("entry/entry")
        self.assertEqual(len(entries),55)
        self.assertEqual(sum(x["pitch"]=="0.08" and x["status"]=="clear" for x in entries),5)
        self.assertEqual(len([x for x in read("paths/trials") if int(x["horizon"])>30]),2)
