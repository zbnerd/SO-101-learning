"""Kaggle evidence and static policy interface tests. No local simulator."""
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"research"
DATA = ROOT/"results/phase09-stability-v1"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def rows(stem):
    with (DATA/(stem+".csv")).open() as f:
        return list(csv.DictReader(f))


def meta(stem):
    return json.loads((DATA/(stem+".json")).read_text())


def pick(records, **filters):
    return [r for r in records if all(r[k]==v for k,v in filters.items())]


class StabilityEvidence(unittest.TestCase):
    def test_saved_code_and_input_hashes(self):
        for stem in ("stability","clearance","support","stable_reach","observe_cost"):
            self.assertEqual(meta(stem)["source"],digest(SRC/f"phase09_{stem}.py"))
            key = "test" if stem=="stable_reach" else "csv"
            self.assertEqual(meta(stem)[key],digest(DATA/(stem+".csv")))
        for name,attr,source in (("stable_reach","validation","path_validation.csv"),
                                 ("stable_reach","support","support.json"),
                                 ("stable_reach","path","clearance.json"),
                                 ("support","previous","stability.json"),
                                 ("stability","previous","../phase09-multi-v1/idle.csv"),
                                 ("clearance","previous","../phase09-multi-v1/reaches.csv")):
            self.assertEqual(meta(name)[attr],digest(DATA/source))
        self.assertEqual(meta("observe_cost")["observer"],digest(SRC/"phase09_select.py"))

    def test_idle_and_selection(self):
        self.assertLess(meta("stability")["replay_mm"],1e-6)
        seen = set()
        for stem in ("stability","support"):
            data = rows(stem)
            for split,n in (("validation",20),("test",40)):
                sample = pick(data,split=split)
                seeds = {r["seed"] for r in sample}
                self.assertEqual(len(seeds),n)
                self.assertTrue(seen.isdisjoint(seeds))
                seen.update(seeds)
                for mode in {r["mode"] for r in sample}:
                    group = pick(sample,mode=mode)
                    self.assertEqual(len(group),len(seeds))
                    self.assertEqual({r["seed"] for r in group},seeds)
                for r in sample:
                    self.assertEqual(bool(int(r["passed"])),float(r["peak_mm"])<=2 and not int(r["robot_touch"]))
            val = pick(data,split="validation")
            first = next((m for m in dict.fromkeys(x["mode"] for x in val)
                          if all(int(x["passed"]) for x in pick(val,mode=m))),None)
            self.assertEqual(first,meta(stem)["choice"])
        self.assertEqual(set(meta("support")["confirmed"]),{"pen","yellow_tube"})
        test = pick(rows("support"),split="test",mode=meta("support")["choice"])
        self.assertEqual(sum(int(r["passed"]) for r in test),40)

    def test_frozen_path_replay(self):
        prior = pick(rows("../phase09-multi-v1/reaches"),stage="solo",reason="path")
        old = {x["seed"] for x in prior}
        results = rows("clearance")
        self.assertEqual(len(results),len(old)*6)
        for method in ("knn","ik"):
            for level in ("center","via","top"):
                self.assertEqual({x["seed"] for x in pick(results,method=method,level=level)},old)
        base = pick(results,method="knn",level="center")
        self.assertTrue(all(r["status"]=="path" and float(r["lower_mm"])<=float(r["bound_mm"])
                            and 0<=int(r["step"])<=1800 for r in base))

    def test_reach_pairing(self):
        data = rows("stable_reach")
        validation = rows("path_validation")
        self.assertTrue({r["seed"] for r in validation}.isdisjoint(r["seed"] for r in data))
        self.assertEqual(len(validation),80)
        self.assertEqual(len(data),200)
        method,level = meta("stable_reach")["selected"]
        for name in ("cup","bottle"):
            self.assertGreaterEqual(len(pick(validation,method=method,level=level,name=name,status="clear")),9)
        for s in rows("stable_summary"):
            group = pick(data,version=s["version"],name=s["name"])
            self.assertEqual(len(group),20)
            for k in ("command","success","center_success","wrong","collision"):
                self.assertEqual(int(s[k]),sum(int(x[k]) for x in group))
        for seed in {r["seed"] for r in data}:
            pair = pick(data,seed=seed)
            self.assertEqual(len(pair),2)
            self.assertEqual({r["version"] for r in pair},{"base","candidate"})
            for r in pair:
                self.assertEqual(int(r["command"]),int(r["status"]=="clear"))
                if r["level"]=="center":
                    self.assertEqual(r["success"],r["center_success"])
                if int(r["success"]):
                    self.assertEqual(int(r["wrong"])+int(r["collision"]),0)
                    self.assertLessEqual(float(r["shift_mm"]),2)
                    self.assertLessEqual(float(r["objective_dz_mm"]),15)
                    self.assertLessEqual(float(r["final_xy_mm"]),20)
                    self.assertGreaterEqual(float(r["gap_mm"]),30)

    def test_pitch_and_visibility(self):
        record = meta("pitch")
        self.assertEqual(record["source"], digest(SRC/"phase09_pitch.py"))
        self.assertEqual(record["previous"], digest(DATA/"stable_reach.json"))
        self.assertEqual(record["csv"], digest(DATA/"pitch.csv"))
        self.assertEqual(record["visibility"], digest(DATA/"pen_visibility.csv"))
        val = pick(rows("pitch"),split="validation")
        test = pick(rows("pitch"),split="test")
        self.assertTrue({r["seed"] for r in val}.isdisjoint(r["seed"] for r in test))
        eligible = [(x["method"],int(x["bank"])) for x in val if x["status"]=="clear"
                    and float(x["goal_fk_mm"])<=5]
        self.assertEqual([list(p) for p in set(eligible) if eligible.count(p)>=9],[record["selected"]])
        self.assertEqual(len(test),40)
        for seed in {x["seed"] for x in test}:
            pair = pick(test,seed=seed)
            self.assertEqual({x["pitch"] for x in pair},{"0.16","0.44"})
            self.assertTrue(all(x["method"]=="knn" for x in pair))
        self.assertEqual(sum(int(r["command"]) for r in test)*90,record["frames"])
        pen = pick(rows("stable_reach"),name="pen",version="candidate")
        self.assertEqual({(r["seed"],r["status"]) for r in pen},
                         {(r["seed"],r["status"]) for r in rows("pen_visibility")})
        for r in rows("pen_visibility"):
            self.assertEqual(int(r["full"])-int(r["visible"]),int(r["hidden_pixels"]))

    def test_observer_timing(self):
        data, report = rows("observe_cost"),meta("observe_cost")
        self.assertEqual(len(data),204)
        for seed in {r["seed"] for r in data}:
            a,b = pick(data,seed=seed)
            self.assertNotEqual(a["mode"],b["mode"])
            self.assertEqual((a["status"],a["chosen"]),(b["status"],b["chosen"]))
            self.assertEqual(a["matched"],"1")
        for mode in ("rgb_depth","depth"):
            v = [float(r["observation_ms"]) for r in pick(data,mode=mode)]
            np.testing.assert_allclose(np.percentile(v,[50,95]),report[mode]["observation_ms"])
        self.assertEqual(report["equal"],report["pairs"])
        self.assertEqual(report["passes"],report["depth"]["observation_ms"][1]<=.8*report["rgb_depth"]["observation_ms"][1])


@unittest.skipUnless(importlib.util.find_spec("cv2"),"Install OpenCV for interface checks")
class PlannerContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(SRC))
        try:
            import phase09_stable_reach as stable
            cls.api = stable
        finally:
            sys.path.pop(0)

    def test_lock_and_abstain(self):
        records = rows("path_validation")
        for row in records:
            if row["status"]=="clear":
                row["goal_fk_mm"] = float(row["goal_fk_mm"])
        self.assertEqual(list(self.api.lock(records)),meta("stable_reach")["selected"])
        self.assertIsNone(self.api.lock([r for r in records if r["name"]!="cup"]))

    def test_intermediate_and_final_are_independent(self):
        obj = SimpleNamespace(position=np.array([.2,.1,.03]),top=np.array([.2,.1,.06]))
        points = self.api.paths.waypoints
        self.assertEqual(points(obj,"center")[0][2],.135)
        np.testing.assert_allclose(points(obj,"via")[1],points(obj,"center")[1])
        np.testing.assert_allclose(points(obj,"via")[0],points(obj,"top")[0])
        np.testing.assert_allclose(points(obj,"top")[1],[.2,.1,.11])
        obj.top[2] = .2
        self.assertEqual(self.api.plan(None,obj,"ik","final")[1],"via_below_goal")
