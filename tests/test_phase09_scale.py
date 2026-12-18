"""Offline contracts for archived 9n measurements and 9o scene projections."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"research"))
from phase09_randomized import HISTORICAL, RESERVED, PICK, archived, geometry
from phase09_scale_viewer import export, load, times
from phase09_scale_test import FIRST, COUNT, KINDS, SIZES

DATA = ROOT/"results/phase09-scale-v1"
KEYS = {f"{k}_{n}" for k in KINDS for n in SIZES}
SEEDS = set(range(FIRST, FIRST+COUNT))


def rows(name):
    with (DATA/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


class Scale(unittest.TestCase):
    def test_saved_weights_and_reproduction(self):
        t = json.loads((DATA/"training.json").read_text())
        splits = json.loads((ROOT/"results/phase09-compare-v1/splits.json").read_text())
        self.assertEqual(t["split_summary"],splits)
        self.assertEqual(set(t["runs"]),KEYS)
        runs = json.loads((DATA/"runs.json").read_text())["versions"]
        self.assertEqual(len({v["id"] for v in runs}),12)
        self.assertTrue(all(v["is_private"] and v["status"]=="COMPLETE" for v in runs))
        gpu, = [v for v in runs if v["enable_gpu"]]
        self.assertEqual(gpu["version"],2)
        self.assertEqual(gpu["outputs"]["scale_gpu.json"],t["source_sha256"])
        for v in runs:
            for name, sha in v["outputs"].items():
                if name.endswith(".csv") or name=="alarm.json":
                    self.assertEqual(hashlib.sha256((DATA/name).read_bytes()).hexdigest(),sha)
        checks = rows("check_trials")
        self.assertEqual(len(checks),12)
        for k, run in t["runs"].items():
            n = k.split("_")[1]
            self.assertEqual(len(run["workers"]),2)
            self.assertTrue(all(x["identical"] and "T4" in x["name"] for x in run["workers"]))
            self.assertEqual(sum(x["rows"] for x in run["workers"]),
                             splits[n]["train_frames"]*len(run["curve"]))
            self.assertEqual(run["curve"][run["epoch"]-1]["validation_rad"],
                             min(c["validation_rad"] for c in run["curve"]))
            trials = [r for r in checks if r["key"]==k]
            self.assertEqual({r["control"] for r in trials},{"linear","hold"})
            for r in trials:
                self.assertEqual(r["sha256"],gpu["outputs"][k+".pt"])
                self.assertLess(float(r["max_difference_rad"]),1.e-5)
                self.assertEqual((r["points"],r["applied"],r["same"]),("24","400","True"))

    def test_paired_rollouts(self):
        classic = {int(x["seed"]):x for x in rows("scale_classic")}
        self.assertEqual(set(classic),SEEDS)
        self.assertEqual(sum(int(x["complete"]) for x in classic.values()),29)
        self.assertEqual(classic[2951029]["commands"],"0")
        rgb = {}
        for k in KEYS:
            trials = rows(k+"_trials")
            records = {(int(r["seed"]),r["control"],r["mode"]):r for r in trials}
            self.assertEqual(len(records),len(trials))
            self.assertEqual(len(records),4*COUNT)
            for seed in SEEDS:
                pair = []
                for control in ("hold","linear"):
                    guard,raw = [records[seed,control,m] for m in ("guard","raw")]
                    self.assertLessEqual(int(guard["steps"]),int(raw["steps"]))
                    for r in (guard,raw):
                        self.assertEqual(r["key"],k)
                        self.assertEqual(r["initial"],classic[seed]["initial"])
                        self.assertEqual(r["shape"],classic[seed]["shape"])
                        self.assertEqual(rgb.setdefault(seed,r["first_rgb"]),r["first_rgb"])
                        pair.append(r["first_target"])
                        self.assertIn(int(r["steps"])-20*int(r["frames"]),range(21))
                        outcomes = [int(r[m]) for m in ["bilateral","lift","hold","placed","complete"]]
                        self.assertEqual(outcomes,sorted(outcomes,reverse=True))
                self.assertEqual(len(set(pair)),1)
            for s in (v for v in rows("summary") if v["key"]==k):
                a = [r for r in trials if r["mode"]==s["mode"] and r["control"]==s["control"]
                     and s["shape"] in ("all",r["shape"])]
                self.assertEqual(len(a),int(s["n"]))
                for col in ("complete","bilateral","lift","hold","placed"):
                    self.assertEqual(sum(int(r[col]) for r in a),int(s[col]))

    def test_withdrawal(self):
        data = rows("scale_shadow")
        self.assertEqual([int(r["seed"]) for r in data if not int(r["frames"])],[2930002])
        for k in KEYS | {"expert","persistence"}:
            actual = [r for r in data if r["key"]==k]
            self.assertEqual({int(r["seed"]) for r in actual},{2930000,2930001,2930003})
            for r in actual:
                self.assertEqual(int(r["frames"]),108)
                v,a,j = [float(r[f]) for f in ("speed","accel","jerk")]
                self.assertEqual(bool(int(r["rate_ok"])),v<=2.01 and a<=6.1 and j<=80)

    def test_alarm_geometry_matches_kaggle(self):
        viewer = json.loads((DATA/"viewer.json").read_text())
        alarm = json.loads((DATA/"alarm.json").read_text())
        for key, expected in (("act_100","robot_table"),("bc_100","self")):
            r = next(p for p in load() if p["label"]==key)
            a = alarm[key]
            self.assertEqual((a["initial"],a["steps"]),(r["initial"],r["substeps"]))
            self.assertEqual(viewer["archived_pairs"][key],expected)
            for condition in ("cached","before","before_rounded","after","after_rounded"):
                self.assertEqual(a[condition]["pairs"],expected)
            np.testing.assert_allclose(viewer["table_gaps_mm"][key],
                                       a["after_rounded"]["table_gaps_mm"],rtol=0,atol=1.e-8)
        self.assertIn("robot+table",viewer["terminal_geometry"]["act_100"])
        self.assertIn("robot+robot",viewer["terminal_geometry"]["bc_100"])

    def test_replay_and_export(self):
        check = rows("display_check")
        with TemporaryDirectory() as folder:
            for p in load():
                name = p["label"]
                source = rows("scale_classic" if name=="classic" else name+"_trials")
                a = [r for r in source if int(r["seed"])==FIRST and r.get("control","linear")=="linear"]
                if name!="classic":
                    for r in a:
                        b, = [v for v in check if v["key"]==name and v["mode"]==r["mode"]]
                        for col in ("initial","first_rgb","first_target","steps","stop","frames","hold",
                                    "bilateral","lift","placed","complete","terminal_pairs","closest_mm"):
                            self.assertEqual(r[col],b[col],(name,col))
                r, = [v for v in a if v["mode"] in {"raw","fsm"}]
                self.assertEqual((r["initial"],r["stop"]),(p["initial"],p["stop"]))
                self.assertEqual(int(r.get("commands") or r["steps"]),p["substeps"])
                self.assertAlmostEqual(times(p)[-1],float(r["sim_s"]))
                self.assertEqual(len(p["pose"]),len(p["phase"]))
                csvfile = export(p,Path(folder))
                with csvfile.open() as f:
                    out = list(csv.DictReader(f))
                self.assertEqual(len(out),len(p["pose"]))
                self.assertEqual(out[-1]["state"],r["stop"])
                self.assertEqual(float(out[-1]["cube_z"]),p["pose"][-1][8]/p["scale"])


class Layouts(unittest.TestCase):
    def test_against_original_circular_viewer(self):
        for policy in (*KINDS, "hybrid"):
            file = ROOT/f"figures/phase09/{policy}_plot.json.gz"
            original = json.loads(gzip.decompress(file.read_bytes()))
            info = original["results"]
            self.assertEqual(info["bin_radius"],.100)
            self.assertEqual(len(info["episodes"]),5)
            for ep, frames in zip(info["episodes"],original["curves"],strict=True):
                s = ep["scene"]
                layout = archived(s["seed"],cube_only=False)
                self.assertEqual(layout.bin_pose, (*s["bin_xy"],s["bin_yaw"]))
                self.assertEqual([k[0] for k in layout.items],info["items"])
                for j,(_,x,y,yaw) in enumerate(layout.items):
                    pose = frames[0][6+7*j:13+7*j]
                    np.testing.assert_allclose([pose[i] for i in (0,1,3,6)],
                        [x,y,np.cos(yaw/2),np.sin(yaw/2)],rtol=0,atol=1.e-6)

    def test_displacements_are_only_xy(self):
        with (ROOT/"results/phase09-randomized-plan/historical.csv").open() as f:
            actual = list(csv.DictReader(f))
        for expected, saved in zip(geometry(),actual,strict=True):
            self.assertEqual(expected,{k:float(v) for k,v in saved.items()})
            self.assertAlmostEqual(expected["cube_to_bin_mm"],np.hypot(
                expected["cube_x_mm"]-expected["bin_x_mm"],expected["cube_y_mm"]-expected["bin_y_mm"]))

    def test_restore_from_archive_without_oracle_targets(self):
        saved = json.loads(PICK.read_text())["episodes"]
        self.assertEqual(tuple(x["scene"]["seed"] for x in saved),HISTORICAL)
        for rec in saved:
            a = rec["scene"]
            single = archived(a["seed"],cube_only=True)
            multi = archived(a["seed"],cube_only=False)
            self.assertEqual(single.items,(multi.items[1],))
            self.assertEqual(single.items[0][0],"block")
            self.assertEqual(single.bin_pose,multi.bin_pose)
            self.assertEqual(multi.bin_pose,(*a["bin_xy"],a["bin_yaw"]))
            self.assertEqual(set(vars(multi)),{"seed","items","bin_pose"})
            for (_,x,y,yaw),xy in zip(multi.items,a["objects_xy"],strict=True):
                self.assertEqual([x,y],xy)
                self.assertAlmostEqual(yaw,np.arctan2(y,x))

    def test_final_seeds_not_used_for_regression(self):
        self.assertEqual(len(RESERVED),100)
        self.assertTrue(SEEDS.isdisjoint(RESERVED))
        self.assertTrue(set(HISTORICAL).isdisjoint(RESERVED))
        with self.assertRaises(ValueError):
            archived(RESERVED[0],cube_only=True)
