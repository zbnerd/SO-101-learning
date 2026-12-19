"""9r held-out applicability and receipt checks. No optimization or simulation."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_adapt_matched_gate import DEVELOPMENT,NEW,PAIR,RISK,freeze
from phase09_adapt_matched_replica import METHODS,screen
from phase09_adapt_matched_archive import V4,load
from phase09_adapt_archive import OUT,read


def fixture(methods):
    rows = []
    for s in DEVELOPMENT:
        for name in methods:
            r = dict(seed=s,policy=name,complete=int(s==DEVELOPMENT[0]),sha256="trace")
            r.update({k:str(s) for k in PAIR})
            r.update({k:0 for k in RISK})
            rows.append(r)
    return rows


class Eligibility(unittest.TestCase):
    def test_guards(self):
        rows = fixture(METHODS)
        self.assertEqual(screen(rows)["eligible"],list(METHODS))
        for key in RISK:
            with self.subTest(key=key):
                rows[-1][key] = 1
                self.assertEqual(screen(rows)["eligible"],[METHODS[0]])
                rows[-1][key] = 0
        rows[0]["complete"] = 0
        self.assertEqual(screen(rows)["eligible"],[METHODS[1]])
        with self.assertRaises(ValueError):
            screen(rows[:-1]+[rows[0]])
        rows[-1]["close_prefix"] = "changed"
        with self.assertRaises(ValueError):
            screen(rows)

    def test_replication_failure_is_retained(self):
        all_models = ("full_5","mix_5","scratch_17","full_17")
        rows = fixture(all_models)
        scores = [dict(label=k,same_metrics=True) for k in all_models[:2]]
        old = {k:{str(s):"trace" for s in DEVELOPMENT} for k in all_models[:2]}
        self.assertEqual(freeze(rows,scores,old)["eligible"],list(all_models))
        scores[0]["same_metrics"] = False
        rows[1]["sha256"] = "changed"
        self.assertEqual(freeze(rows,scores,old)["eligible"],list(all_models[2:]))
        rows[3]["collision"] = 1
        self.assertEqual(freeze(rows,scores,old)["eligible"],["scratch_17"])


class Measured(unittest.TestCase):
    def test_training_seed_replicates(self):
        from phase09_adapt_matched_repeats import collect,BASE
        rows = collect()
        self.assertEqual(len(rows),90)
        by_seed = read(OUT/"matched_by_seed.csv")
        self.assertEqual(len(by_seed),3*len(BASE))
        restored = {x["mode"]:x["sha256"] for x in json.loads((OUT/"factor.json").read_text())}
        full, = [r for r in by_seed if r["model"]=="full_5" and r["seed"]=="43"]
        self.assertEqual(full["model_sha256"],restored["full"])
        self.assertEqual(full["fit_s"],"")
        jaw = read(OUT/"matched_seed_jaw.csv")
        self.assertEqual(len(jaw),len(rows))
        for record in by_seed:
            trial = [r for r in jaw if r["model"]==record["model"] and r["seed"]==record["seed"]]
            self.assertEqual({int(r["scene_seed"]) for r in trial},set(DEVELOPMENT))
            self.assertEqual(sum(int(r["commands"]) for r in trial),int(record["applied"]))
            self.assertEqual(sum(r["commands"]=="50" for r in trial),int(record["jaw50"]))
        for r in read(OUT/"matched_seed_estimates.csv"):
            fld = r["field"]
            def series(k):
                return np.array([int(rec[fld])/6 for rec in by_seed if rec["model"]==k])
            x = series(r["model"])
            if r["baseline"]:
                x -= series(r["baseline"])
            self.assertAlmostEqual(float(r["mean"]),x.mean())
            self.assertAlmostEqual(float(r["sd"]),x.std(ddof=1))

    def test_original_archive(self):
        tracks = load()
        self.assertEqual(len([k for k in tracks if k[1] in DEVELOPMENT]),24)
        self.assertTrue(all(k[2]!="scratch_5" for k in tracks))
        scores = read(OUT/"matched_scores.csv")
        self.assertEqual(len(scores),5)
        self.assertEqual(len(read(OUT/"matched_curves.csv")),5*48)
        self.assertEqual({int(s["synthetic_rows"]) for s in scores},{768})
        self.assertTrue(all(int(s["extra_real_rows"])==(384 if s["mode"]=="mix" else 0) for s in scores))
        self.assertEqual(len(read(OUT/"matched_new.csv"))%len(NEW),0)

    def test_replica_archive(self):
        receipt = json.loads((OUT/"matched_repeat_run.json").read_text())
        self.assertEqual(receipt["source"],V4)
        self.assertEqual(receipt["version"],4)
        traces = load(True)
        self.assertEqual(len([k for k in traces if k[1] in DEVELOPMENT]),12)
        self.assertEqual(len(read(OUT/"matched_repeat_curves.csv")),3*48)
        identity = read(OUT/"matched_reproduction.csv")
        self.assertEqual(len(identity),24)
        self.assertTrue(all(np.isfinite(float(r["max_jaw_delta_rad"])) for r in identity))

    def test_weights_and_trajectory_diagnostics(self):
        v3 = {r["mode"]:r for r in read(OUT/"matched_scores.csv") if r["size"]=="5"}
        v4 = read(OUT/"matched_repeat_scores.csv")
        self.assertEqual(len(v4),3)
        for row in v4:
            reference = v3[row["mode"]]
            self.assertEqual(reference["v1_sha256"],row["v1_sha256"])
            self.assertEqual(reference["timing_normalized_sha256"],row["timing_normalized_sha256"])
            self.assertNotEqual(row["sha256"],row["v1_sha256"])
            self.assertNotEqual(row["all_metadata_normalized_sha256"],row["v1_sha256"])
        v3_traces = {(r["policy"],r["seed"]):r["sha256"] for r in read(OUT/"matched_dev.csv")}
        for row in read(OUT/"matched_repeat_dev.csv"):
            key = row["policy"].removeprefix("replica_"),row["seed"]
            self.assertEqual(v3_traces[key],row["sha256"])

    def test_held_out(self):
        tracks = {**load(),**load(True)}
        new = {k:d for k,d in tracks.items() if k[1] in NEW}
        self.assertEqual({k[1] for k in new},set(NEW))
        self.assertEqual(len({d["meta"]["scene"] for d in new.values()}),24)
        names = {k[2] for k in new}
        for s in NEW:
            line = [d["meta"] for k,d in new.items() if k[1]==s]
            self.assertEqual({r["policy"] for r in line},names)
            for f in PAIR:
                self.assertEqual(len({r.get(f) or "" for r in line}),1)
        for item in read(OUT/"matched_new_rates.csv"):
            self.assertEqual(int(item["episodes"]),24)
            rows = [d["meta"] for k,d in new.items() if k[2]==item["policy"]]
            self.assertEqual(sum(r["shape"]=="round_bin" for r in rows),12)
            for field in ("complete","hold","strict_complete","first"):
                self.assertEqual(int(item[field]),sum(int(r[field]) for r in rows))
        for pair in read(OUT/"matched_pairs.csv"):
            self.assertEqual(sum(int(pair[f]) for f in ("both","neither","gained","lost")),len(NEW))
            self.assertAlmostEqual(float(pair["delta_pp"]),(int(pair["gained"])-int(pair["lost"]))*100/len(NEW))


if __name__=="__main__":
    unittest.main()
