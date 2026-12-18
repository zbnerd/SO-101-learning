"""9r split, delegation, and recorded-frame checks. No fitting or local physics rollouts."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_adapt_design import (BATCH, SEEDS, SIZES, UPDATES, covered, design,
                                 nominated, schedule, screen)
from phase09_adapt_selection import WINNER, TRANSFER
from phase09_adapt_archive import load, read, OUT
from phase09_adapt_eligibility import scope
from phase09_payload_protocol import fingerprint,old


class Design(unittest.TestCase):
    def test_exposure(self):
        streams = [schedule(85285,s) for s in SEEDS]
        for stream in streams:
            self.assertEqual(stream.shape,(UPDATES,BATCH))
            self.assertEqual(set(stream.ravel()),set(range(85285)))
            self.assertEqual(len(set(stream[:,:64].ravel()[:1000])),1000)
        self.assertFalse(np.array_equal(streams[0],streams[1]))
        self.assertTrue(np.array_equal(streams[0],schedule(85285,SEEDS[0])))
        with self.assertRaises(ValueError):
            schedule(0,1)

    def test_coverage(self):
        ends = np.array([17,27,29,99,135])
        draw = covered(ends,43,32)
        self.assertEqual(set(np.searchsorted(ends,draw)),set(range(len(ends))))
        np.testing.assert_array_equal(draw,covered(ends,43,32))
        with self.assertRaises(ValueError):
            covered(ends,43,4)

    def test_no_replicate_selection(self):
        jobs = list(design(WINNER,TRANSFER,TRANSFER))
        self.assertEqual(len(set(jobs)),40)
        pool = [dict(kind=k,size=n,seed=s,mode=m,close_f1=s/100,false_close=0,jaw_deg=0)
                for n,k,s,m in jobs]
        self.assertEqual([row["seed"] for row in nominated(pool,WINNER)],[43,43])
        self.assertEqual([row["size"] for row in nominated(pool,WINNER)],[5,5])
        with self.assertRaises(ValueError):
            screen([])

    def test_gpu_receipt(self):
        # Contract fixtures only. Neither weights nor a GPU process are needed here.
        split = {}
        for n in SIZES:
            p = dict(train=list(range(n)),validation=list(range(100,113)),source="fixture")
            digest = hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
            split[str(n)] = dict(**p,train_frames=n,split_sha256=digest)
        def devices():
            return [dict(rank=r,same=True,device="test T4",peak_mib=1,rows=UPDATES*BATCH//2)
                    for r in (0,1)]
        runs = [dict(kind=k,size=n,seed=s,mode=m,close_f1=0,false_close=0,jaw_deg=0,seen=n,
                     workers=devices(),split=split[str(n)]["split_sha256"],sha256="0"*64,
                     name=f"{k}_{m}_{n}_{s}") for n,k,s,m in design(WINNER,TRANSFER,TRANSFER)]
        doc = dict(winner=WINNER,transfer=TRANSFER,batch=BATCH,updates=UPDATES,splits=split,
                   runs=runs,rollout=nominated(runs,WINNER))
        self.assertEqual(len(scope(doc)),22)
        self.assertEqual(sum(role=="jaw" for _,role in scope(doc)),16)
        with self.assertRaises(ValueError):
            scope(dict(doc,runs=runs[:-1]))
        with self.assertRaises(ValueError):
            scope(dict(doc,rollout=runs[-2:]))
        runs[0]["workers"][1]["same"]=False
        with self.assertRaises(ValueError):
            scope(doc)


class Measurements(unittest.TestCase):
    def test_private_save_only(self):
        doc = json.loads((OUT/"runs.json").read_text())
        for key in ("pilot","efficiency","gpu"):
            self.assertTrue(doc[key]["private"])
            self.assertEqual(doc[key]["gpu"],key=="gpu")
        self.assertEqual(doc["gpu"]["machine"],"NvidiaTeslaT4")
        self.assertTrue(doc["gpu"]["no_run"])
        self.assertEqual(doc["gpu"]["outputs"],{})
        self.assertEqual((doc["pilot"]["version"],doc["efficiency"]["version"]),(1,2))

    def test_layout_hashes(self):
        prior = {r["scene"] for r in read(OUT.parent/"phase09-payload-v1"/"trials.csv")}
        experts = OUT.parent/"phase09-compare-v1"
        development = read(OUT/"trials.csv")
        fingerprints = {}
        for rows in [read(experts/f"expert_{name}.csv") for name in
                     ("train_a","train_b","validation")]+[development]:
            for item in rows:
                seed = int(item["seed"])
                with patch.dict(old.START,{"narrow":seed}):
                    scene = old.layout("narrow",seed)
                self.assertEqual(item["shape"],scene.shape)
                stamp = fingerprint(scene)
                if "scene" in item:
                    self.assertEqual(item["scene"],stamp)
                self.assertNotIn(stamp,prior)
                self.assertEqual(fingerprints.setdefault(stamp,seed),seed)

    def test_pilot(self):
        pilot = json.loads((OUT/"pilot.json").read_text())
        split = pilot["sim"]
        self.assertEqual(len(split["train"]),5)
        self.assertEqual(len(split["validation"]),13)
        self.assertTrue(set(split["train"]).isdisjoint(split["validation"]))
        self.assertEqual(split["validation_frames"],11053)
        scores = read(OUT/"pilot.csv")
        self.assertEqual(screen(scores),(WINNER,TRANSFER))
        self.assertEqual(len(read(OUT/"curve.csv")),18*48)
        for item in read(OUT.parent/"phase09-source-audit-v1"/"lineage.csv"):
            result = pilot["models"][item["model"]]
            self.assertEqual(item["real"],result["real"]["sha256"])
            self.assertEqual(item["synth"],result["synthetic"])

    def test_replay(self):
        tracks = load()
        self.assertEqual(len(tracks),42)
        self.check_actions(tracks,read(OUT/"steps.csv"))

    def check_actions(self,trials,steps):
        for (_,_,k),trial in trials.items():
            row = trial["meta"]
            if k=="classical":
                self.assertEqual(row["learned"],"0")
                continue
            decisions = [v for v in steps if v["track"]==row["track"]]
            self.assertEqual(sum(int(v["applied"]) for v in decisions),int(row["learned"]))
            self.assertTrue(all(v["stage"]=="close" for v in decisions))
            for v in decisions:
                if int(v["applied"]):
                    self.assertEqual(v["decision"],"clear")
                    self.assertAlmostEqual(float(v["jaw_cmd"]),trial["command"][int(v["frame"]),5],places=5)

    def test_factorial_replay(self):
        trials = load("factor")
        self.assertEqual(len(trials),18)
        self.check_actions(trials,read(OUT/"factor_steps.csv"))
        pilot = load()
        for key,trial in trials.items():
            if key[2]=="classical":
                for field in ("command","cube","q","state"):
                    np.testing.assert_array_equal(trial[field],pilot[key][field])
        full = next(r for r in read(OUT/"pilot.csv") if r["kind"]=="diffusion" and r["mode"]=="full")
        repeat = next(r for r in json.loads((OUT/"factor.json").read_text()) if r["mode"]=="full")
        for field in ("tp","fp","fn","tn","jaw_deg","rmse_deg"):
            self.assertAlmostEqual(float(full[field]),repeat[field],places=6)

    def test_probes(self):
        for source in ("factor","prefix"):
            rows = read(OUT/(source+"_probe.csv"))
            self.assertEqual(len(rows),6)
            self.assertEqual(len({(r["points"],r["positive"]) for r in rows}),1)
            for mode in {r["mode"] for r in rows}:
                self.assertEqual({r["change"] for r in rows if r["mode"]==mode},
                                 {"normal","black","no_history"})
            for r in rows:
                if r["change"]=="normal":
                    self.assertEqual(float(r["jaw_shift_deg"]),0)
                self.assertEqual(int(r["tp"])+int(r["fp"]),int(r["closed"]))

    def test_sample_efficiency(self):
        corpus = json.loads((OUT/"prefix.json").read_text())
        previous = []
        valid = []
        for n in SIZES:
            split = corpus["split"][str(n)]
            self.assertEqual(len(split["train"]),n)
            self.assertEqual(split["train"][:len(previous)],previous)
            self.assertTrue(set(split["train"]).isdisjoint(split["validation"]))
            self.assertEqual(split["validation"],valid or split["validation"])
            previous,valid = split["train"],split["validation"]
        rows = read(OUT/"prefix.csv")
        self.assertEqual(len(rows),36)
        self.assertEqual(len(read(OUT/"loss.csv")),36*48)
        self.assertEqual(len(read(OUT/"factor_curve.csv")),2*48)
        self.assertEqual({r["fk_n"] for r in rows},{"173"})
        self.assertTrue(all(0<=int(r["limits"])<=173 for r in rows))
        self.assertTrue(all(int(r["seen"])>=int(r["size"]) for r in rows))
        for n in SIZES:
            for seed in SEEDS:
                pair = [r for r in rows if int(r["size"])==n and int(r["seed"])==seed]
                self.assertEqual({r["mode"] for r in pair},{"scratch",TRANSFER[WINNER]})
                self.assertEqual(len({r["stream"] for r in pair}),1)
                self.assertEqual({r["samples"] for r in pair},{"768"})

        estimates = read(OUT/"paired.csv")
        self.assertEqual(len(estimates),4*len(SIZES))
        for item in estimates:
            at_size = [r for r in rows if r["size"]==item["size"]]
            def mean(mode):
                return np.mean([float(r[item["field"]]) for r in at_size if r["mode"]==mode])
            self.assertAlmostEqual(float(item["transfer_minus_scratch"]),
                                   mean(TRANSFER[WINNER])-mean("scratch"))

    def test_paired_replay(self):
        controls = read(OUT/"trials.csv")
        for label,source in (("handoff",controls),("factor",controls+read(OUT/"factor_trials.csv"))):
            for row in read(OUT/(label+"_changes.csv")):
                field = row["event"]
                def successes(policy):
                    return {r["seed"] for r in source if r["policy"]==policy and int(r[field])}
                a,b = successes(row["reference"]),successes(row["candidate"])
                self.assertEqual(int(row["gained"]),len(b-a))
                self.assertEqual(int(row["lost"]),len(a-b))


if __name__=="__main__":
    unittest.main()
