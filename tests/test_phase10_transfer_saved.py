"""Check the actual v2 results, paired contrasts and provenance without loading weights."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_adapt_archive import source
from phase09_gates_cpu import read
from phase10_rpl_live import field,receipt,OUT,load
from phase10_rpl_generalize import interval,pair,BASE,validate_cases


class SavedTransfer(unittest.TestCase):
    def test_readonly_versions(self):
        with tempfile.TemporaryDirectory() as root:
            for key,job in (("receipt-v2",receipt),("field-v2",lambda p:field(p,2))):
                folder=Path(root)/key
                job(folder)
                m,cells=source(folder)
                self.assertIn("geekdele/so101-rpl-sim2real/2",m["kernel_sources"])
                self.assertTrue(m["is_private"] and not m["enable_gpu"])
                info=load(OUT/key/"run.json")
                self.assertEqual(info["source"],sha256(json.dumps(cells).encode()).hexdigest())

    def test_per_stage_recovery(self):
        curve=read(BASE/"curve.csv")
        self.assertEqual(len(curve),36)
        saved=load(BASE/"saved.json")
        self.assertEqual(sum(r["steps"] for r in saved["metrics"]),3168)
        audit=load(OUT/"receipt-v2/receipt.json")
        results=load(OUT/"field-v2/field.json")
        for m in audit["models"]:
            self.assertEqual(m["files"]["final.pt"],results["sha256"][m["model"][-1]])
            stage=[r for r in curve if r["model"]==m["model"]]
            self.assertEqual(m["best_epoch"],int(max(stage,key=lambda r:float(r["plastic_bin_mask_ap"]))["epoch"]))
            self.assertEqual(max(r["step"] for r in m["slots"]),int(stage[-1]["step"]))
            self.assertTrue(m["ddp"] and m["t4_mentions"]>=2)
            self.assertTrue(all(r["rng_ranks"]==2 and r["optimizer_states"]>0 for r in m["slots"]))

    def test_pairing(self):
        with self.assertRaises(ValueError):
            pair({0:1},{1:1})
        p=pair({i:0 for i in range(5)},{i:1 for i in range(5)})
        self.assertEqual((p["gain"],p["loss"],p["exact_p"]),(5,0,.0625))
        self.assertEqual(pair({0:1},{0:1})["exact_p"],1)
        self.assertAlmostEqual(interval(0,20)[0],0.)
        self.assertAlmostEqual(interval(20,20)[1],1.)

    def test_paired_inputs(self):
        rows=read(OUT/"field-v2/field.csv")
        validate_cases(rows)
        neg=next(i for i,r in enumerate(rows) if r["present"]=="0")
        for key,value in (("mask_px","55"),("group","different"),("uid","unpaired-0"),
                          ("false_alarm",str(1-int(rows[neg]["false_alarm"])))):
            changed=rows.copy()
            changed[neg]=dict(rows[neg],**{key:value})
            with self.assertRaises(ValueError):
                validate_cases(changed)

    def test_all_denominators(self):
        rows=read(OUT/"field-v2/field.csv")
        self.assertEqual(len(rows),6*304)
        for item in read(BASE/"scores.csv"):
            cohort=[r for r in rows if r["stage"]==item["stage"] and item["domain"] in (r["domain"],r["shape"],r["group"])]
            self.assertEqual(sum(int(r["present"]) for r in cohort),int(item["n"]))
            self.assertEqual(sum(int(r["hit"]) for r in cohort),int(item["hits"]))
        for r in read(BASE/"paired.csv"):
            self.assertEqual(sum(int(r[k]) for k in ("retained","loss","gain","failed")),int(r["n"]))
            self.assertTrue(float(r["exact_p"])<=float(r["holm_p"])<=1.)
