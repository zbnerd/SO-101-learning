"""Historical receipt integrity and denominator checks. No sensor or weight files required."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_extend_audit_notebook import build
from phase09_extend_receipt import OUT
from phase09_extend_spec import admission, cases


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


class ExpertFiles(unittest.TestCase):
    def test_sampler_metrics(self):
        receipt = json.loads((OUT/"sampler_receipt.json").read_text())
        for filename,digest in receipt["outputs"].items():
            self.assertEqual(sha256((OUT/filename).read_bytes()).hexdigest(),digest)
        card = json.loads((OUT/"sampler.json").read_text())
        self.assertEqual(card["weights"],json.loads((OUT/"gpu_notebook.json").read_text())["plan"]["reuse"])
        models = {m for by_file in card["weights"].values() for m in by_file}
        scores,times = read("sampler_scores.csv"),read("sampler_latency.csv")
        self.assertEqual((card["validation_episodes"],card["points"],len(scores)),(13,686,40))
        self.assertEqual(Counter(r["model"] for r in scores),Counter({m:10 for m in models}))
        self.assertEqual(len({(r["model"],r["sampler"],r["application"]) for r in scores}),40)
        for row in scores:
            self.assertEqual(int(row["tp"])+int(row["fn"]),33)
            self.assertEqual(int(row["fp"])+int(row["tn"]),653)
            self.assertAlmostEqual(float(row["false_close"]),int(row["fp"])/653)
        self.assertEqual(len(times),16)
        self.assertEqual({(r["model"],r["sampler"]) for r in times},
                         {(m,s) for m in models for s in ("DDIM4","DDIM8","DDIM16","DDPM32")})
        self.assertTrue(all(int(r["observations"])==48 and float(r["median_ms"])>0 for r in times))

    def test_denom_and_receipt(self):
        info = json.loads((OUT/"data_receipt.json").read_text())
        self.assertEqual(info["status"],"ERROR")
        self.assertEqual(info["missing"],"extend_data.json")
        for filename,digest in info["outputs"].items():
            self.assertEqual(sha256((OUT/filename).read_bytes()).hexdigest(),digest)
        data = read("attempts.csv")
        self.assertEqual(len(data),48)
        self.assertEqual({(r["group"],int(r["seed"])) for r in data},set(cases()))
        self.assertEqual(len({r["initial"] for r in data}),48)
        self.assertEqual(Counter(admission(r) for r in data),
                         Counter(normal=10,recovery=4,quality_hold=1,failure=33))
        self.assertEqual(sum(int(r["complete"]) for r in data),15)
        self.assertEqual(sum(int(r["strict_complete"]) for r in data),14)
        self.assertTrue(all(r["category"]==admission(r) for r in data))
        self.assertEqual(sum(int(r["commands"]) for r in data if r["file"]),239100)
        normal,recovery = read("extend_normal.csv"),read("extend_recovery.csv")
        self.assertEqual(len({r["sha256"] for r in normal+recovery}),14)
        self.assertTrue(all(r["accepted"]=="0" for r in recovery))
        self.assertEqual({r["seed"] for r in normal},{r["seed"] for r in data if r["accepted"]=="1"})

    def test_audit_uses_original_kernel_only(self):
        with TemporaryDirectory() as folder:
            build(Path(folder))
            meta = json.loads((Path(folder)/"kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"] and not meta["enable_internet"] and not meta["enable_gpu"])
            self.assertEqual(meta["kernel_sources"],["geekdele/so101-phase09-extend-data-00"])
            cells = json.loads((Path(folder)/meta["code_file"]).read_text())["cells"]
            compile(cells[-1]["source"],"audit","exec")
            self.assertNotIn("mj_step",cells[-1]["source"])
