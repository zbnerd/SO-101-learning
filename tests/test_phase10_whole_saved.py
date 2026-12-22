"""Saved metadata and metrics only. No model training, rendering or downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase10_whole_saved import JOB,SAVED,OUT,PARENT,check,source,build,diagnostic,load
from phase10_whole_report import compare,geometry,scores,diagnose


class Finished(unittest.TestCase):
    def test_checkpoints(self):
        p,hist,events=check()
        self.assertEqual((len(hist),p["saved"],p["val_step"]),(167,74160,3923))
        self.assertEqual([e["step"] for e in events],[54385,63241,72957])
        self.assertEqual(p["rank_samples"],[2373092,2373088])
        self.assertEqual(round(p["validation"]["hit50"]*p["val_n"]),125505)
        self.assertEqual(load(SAVED/"run.json")["resumed_ranks"],[0,1])

    def test_missing_save(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name in ("history.jsonl","progress.json","precision.jsonl"):
                s=(SAVED/name).read_text()
                if name=="history.jsonl":
                    s=s.split("\n",1)[1]
                (folder/name).write_text(s)
            with self.assertRaises(AssertionError):
                check(folder)

    def test_notebooks(self):
        for name,builder in ((JOB,build),("whole-errors",diagnostic)):
            with TemporaryDirectory() as tmp:
                builder(Path(tmp))
                meta,cells=source(Path(tmp))
            run=load(OUT/name/"run.json")
            self.assertEqual(sha256(json.dumps(cells).encode()).hexdigest(),run["source"])
            self.assertTrue(meta["is_private"] and not meta["enable_gpu"] and not meta["enable_internet"])
            self.assertIn(PARENT,meta["kernel_sources"])
            self.assertEqual(meta["kernel_sources"],run["inputs"])
            self.assertFalse(any("mix-panel" in x for x in run["inputs"]))

    def test_paired_metrics(self):
        rows,_=compare()
        table,pairs=scores(rows)
        self.assertEqual([x["count"] for x in table if x["model"]=="Whole" and x["group"]=="all"],
                         [62,232,0,232,240,1,239])
        self.assertTrue(all(r["n"]==sum(r[k] for k in ("gain","loss","retained","failed")) for r in pairs))
        self.assertEqual([r["over_twice"] for r in geometry(rows)],[225,0,190,0])
        self.assertEqual(len(diagnose(rows)),9)


if __name__=="__main__":
    unittest.main()
