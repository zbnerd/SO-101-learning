"""No training or rendering. Recheck archived results, two-rank arithmetic and notebook sources."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_adapt_archive import source
from phase10_negative_report import variants,probe,paired
from phase10_negative_probe import combine
from phase10_negative_saved import draft,probe as probe_draft,OUT,load
from phase10_full_batches import spans
from phase10_whole_train import consumed
from phase10_whole_data import draws
from phase10_whole_book import whole,check,config


class Whole(unittest.TestCase):
    def test_metrics(self):
        _,models,files,stats=variants()
        self.assertEqual((len(stats),len(files)),(9,6))
        rows=paired(models)
        self.assertEqual(len(rows),99)
        self.assertTrue(all(r["after"]-r["before"]==r["gain"]-r["loss"] for r in rows))
        buffers=probe(models,files)
        self.assertEqual([x["alarms"] for x in buffers if x["mode"]=="hard"],[23,13,67,68])
        self.assertEqual([x["hit"] for x in stats if x["mode"]=="positive"],[233,239,238])

    def test_buffers_no_parameter_swap(self):
        w={"a.weight":1,"bn.running_mean":2,"bn.running_var":3,"bn.num_batches_tracked":4}
        v={k:p+5 for k,p in w.items()}
        result=combine(w,v)
        self.assertEqual(result,dict(v,**{"a.weight":1}))
        self.assertEqual(w["bn.running_var"],3)
        with self.assertRaises(ValueError):
            combine({},v)

    def test_train_and_validation_resume(self):
        cfg=config()
        self.assertEqual(cfg["simulation"],3*cfg["real"])
        self.assertEqual(cfg["batch"],64)
        for n,batch,steps in ((cfg["real"],16,74160),(125507,32,3923)):
            bounds=spans(n,batch)
            self.assertEqual((len(bounds),bounds[0][0],bounds[-1][1]),(steps,0,n))
            self.assertTrue(all(b-a>=2 for a,b in bounds))
            self.assertTrue(all(x[1]==y[0] for x,y in zip(bounds,bounds[1:])))
            for i in (0,25,200,steps-1,steps):
                ranks=[consumed((None,bounds),i,r) for r in (0,1)]
                self.assertEqual(sum(ranks),bounds[i-1][1] if i else 0)
            for a,b in bounds[-3:]:
                self.assertEqual(sorted(draws(a,b,0)+draws(a,b,1)),list(range(3*a,3*b)))

    def test_pinned_inputs(self):
        data=load(OUT/"whole-check/whole_check.json")
        self.assertTrue(data["verified"] and not data["optimizer_steps"] and not data["commands"])
        self.assertEqual([r["batch"] for r in data["checks"]],[32,4,32,4,16,2,16,1])
        self.assertEqual(data["config"]["inventory"],load(OUT/"mix-select/screen.json")["config"]["inventory"])
        self.assertEqual(data["config"]["bank"],load(OUT/"mix-bank/bank_info.json")["manifest"])

    def test_private_source(self):
        with TemporaryDirectory() as tmp:
            for job,fn in (("negative-random",lambda p:draft(p,"random")),("negative-hard",lambda p:draft(p,"hard")),
                           ("negative-buffers",probe_draft),("whole-check",check),("whole-mix",whole)):
                folder=Path(tmp)/job
                fn(folder)
                meta,cells=source(folder)
                self.assertTrue(meta["is_private"] and not meta["enable_internet"])
                self.assertEqual(meta["enable_gpu"],job=="whole-mix")
                run=load(OUT/job/"run.json")
                self.assertEqual(meta["kernel_sources"],run["inputs"])
                self.assertEqual(sha256(json.dumps(cells).encode()).hexdigest(),run["source"])
                self.assertFalse(any("mix-panel" in x or "mix-vote" in x for x in run["inputs"]))
                if job=="whole-mix":
                    self.assertEqual(meta["machine_shape"],"NvidiaTeslaT4")
                    self.assertEqual(len([x for x in run["inputs"] if "cache-cpu-" in x]),6)
                    self.assertIn("geekdele/so101-rpl-full-continue/2",run["inputs"])
                    self.assertIn("geekdele/so101-rpl-mix-bank/1",run["inputs"])
                    self.assertIn("hours=9.0",cells[-1])


if __name__=="__main__":
    unittest.main()
