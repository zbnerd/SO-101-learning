"""Frozen source, reduced Kaggle measurements and small CPU-only contract fixtures."""
import ast
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_gates_cpu import read
from phase09_adapt_archive import source
from phase10_rpl_live import sim2real,check,labels,sample,coverage,field,OUT,R,config,load
from phase10_rpl_progress import panel
from phase10_rpl_student import causal_index,observe


def literal(module,name):
    tree=ast.parse((R/f"phase10_rpl_{module}.py").read_text())
    return ast.literal_eval(next(t.value for t in tree.body if isinstance(t,ast.Assign)
                                 and getattr(t.targets[0],"id",None)==name))


class Transfer(unittest.TestCase):
    def test_drafts_against_downloaded_private_versions(self):
        jobs={"real-views":sample,"coverage":coverage,"real-labels":labels,
              "transfer-check":check,"field-check":field,"sim2real":sim2real}
        with tempfile.TemporaryDirectory() as root:
            for key,job in jobs.items():
                folder=Path(root)/key
                job(folder)
                meta,cells=source(folder)
                info=load(OUT/key/"run.json")
                self.assertEqual(info["source"],sha256(json.dumps(cells).encode()).hexdigest())
                self.assertEqual(meta["kernel_sources"],info["inputs"])
                self.assertTrue(meta["is_private"] and not meta["enable_internet"])
                self.assertEqual(meta["enable_gpu"],key=="sim2real")
                if key=="sim2real":
                    self.assertIn("--nproc_per_node=2",cells[-1])
                    self.assertIn("stage",cells[-1])
                    self.assertNotIn("cross",str(meta["kernel_sources"]))

    def test_stages_and_disjoint_ranks(self):
        stages=literal("transfer","STAGES")
        self.assertEqual(list(stages),list("BACDEG"))
        prior=set()
        steps=0
        for stage,(key,parent) in stages.items():
            if parent:
                self.assertIn(parent,prior)
            prior.add(stage)
            n,v=config()["counts"][key]
            self.assertEqual((n%2,v%2),(0,0))
            for cursor in (0,20,n//16):
                ids=[list(range(cursor*16+rank,n,2)) for rank in range(2)]
                self.assertEqual(sorted(ids[0]+ids[1]),list(range(cursor*16,n)))
            steps+=6*math.ceil(n/16)
        self.assertEqual(steps,3168)
        self.assertEqual(stages["G"],("real","C"))
        self.assertEqual(stages["C"],("sim","B"))

    def test_census_is_not_training(self):
        data=load(OUT/"coverage/coverage.json")
        self.assertEqual((data["blocks"],data["pixels_read"],data["optimizer_steps"]),(289,0,0))
        self.assertEqual(sum(r["frames"] for r in data["rows"]),2465943)
        rows={r["split"]:r for r in data["rows"]}
        self.assertEqual(rows["train"]["overhead"],1969217)
        self.assertEqual(rows["train"]["mentioned_frames"],1374907)
        self.assertEqual(load(OUT/"real-views/sample.json")["test_images"],0)
        q=load(OUT/"real-labels/quality.json")
        self.assertEqual([q["train"],q["validation"],q["review_count"]],[1668,170,64])
        for tag,r in q["stats"].items():
            self.assertEqual(r["eligible"],r["used"]+r["ddp_reserved"]+r["rejected"])
        self.assertEqual(len(literal("field","OUTLINES")),64)

    def test_paired_heldout(self):
        pairs=read(OUT/"cross/cross.csv")
        self.assertEqual(len(pairs),240)
        self.assertTrue(all(p["split"]=="test" and p["commands"]=="0" for p in pairs))
        self.assertEqual(Counter(p["scene"] for p in pairs),{p["scene"]:2 for p in pairs})
        self.assertEqual(len({(p["seed"],p["present"]) for p in pairs}),240)
        self.assertEqual(Counter((p["group"],p["shape"],p["present"]) for p in pairs).most_common()[-1][1],15)
        self.assertTrue(all(int(p["pixels"])==0 for p in pairs if p["present"]=="0"))
        for fieldname in ("seed","scene"):
            ids={p[fieldname] for p in pairs}
            for table in ("masks/masks","domain/clones","episodes/trials","bridge/trials"):
                self.assertFalse(ids & {x[fieldname] for x in read(OUT/(table+".csv"))})

    def test_static_probe(self):
        rows=read(OUT/"domain/clones.csv")
        self.assertEqual(len(rows),16)
        for r in rows:
            self.assertEqual(int(r["simulated_steps"])+int(r["commands"])+int(r["calibrated"]),0)
            self.assertAlmostEqual(float(r["mass_kg"]),float(r["mass"])*float(r["base_mass"]))
        self.assertEqual(len(read(OUT/"domain/appearance.csv")),48)
        self.assertEqual(load(OUT/"domain/domain.json")["images"],6937)

    def test_student_input(self):
        f=dict(rgb=np.ones((96,128,3),np.uint8),rgb_time=.94,q_time=[.90,.95],
               q=np.array([[0.]*6,[.1]*6]),task_id=0)
        def check_frame(**kw):
            return observe(dict(f,**kw),1.,max_age_s=.15,max_skew_s=.05)
        np.testing.assert_allclose(check_frame()["velocity"],2.)
        for bad in (dict(ground_truth=True),dict(object_id=42),dict(future_action=1),dict(contact_force=3.),
                    dict(rgb_time=.60),dict(q_time=[.9,1.1]),dict(q_time=[.95,.9]),dict(task_id=-1),
                    dict(q=np.full((2,6),np.nan)),dict(depth_m=np.ones((96,128)))):
            with self.assertRaises(ValueError):
                check_frame(**bad)
        self.assertEqual(causal_index([0.,.2,.4],.45,latency_s=.1,max_age_s=.3),1)

    def test_single_display(self):
        event=dict(kind="bin_B",step=20,total=630,rate=1.,parts={"mask":.1},epoch=1,epochs=6,cursor=20,
                   steps=105,stage="검증",fresh=True,loss=.1,mean=.3,average=.3,lr=.0005,samples=320,
                   samples_s=16.,saved=20,val=None)
        s=panel(event,"GPU 0  GPU 1")
        self.assertIn("20/630",s)
        self.assertIn("20/105",s)
        self.assertIn("마지막 저장 Step 20",s)
        self.assertEqual(len(s.splitlines()),8)
