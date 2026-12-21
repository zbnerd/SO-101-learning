"""Source contracts and small in-memory fixtures only. No model or simulator execution."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import ast
import json
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase10_rpl_notebook import OUT,PREVIOUS,FIG,digest,load
from phase09_gates_cpu import read
from phase10_rpl_draft import routes,vision
from phase10_rpl_viewer import bank


def functions(file,names):
    # Isolate pure operations from GPU-only dependencies.
    module=ast.parse((ROOT/"research"/("phase10_rpl_"+file+".py")).read_text())
    module.body=[f for f in module.body if isinstance(f,ast.FunctionDef) and f.name in names]
    ops={"np":np}
    if file=="vision":
        ops["NAMES"]=("block","round_bin","square_bin","arm","gripper","obstacle")
    exec(compile(module,file,"exec"),ops)
    return ops


class PolicyAudit(unittest.TestCase):
    def test_baselines(self):
        data=load(OUT/"baseline.json")
        for rel,expected in data["sha256"].items():
            self.assertEqual(digest(ROOT/rel),expected)
        self.assertEqual(data["totals"],dict(A=45,B=53,G=53))
        self.assertEqual((data["confirmed"],data["rejected"]),(24,21))
        self.assertEqual(sum(int(r["attempted"]) for r in read(OUT/"prior_stops.csv")),126)
        self.assertEqual(data["same"],dict(yaw=60,roll=60,width=60,score=60,reason=54,both_roll_present=60,new_selection=0))
        self.assertEqual(data["detectors"]["Ft"]["aligned_above_classes"],{"4":37})

    def test_isolation(self):
        seen={k:set() for k in ("scene","seed")}
        for path in (PREVIOUS/"freeze.json",OUT/"episodes.json",OUT/"bridge.json",OUT/"masks.json"):
            data=load(path)
            for items in data["jobs"].values():
                for item in items:
                    for k,v in seen.items():
                        self.assertNotIn(item[k],v)
                        v.add(item[k])
        sensor=read(OUT/"masks/masks.csv")
        self.assertEqual(Counter(r["split"] for r in sensor),{"train":576,"validation":144})
        self.assertEqual(set(Counter(x["scene"] for x in sensor).values()),{3})
        self.assertEqual(len({x["uid"] for x in sensor}),720)
        self.assertEqual(load(OUT/"check/verified.json")["index"],digest(OUT/"masks/masks.csv"))

    def test_ledger(self):
        labels=read(OUT/"paths/paths.csv")
        data=bank()
        self.assertEqual(len(data),80)
        by_name={x["meta"]["track"]:x["meta"] for x in data.values()}
        self.assertEqual(set(by_name),{r["track"] for r in labels})
        eligible=functions("bundle",{"eligible"})["eligible"]
        offsets=Counter()
        for row in labels:
            t=by_name[row["track"]]
            self.assertEqual(int(row["expert"]),eligible(t))
            self.assertEqual(int(row["anchors"]),32*int(row["expert"]))
            self.assertEqual(int(row["offset"]),offsets[row["split"]])
            offsets[row["split"]]+=int(row["anchors"])
            self.assertEqual(row["split"],t["split"])
            if eligible(t):
                for field in ("wrong","collision","recontact","recontacts","drop"):
                    self.assertFalse(eligible(dict(t,**{field:"1"})))
                self.assertFalse(eligible(dict(t,peak_pad_n="12.01")))
                self.assertFalse(eligible(dict(t,strict_complete="0")))
        self.assertEqual(offsets,{"train":896,"validation":384})
        self.assertEqual(sum(int(r["physics"]) for r in labels),771740)

    def test_future_packets_and_goals(self):
        io=functions("bundle",{"feature","windows"})
        c=dict(q=np.zeros((81,6)),v=np.zeros((81,6)),command=np.zeros((80,6)),margin=np.ones((81,6)),
               fsm=["APPROACH"]*81,time=np.arange(81)/30,rotation=np.zeros((81,9)),tcp=np.zeros((81,3)))
        p=[(0,np.zeros(1),np.zeros(192),None,None),(1,np.ones(1),np.ones(192),None,None)]
        a,i=next(io["windows"](c,p))
        self.assertEqual(i,0)
        c["command"][-1]=3
        c["q"][1:]=7
        b,_=next(io["windows"](c,p))
        for k in ("rgb","state"):
            np.testing.assert_array_equal(a[k],b[k])
            self.assertEqual(b[k].max(),1 if k=="state" else 0)
        self.assertEqual(b["target"][-1,0],3.)
        with self.assertRaises(ValueError):
            next(io["windows"](c,p[1:]))

    def test_gpu_drafts(self):
        from phase09_adapt_archive import source
        with TemporaryDirectory() as d:
            for name in ("seg","routes"):
                folder=Path(d)/name
                if name=="seg":
                    vision(folder,name,3)
                else:
                    routes(folder,name)
                m,cells=source(folder)
                info=load(OUT/name/"run.json")
                self.assertTrue(m["is_private"] and m["enable_gpu"])
                self.assertFalse(m["enable_internet"])
                self.assertEqual(info["inputs"],m["kernel_sources"])
                self.assertEqual(info["source"],sha256(json.dumps(cells).encode()).hexdigest())
                self.assertIn("--nproc_per_node=2",cells[-1])

    def test_label_matching(self):
        report=functions("vision",{"report"})
        r=report["report"]([([0],[(0,.9,.99),(0,.8,.99)]),([],[])],("cube",))["cube"]
        self.assertEqual((r["precision"],r["recall"],r["mask_ap"]),(.5,1.,1.))

    def test_exact_shards_after_resume(self):
        for n,batch in ((576,16),(896,32)):
            for step in range(n//batch+1):
                halves=[list(range(n))[step*batch+k::2] for k in (0,1)]
                self.assertEqual(len(halves[0]),len(halves[1]))
                self.assertEqual(sorted(sum(halves,[])),list(range(step*batch,n)))

    def test_partial_output_is_not_a_run(self):
        from phase10_rpl_saved import validate
        p=dict(completed=True,total=2,step=2,cursor=0,epoch=1,
               history=[dict(epoch=1,step=2,mean_train_loss=1.,validation_loss=1.,sum=2.)])
        validate(p,2,1)
        for other in (dict(p,completed=False),dict(p,step=1),dict(p,cursor=1),dict(p,history=[])):
            with self.assertRaises(ValueError):
                validate(other,2,1)

    def test_reduced_artifacts(self):
        for p in OUT.glob("*/run.json"):
            meta=load(p)
            for file,d in meta.get("collected",{}).items():
                parent=FIG/p.parent.name if file=="replay.zip" else p.parent
                self.assertEqual(digest(parent/file),d)
        self.assertEqual(len(read(OUT/"fusion/fusion.csv")),384)
        self.assertEqual(len(read(OUT/"depth/depth.csv")),432)
