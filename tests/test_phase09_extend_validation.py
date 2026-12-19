"""Study contracts. These fixtures only test admission, provenance and control scope."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_extend_spec import admission, cases, fixture, GROUPS
from phase09_extend_notebook import DATA, plan
from phase09_extend_verify import DEV, CANDIDATES, screen, verify_gpu


class Extension(unittest.TestCase):
    def test_disjoint_and_balanced(self):
        assignments = list(cases(0))
        seeds = {s for _,s in assignments}
        self.assertTrue(seeds.isdisjoint(DEV))
        self.assertTrue(seeds.isdisjoint(s for _,s in cases(1)))
        self.assertTrue(seeds.isdisjoint(range(3101000,3101100)))
        with self.assertRaises(ValueError):
            list(cases(20))
        future = [s for i in range(125) if i!=20 for _,s in cases(i)]
        self.assertEqual(len(future),len(set(future)))
        self.assertTrue(set(DEV).isdisjoint(future))
        for group in GROUPS:
            sample = [s for g,s in assignments if g==group]
            self.assertEqual(len(sample),12)
            self.assertEqual(sum(s%2 for s in sample),6)
        with self.assertRaises(ValueError):
            fixture("narrow",3101000)
        with self.assertRaises(ValueError):
            fixture("cube",3600000)

    def test_no_failed_expert_labels(self):
        valid = dict(selected=1,bilateral=1,hold=1,verified=1,physical=1,strict_complete=1,home=1,
                     complete=1,steps=18000,retries=0,moves=0,unexpected=0,collision=0,
                     wrong=0,drop=0,recontact=0,recontacts=0)
        self.assertEqual(admission(valid),"normal")
        for key in ("retries","moves"):
            self.assertEqual(admission(dict(valid,**{key:1})),"recovery")
        for key in ("wrong","drop","collision","recontacts","recontact","unexpected"):
            self.assertEqual(admission(dict(valid,**{key:1})),"incident")
        for key in ("verified","home","physical","strict_complete","hold","bilateral"):
            self.assertEqual(admission(dict(valid,**{key:0})),"quality_hold")
        self.assertEqual(admission(dict(valid,steps=18001)),"failure")

    def test_deny_lost_contacts(self):
        methods = ["classical"]+[name+"_jaw" for name in CANDIDATES]
        def table():
            return [dict(seed=s,policy=m,scene=str(s),initial=str(s),group="narrow",close_prefix="cmd",
                         shape=("round_bin","square_bin")[s%2],complete=1,learned=50,gate=1,
                         hold=1,verified=1,collision=0,unexpected=0,wrong=0,drop=0,recontact=0,
                         recontacts=0,selected=1,states="APPROACH") for s in DEV for m in methods]
        rows = table()
        self.assertEqual(len(screen(rows)["eligible"]),6)
        rows[-1]["recontacts"] = 1
        self.assertNotIn(rows[-1]["policy"],screen(rows)["eligible"])
        for key in ("gate","hold","learned","verified","initial","close_prefix"):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                r = table()
                r[-1][key] = 0
                screen(r)

    def test_gpu_contract(self):
        spec = plan()
        prefix = json.loads((DATA/"prefix.json").read_text())["split"]
        scopes = [dict(**r,origin="extend") for r in spec["new"]]
        for filename,records in spec["reuse"].items():
            for name,digest in records.items():
                _,mode,n,seed = name.split("_")
                scopes.append(dict(name=name,mode=mode,size=int(n),seed=int(seed),order_seed=int(seed),
                                   origin=filename,sha256=digest))
        for r in scopes:
            s = prefix[str(r["size"])]
            r.setdefault("sha256",sha256(r["name"].encode()).hexdigest())
            r.update(kind="diffusion",split=s["split_sha256"],seen=s["train_frames"],
                     points=11053,copied=0 if r["mode"]=="scratch" else 73,tensors=73,
                     tp=572,fp=0,fn=0,tn=10468,false_close=0,close_f1=1,
                     rmse_deg=.1,jaw_deg=.1,mae_deg=.1,ms=.1,
                     workers=[dict(device="T4",rank=i,same=True,rows=51200,peak_mib=1) for i in (0,1)],
                     curve=[dict(step=j,loss=1.,validation_loss=1.,val_deg=.1,train_deg=.1)
                            for j in range(100,801,100)])
        doc = dict(plan=spec,source=dict(sha256=spec["source"]),updates=800,batch=128,
                   splits={k:prefix[k] for k in spec["splits"]},runs=scopes)
        self.assertEqual(len(verify_gpu(doc,spec)),18)
        for case in ("workers","order","duplicate","split","reuse","nan"):
            forged = deepcopy(doc)
            first = forged["runs"][0]
            if case=="workers":
                first["workers"][1]["same"] = False
            elif case=="order":
                first["order_seed"] += 1
            elif case=="duplicate":
                forged["runs"][-1] = first
            elif case=="split":
                forged["splits"]["17"]["train"][0] = DEV[0]
            elif case=="reuse":
                forged["runs"][-1]["sha256"] = "f"*64
            elif case=="nan":
                first["curve"][1]["validation_loss"] = float("nan")
            with self.subTest(case=case), self.assertRaises(AssertionError):
                verify_gpu(forged,spec)
