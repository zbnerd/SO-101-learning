"""No simulation, no training. Synthetic sign, pairing, hard gates and archived results."""
import json
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_pitch_math import interval,profile,candidates,angle,cost,components
from phase09_pitch_stats import exact,matched,pool_rows,flag
from phase09_pitch_cpu import OUT,OLD,read,load,digest
from phase09_pitch_freeze import qualify
from phase09_pitch_collect import check


class Geometry(unittest.TestCase):
    def test_bounds(self):
        q=np.zeros(6)
        lo=np.full(6,-.2)
        hi=-lo
        self.assertAlmostEqual(interval(lo,hi,q,0,.5,.01),.199)
        self.assertEqual(interval(lo,hi,q,0,0,.01),0.)
        for r in (0.,.14,.276):
            d=candidates(.035,[r,.12],.028,1.4,0.,.004,.08)
            self.assertTrue(all((np.asarray(v)<=.035).all() for v in d.values()))

    def test_pitch_independent_of_roll_and_aperture(self):
        self.assertEqual(angle([0,0,0,0,0,0]),angle([2,0,0,0,-1,1]))
        s=np.linspace(0,1,61)
        for mode in ("linear","quintic"):
            f=profile(s,mode)
            self.assertTrue(np.all(np.diff(f)>0))
            np.testing.assert_array_equal(f[[0,-1]],[0,1])

    def test_margin_preference(self):
        def value(limit,gap):
            return cost(components(.01,limit,.02,gap,.3,.5,2,.1))
        self.assertLess(value(.2,.014),value(.1,.014))
        self.assertLess(value(.1,.014),value(.1,.002))

    def test_signed_pairs(self):
        pool={i:{"A":dict(complete=i<1),"C":dict(complete=i>=1)} for i in range(4)}
        x=matched(pool,"A","C")
        self.assertEqual((x["gain"],x["loss"],x["difference_pp"]),(3,1,50))
        self.assertEqual(exact(6,0),.03125)
        self.assertEqual(exact(0,0),1.)
        with self.assertRaises(AssertionError):
            pool_rows([{"seed":1,"policy":"A"}]*2,"A")

    def test_shadows(self):
        rows=read(OUT/"overlap.csv")
        self.assertEqual(len(rows),23*25)
        self.assertEqual(sum(int(r["minimal"]) for r in rows),23)
        self.assertEqual(sum(int(r["sufficient"]) for r in rows if r["omit"]=="orphan"),0)
        self.assertFalse(any(flag(x,"dispatch") for x in rows))


class Archives(unittest.TestCase):
    def test_splits(self):
        seen=set()
        fp=set()
        old={int(x["seed"]) for x in read(OLD/"seeds.csv")}
        for spec in ("development","freeze"):
            path=OUT/(spec+".json")
            if not path.exists():
                continue
            n=0
            for job,scenes in load(path)["jobs"].items():
                for x in scenes:
                    seed=x["seed"]
                    self.assertFalse(3101000<=seed<=3101099)
                    self.assertNotIn(seed,seen)
                    self.assertNotIn(x["scene"],fp)
                    self.assertEqual(seed in old,x.get("split")=="regression")
                    seen.add(seed)
                    fp.add(x["scene"])
                    n+=1
                if (OUT/job/"run.json").exists():
                    check(read(OUT/job/"trials.csv"),read(OUT/job/"receipts.csv"),
                          set(load(OUT/job/"run.json")["remote"]),job)
            self.assertEqual(n,14 if spec=="development" else 120)

    def test_sources(self):
        dev=load(OUT/"development.json")
        for name,signature in dev["sources"].items():
            if name.startswith("phase09_pitch_"):
                self.assertEqual(signature,digest(ROOT/"research"/name))
        if (OUT/"freeze.json").exists():
            spec=load(OUT/"freeze.json")
            self.assertEqual(dev["sources"],spec["sources"])
            data=OUT/"development"
            report=qualify(dev,read(data/"trials.csv"),read(data/"veto.csv"))
            self.assertEqual(spec["eligibility"],report)
            self.assertTrue(all(report[k]["pass"] for k in spec["labels"]))
            self.assertTrue(set("ACGH")<=set(spec["labels"]))

    def test_oracle_isolation(self):
        for script in ("roll","search","math"):
            src=(ROOT/"research"/("phase09_pitch_"+script+".py")).read_text()
            for word in ("phase09_pitch_sensing","phase09_gates_graph","phase09_gates_oracle","body(\"block\")"):
                self.assertNotIn(word,src)

    def test_heldout_configuration(self):
        spec=load(OUT/"freeze.json")
        self.assertEqual(spec["rule"]["timing"],[600,30,30])
        for key,d in spec["validation"].items():
            self.assertEqual(d,digest(OUT/"development"/(key+".csv")))
        for group in ("narrow","cube","bin","both"):
            seats=[r for job in spec["jobs"].values() for r in job if r["group"]==group]
            self.assertEqual(len(seats),30)
            self.assertEqual(sum(x["seed"]%2 for x in seats),15)

    def test_equal_observations_at_freeze(self):
        self.assertEqual(load(OUT/"freeze.json")["rule"]["interaction"],list("ACGH"))
        data=OUT/"development"
        rows=read(data/"trials.csv")
        one=pool_rows([r for r in rows if r["split"]=="validation"],"ABCDEFGHPL")
        self.assertEqual(len(one),8)
        for v in one.values():
            for a,b in ("AC","GH"):
                self.assertEqual(v[a]["select_ok"],v[b]["select_ok"])
                self.assertEqual(v[a]["top"],v[b]["top"])
        self.assertEqual(len(read(data/"veto.csv")),52)

    def test_planning_only(self):
        base=OUT/"sensing"
        table=read(base/"plans.csv")
        self.assertEqual(len({(r["seed"],r["mode"]) for r in table}),880)
        legacy={(r["seed"],r["kind"]):r["plan_found"] for r in read(OLD/"holdout/queries.csv")
                if r["mode"]=="F" and r["algorithm"]=="P4"}
        for r in table:
            self.assertFalse(flag(r,"executed"))
            if r["mode"] in ("0","6"):
                self.assertEqual(r["found"],legacy[r["seed"],"sensor" if r["mode"]=="0" else "oracle"])
        self.assertEqual(sum(flag(x,"passed") for x in read(base/"negative.csv")),13)
        self.assertEqual(sum(flag(x,"verified") for x in read(base/"integrity.csv")),98)
        self.assertEqual(len(read(base/"variants.csv")),840)
        first=[x for x in read(base/"gaps.csv") if x["level"]=="2"]
        self.assertEqual(len(first),400)
        self.assertTrue(all(flag(x,"entry") and not flag(x,"issued") for x in first))
