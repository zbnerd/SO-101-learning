"""Unit contracts and published Kaggle metrics. No local physics run."""
from pathlib import Path
from time import perf_counter
import csv
import unittest
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_fsm_core import Machine, Stop, Supervisor, FLOW
from phase09_fsm_repeat import incremental


class Permission(unittest.TestCase):
    def setUp(self):
        s=self.s=Supervisor(-np.ones(6),np.ones(6))
        self.a=Machine("test",s)
        self.c=self.a.c
        self.q=np.zeros(6)
        self.start=(self.q,self.q,self.q)

    def arm(self):
        for state in FLOW[1:7]:
            self.a.enter(state,0.)
        self.c.observation=dict(anchor=1)
        self.c.stamp=0.
        self.c.robot=self.start
        self.s.approve(self.c,[self.q],True,0.,self.start)

    def test_illegal_edge(self):
        with self.assertRaisesRegex(Stop,"transition"):
            self.a.enter("RELEASE",0.)

    def test_bounded_retry(self):
        self.a.enter("OBSERVE",0.)
        self.a.retry("missing",0.)
        with self.assertRaisesRegex(Stop,"missing"):
            self.a.retry("missing",0.)
        self.a.halt("missing",0.)
        with self.assertRaises(Stop):
            self.a.enter("OBSERVE",0.)

    def test_block_after_cancel(self):
        self.arm()
        self.c.cancelled=True
        with self.assertRaises(Stop):
            self.s.before(self.c,*self.start,0.)
        self.c.cancelled=False
        with self.assertRaises(Stop):
            self.s.before(self.c,*self.start,0.)

    def test_approval_is_bound_to_task(self):
        self.arm()
        self.c.task="next"
        with self.assertRaisesRegex(Stop,"expired_path"):
            self.s.before(self.c,*self.start,0.)

    def test_replacement_view_invalidates_token(self):
        self.arm()
        self.c.invalidate()
        with self.assertRaises(Stop):
            self.s.before(self.c,*self.start,0.)

    def test_reject_late_measurement(self):
        self.arm()
        with self.assertRaisesRegex(Stop,"stale"):
            self.s.approve(self.c,[self.q],True,.201,self.start)

    def test_time_budget(self):
        with self.assertRaisesRegex(Stop,"state_timeout"):
            self.s.check(self.c,perf_counter()-61,perf_counter())

    def test_mutated_command(self):
        self.arm()
        with self.assertRaisesRegex(Stop,"sequence"):
            self.s.before(self.c,self.q,self.q,self.q+.1,0.)

    def test_state_drift(self):
        self.arm()
        with self.assertRaisesRegex(Stop,"changed_state"):
            self.s.before(self.c,self.q,self.q+.1,self.q,0.)

    def test_rate_veto(self):
        self.arm()
        with self.assertRaisesRegex(Stop,"motion_limit"):
            self.s.after(self.q,self.q+9,1/600,1/600)

    def test_contact_provenance(self):
        x=np.full(30,.255)
        for i in range(3):
            ok=np.ones(3,bool)
            ok[i]=False
            self.assertFalse(incremental(x,x+.255,*ok))
        self.assertTrue(incremental(x,x+.255,True,True,True))
        self.assertFalse(incremental(x,x+np.linspace(0,.255,30),True,True,True))

OUT=ROOT/"results/phase09-fsm-v1"


def table(name):
    with (OUT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


class Archive(unittest.TestCase):
    def test_regression(self):
        old={int(x["seed"]):x for x in table("reference")}
        new={int(x["seed"]):x for x in table("regression")}
        self.assertEqual(set(old),set(range(2721000,2721030)))
        self.assertEqual(old.keys(),new.keys())
        for seed in new:
            for key in "actions poses velocities commands physical strict vetted".split():
                self.assertEqual(old[seed][key],new[seed][key])
        self.assertEqual(sum(int(x["strict"]) for x in new.values()),27)
        self.assertEqual(sum(int(x["physical"]) for x in new.values()),30)

    def test_heldout(self):
        splits={}
        for name in ("reference","validation","pilot","test","fault","repeat"):
            keys={int(x["seed"]) for x in table(name)}
            for previous in splits.values():
                self.assertTrue(keys.isdisjoint(previous))
            splits[name]=keys
        self.assertEqual(splits["test"],set(range(2811000,2811030)))
        self.assertEqual(sum(x["shape"]=="square_bin" for x in table("test")),15)

    def test_stream(self):
        for split in ("pilot","fault","validation","test","regression"):
            records=table(split+"_events")
            for row in table(split):
                key=row["seed"]+"-"+row["fault"]
                path=[x for x in records if x["task"]==key]
                self.assertEqual(path[0]["state"],"INITIALIZE")
                self.assertEqual(path[-1]["state"],row["end"])
                self.assertEqual(path[-1]["commands"],row["commands"])
                retries=[x["previous"] for x in path if x["state"]=="RECOVERY"]
                self.assertEqual(len(retries),len(set(retries)))
                self.assertEqual(len(retries),int(row["retries"]))
                for a,b in zip(path,path[1:]):
                    self.assertEqual(a["state"],b["previous"])
                    self.assertLessEqual(float(a["sim_s"]),float(b["sim_s"]))
                    self.assertNotIn(a["state"],("SAFE_STOP","COMPLETE"))
                if row["home"]=="1":
                    self.assertEqual(row["vetted"],"1")
                    self.assertEqual(row["end"],"COMPLETE")
                    self.assertLessEqual(float(row["rest_error"]),.01)
                    self.assertLessEqual(float(row["rest_speed"]),.02)

    def test_faults(self):
        from phase09_fsm_fault import CASES
        rows=table("fault")
        self.assertEqual(len(rows),40)
        self.assertEqual({(int(x["seed"]),x["fault"]) for x in rows},
                         {(s,k) for s in (2821000,2821001) for k in CASES})
        for row in rows:
            if row["policy"]=="inhibit" and row["triggered"]=="1":
                self.assertEqual(row["end"],"SAFE_STOP")
                self.assertEqual(row["unsafe"],"0")
            if row["fault"] in ("empty","unilateral","loss","friction","retarget"):
                self.assertEqual(row["opened"],"0")

    def test_multi_interlock(self):
        for row in table("repeat"):
            self.assertEqual(row["permit"],"0")
            if row["condition"]=="occupied":
                self.assertEqual(row["legacy_carry"],"0")
        for row in table("increments"):
            self.assertEqual(row["advisory"],row["expected"])

    def test_static_tracks_never_dispatch(self):
        rows=table("tracks")
        self.assertEqual(len(rows),18)
        self.assertEqual({row["permit"] for row in rows},{"0"})
        self.assertEqual(sum(int(row["route"]) for row in rows),5)
        for row in rows:
            if int(row["selected"]):
                self.assertEqual((row["count"],row["orphan"]),("2","0"))
                self.assertTrue(row["track"])

    def test_media_alignment(self):
        import json
        data=json.loads((OUT/"media.json").read_text())
        ref=next(x for x in table("validation") if x["seed"]==str(data["normal"]["seed"]))
        for key in ("actions","poses","velocities"):
            self.assertEqual(ref[key],data["normal"][key])
        for key in ("normal","retry","halt","withheld"):
            row=data[key]
            self.assertEqual(row["frames"]*20,row["commands"])
            self.assertAlmostEqual(row["seconds"],row["frames"]*row["actual_dt"])
            self.assertEqual(row["terminal"],"COMPLETE" if key in ("normal","retry") else "SAFE_STOP")
        for key in ("normal_movie","retry_movie","comparison"):
            row=data[key]
            self.assertEqual(row["frames"],max(row["source_frames"]))
            self.assertEqual(row["fps"],15)
            self.assertLess(row["max_mae_40x24"],8)

    def test_private_runs(self):
        import hashlib
        import json
        runs=json.loads((OUT/"versions.json").read_text())["versions"]
        self.assertEqual(len({x["url"] for x in runs}),14)
        self.assertEqual(sum(x["status"]=="ERROR" for x in runs),4)
        for run in runs:
            self.assertTrue(run["metadata"]["is_private"])
            self.assertFalse(run["metadata"]["enable_gpu"])
            if run["version"]==7:
                self.assertEqual(run["historical_source_differences"],[])
            for name,sha in run["outputs"].items():
                self.assertEqual(hashlib.sha256((OUT/name).read_bytes()).hexdigest(),sha)

    def test_home_trace_and_plan(self):
        home=np.array([0.,-1.03,1.03,.60,.047,.48])
        for split in ("validation","test"):
            trace=table(split+"_home")
            plans=table(split+"_plans")
            for row in table(split):
                samples=[x for x in trace if x["seed"]==row["seed"]]
                choices=[x for x in plans if x["seed"]==row["seed"]]
                if row["verified"]!="1":
                    self.assertFalse(samples or choices)
                    continue
                self.assertEqual([p["method"] for p in choices],["waypoint","rrt"])
                chosen=next(p for p in choices if p["method"]==row["home_method"])
                self.assertEqual(chosen["status"],"clear")
                self.assertGreater(float(chosen["clearance_mm"]),0)
                self.assertAlmostEqual(len(samples)/30,float(chosen["seconds"]))
                self.assertEqual([int(x["step"]) for x in samples],list(range(1,len(samples)+1)))
                q=np.array([[float(x[f"q{i}"]) for i in range(6)] for x in samples])
                np.testing.assert_allclose(abs(q-home).max(axis=1),[float(x["error"]) for x in samples])
                for field in ("error","speed"):
                    self.assertAlmostEqual(max(float(x[field]) for x in samples[-15:]),
                                           float(row["rest_"+field]))

    def test_outcomes_count_stops_once(self):
        rows=table("test")
        self.assertEqual(len(rows),30)
        done=[x for x in rows if x["end"]=="COMPLETE"]
        self.assertEqual(len(done),29)
        self.assertEqual(sum(x["retries"]=="0" for x in done),24)
        self.assertEqual(sum(x["strict"]=="1" for x in done),28)
        for x in done:
            self.assertTrue(all(x[k]=="1" for k in ("verified","physical","home")))
        self.assertEqual([(x["seed"],x["commands"]) for x in rows if x["end"]=="SAFE_STOP"],
                         [("2811024","0")])
        fault=table("fault")
        self.assertTrue(all(x["triggered"]=="1" and x["unsafe"]=="0" for x in fault))
        self.assertEqual(sum(x["end"]=="SAFE_STOP" for x in fault),27)
        self.assertEqual(sum(x["outcome"]=="recovered" for x in fault),13)
