from dataclasses import replace
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_tamp import Body,Scene,Replanner,search


class Order(unittest.TestCase):
    def setUp(self):
        self.a=Body("A","block",(.18,.15),.020,.028,goal=True,movable=True,graspable=True)
        self.b=Body("B","can",(.228,.15),.013,.038,movable=True,graspable=True)
        self.world=Scene((self.a,self.b),(.11,-.22),((.09,.2),))
        self.log=[]
    def query(self,scene,**kwargs):
        def record(*args,**kw):
            self.log.append((args,kw))
            return len(self.log)
        return search(scene,lambda *args:"",record,**kwargs)
    def test_unobserved(self):
        self.assertEqual(self.query(self.world.update([self.a]))["status"],"incomplete_observation")
        with self.assertRaises(ValueError):
            self.world.update([self.a,self.a])
    def test_no_relocation_if_symmetry_suffices(self):
        self.assertTrue(self.query(self.world)["plan"])
        self.assertEqual(self.query(self.world)["plan"][0]["action"],"deliver")
    def test_permission(self):
        q=replace(self.world,objects=(self.a,replace(self.b,position=(.215,.16),movable=False)))
        self.assertFalse(self.query(q)["plan"])
        self.assertEqual(self.query(q,budget=0)["status"],"budget")
    def test_hold(self):
        with self.assertRaises(ValueError):
            self.world.update([self.a,self.b],"A",False)
        m=self.world.update([self.a,self.b],"A",True)
        self.assertFalse(self.query(m)["plan"])
        self.assertNotIn("A",m.graph()["OnTable"])
        self.assertEqual(Replanner().handle(m,"slip",lambda x:1),"safe_stop")
    def test_loop(self):
        p=Replanner()
        self.assertEqual(p.handle(self.world,"buffer",lambda x:1),1)
        self.assertEqual(p.handle(self.world,"buffer",lambda x:1),"safe_stop")

    def test_regrasp_requires_new_orientation(self):
        def check(body,end,yaw,via):
            return "destination_ik" if end==self.world.bin_xy and body.support=="table" else ""
        def record(*args,**kwargs):
            self.log.append((args,kwargs))
            return len(self.log)
        x=replace(self.world,objects=(self.a,))
        self.assertEqual(search(x,check,record,mode="C")["status"],"exhausted")
        seq=search(x,check,record,mode="E")["plan"]
        self.assertEqual([r["action"] for r in seq],["stage","regrasp"])
        self.assertNotEqual(seq[0]["axis"],seq[1]["axis"])
        self.assertEqual(x.objects[0].support,"table")

    def test_movable_only_after_geometric_block(self):
        x=replace(self.world,objects=(self.a,replace(self.b,position=(.215,.16))))
        self.assertFalse(self.query(x,mode="C")["plan"])
        # Both grippers would be obstructed here, so a route out need not exist.
        self.query(x,mode="D")
        ordered=[kw["edge"]["action"] for a,kw in self.log if a[0]=="candidate"]
        self.assertIn("relocate",ordered)
        self.assertLess(ordered.index("deliver"),ordered.index("relocate"))

    def test_no_unknown_held_track(self):
        with self.assertRaises(ValueError):
            self.world.update([self.a,self.b],"unobserved",True)
