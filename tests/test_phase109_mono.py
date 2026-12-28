"""Reconcile one-camera evidence against the same first frame and immutable task starts."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_monoscore import OUT,read,verify,compare,totals,report
from phase109_monobin import poses,LOST


class Mono(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data,cls.dual=verify()
        cls.rows=list(compare(data))

    def matched(self,path,data):
        for x,y in zip(read(OUT/path),data,strict=True):
            self.assertEqual(x,{k:str(y.get(k,'')) for k in x})

    def test_ledger(self):
        self.matched('paired.csv',self.rows)
        self.matched('controls.csv',self.dual)
        self.matched('totals.csv',totals(self.rows,self.dual))
        self.assertEqual(report(self.rows,self.dual),json.loads((OUT/'summary.json').read_bytes()))

    def test_no_extra_motion_authority(self):
        self.assertEqual(len(self.dual),168)
        self.assertTrue(all(not x['Mono'] and not x['Mono_steps'] for x in self.dual))
        self.assertEqual(sum(x['Span'] for x in self.dual if x['group']=='previous'),25)
        self.assertTrue(all(x['Mono_views']==x['common']<=1 for x in self.dual))

    def test_initial_states(self):
        self.assertEqual(Counter(x['group'] for x in self.rows),dict(previous=128,new=24))
        self.assertEqual(sum(x['prior_recovered'] for x in self.rows if x['group']=='previous'),38)
        self.assertTrue(all(x['common']==x['views']<=1 for x in self.rows))
        for x in self.rows:
            if x['prior_views']==2:
                self.assertEqual(x['stop'],'unseen_space')
                self.assertEqual(x['steps'],0)
            elif x['stop']=='state_timeout':
                self.assertEqual(x['failure'],'PLAN_APPROACH')
                self.assertEqual(x['recovered'],0)
            else:
                self.assertTrue(x['same'] and x['recovered']==x['prior_recovered'])

    def test_bin_diagnostic(self):
        rays=list(poses())
        self.assertEqual(len(rays),100)
        for h,_,_,origin,R in rays:
            np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-9)
            np.testing.assert_allclose(origin-R[:,2]*h/R[2,2],[.13,0.,0.],atol=1e-9)
        rows=read(OUT/'bin.csv')
        self.assertEqual({(int(x['seed']),int(x['pose'])) for x in rows},
                         {(seed,i) for seed in LOST for i in range(100)})
        self.assertFalse(any(int(x['ready']) for x in rows))
