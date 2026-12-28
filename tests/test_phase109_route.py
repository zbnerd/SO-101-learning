"""Frozen disjoint path labels and paired physics, without depending on private checkpoints."""
import json
from pathlib import Path
import sys
import unittest
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_routebank import OUT,read,schedule
from phase109_routescore import choices,metrics,verify_bank,summary,validation
from phase109_routeselect import pools,winner,required


class Selection(unittest.TestCase):
    def test_time_budget_ends_before_unfinished_check(self):
        a=[dict(model='diffusion',name=str(i),valid=1,seconds=5-i,length=1,ms=490,gen_ms=21)
           for i in range(3)]
        subsets={key:v for _,key,v,_ in pools(a)}
        self.assertEqual(winner(subsets['ms1000']),'0')
        self.assertEqual(winner(subsets['ms5000']),'2')
        self.assertIn('0',required(a))
        self.assertEqual(winner([]),'')

    def test_no_oracle_selection(self):
        a=[dict(valid=1,seconds=3,length=1,strict=0,name='a'),dict(valid=1,seconds=4,length=1,strict=1,name='b')]
        self.assertEqual(winner(a),'a')
        a[0].update(valid=0)
        self.assertEqual(winner(a),'b')

    def test_disjoint_parents(self):
        groups={k:{s['parent'] for s in schedule() if s['split']==k} for k in ('train','validation','development')}
        self.assertEqual([len(v) for v in groups.values()],[16,2,4])
        self.assertEqual(len(set.union(*groups.values())),22)
        self.assertEqual(len(set(s['seed'] for s in schedule())),125)


class Trials(unittest.TestCase):
    def matched(self,path,rows):
        for a,b in zip(read(OUT/path),rows,strict=True):
            self.assertEqual(a,{k:str(b[k]) for k in a})

    def test_teachers(self):
        table=verify_bank()
        self.assertEqual(len(table),678)
        self.assertTrue(all(r['reason']=='pass' for r in table if r['valid']=='1'))
        self.assertFalse(any(r['split']=='development' for r in table))

    def test_learning_curves(self):
        curves=read(OUT/'loss.csv')
        self.assertEqual(Counter(r['model'] for r in curves),dict(mse=57,directional=57,diffusion=57))
        self.assertTrue(all(np.isfinite(float(r[k])) for r in curves for k in ('train','validation')))
        self.matched('rmse.csv',validation())

    def test_recompute_choices(self):
        raw=read(OUT/'candidates.csv')
        self.assertEqual(len(raw),540)
        picked=list(choices(raw))
        self.matched('decisions.csv',picked)
        self.matched('metrics.csv',metrics(picked))
        report=summary(raw,picked)
        self.assertEqual(report,json.loads((OUT/'summary.json').read_bytes()))
        self.assertEqual(report['valid'],report['unique_runs']+report['duplicate']+report['not_selected'])
        self.assertFalse(any(report['incidents'].values()))

    def test_no_empty_success(self):
        for r in read(OUT/'candidates.csv'):
            if r['unrun'] or r['valid']=='0':
                self.assertFalse(r['strict'] or int(r['executed']))
            if r['strict']=='1':
                self.assertTrue(all(r[k]=='1' for k in ('fresh','seated60','home15','complete')))
