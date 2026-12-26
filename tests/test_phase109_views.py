"""Frozen scene allocation, two-view checks and independently recomputed completion."""
from collections import Counter
from contextlib import chdir
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
from phase109_viewscore import OUT,FIRST,read,design,load,inspect_views,bundle


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Legacy modules read allocation and camera metadata on import.
        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(sys,'argv',['test','look109']):
            with ZipFile(BytesIO(bundle('viewpair'))) as z:
                for key in ('protocol','posture','records','allocation'):
                    Path(key+'.json').write_bytes(z.read(key+'.json'))
            import phase109_viewpair
            cls.policy = phase109_viewpair

    def test_occlusion_only(self):
        cube = SimpleNamespace(class_name='block',status='visible')
        bucket = SimpleNamespace(class_name='round_bin',status='occluded')
        def request(items,orphan=0):
            return self.policy.eligible(items,'round_bin',orphan)
        self.assertTrue(request([cube,bucket]))
        self.assertFalse(request([cube,bucket],1))
        self.assertFalse(request([cube,bucket,cube]))
        self.assertFalse(request([bucket]))
        self.assertFalse(request([cube,cube]))
        bucket.status = 'visible'
        self.assertFalse(request([cube,bucket]))
        cube.status = 'occluded'
        self.assertTrue(request([cube,bucket]))
        for status in ('unknown','uncertain','height_mismatch'):
            cube.status = status
            self.assertFalse(request([cube,bucket]))

    def test_fixed_policy_uses_bin_side(self):
        for y in (-.14,.09):
            self.assertEqual(self.policy.goal(SimpleNamespace(center=[.15,y])),np.sign(y)*.7)
        self.assertEqual(len(set(self.policy.CENTERS)),5)
        self.assertTrue(all(abs(x)+.043<=.18 for x in self.policy.CENTERS))

    def test_no_metric_or_label_inputs(self):
        with ZipFile(BytesIO(bundle('viewnew'))) as z:
            self.assertIn('phase109_viewpair.py',z.namelist())
            self.assertIn('phase109_firstgate.py',z.namelist())
            for name in ('phase109_viewaudit.py','phase109_viewalloc.py','phase109_viewlook.py',
                         'phase109_viewscore.py','phase109_viewgrid.py','screen.csv','paired.csv',
                         'visibility.csv','refined.csv','pan.csv','grid.csv'):
                self.assertNotIn(name,z.namelist())
            for group in json.loads(z.read('fixtures.json')).values():
                for x in group:
                    self.assertEqual(set(x),{'group','seed','scene','split'})

    def test_unchanged_safety_modules(self):
        base = json.loads((FIRST/'firstobs/setup.json').read_bytes())['source']
        for job in ('viewpair','viewnew','viewbase'):
            current = json.loads((OUT/job/'setup.json').read_bytes())['source']
            self.assertTrue(all(current[k]==v for k,v in base.items()))


class Ledger(unittest.TestCase):
    def test_fresh_cohorts(self):
        groups = design()
        self.assertEqual(len(groups),39)
        self.assertEqual({k for k,v in groups.items() if v=='focus'},{'5943002','5943004'})
        self.assertEqual(Counter(groups.values()),dict(focus=2,success=13,veto=4,random=12,occlusion=8))

    def test_view_candidates_not_counted_as_success(self):
        for name,n,counts in [('grid',345,(0,48)),('refined',78,(14,26))]:
            rows = read(OUT/(name+'.csv'))
            for seed,count in zip(('5943002','5943004'),counts):
                scope = [x for x in rows if x['seed']==seed]
                self.assertEqual(len(scope),n)
                self.assertEqual(sum(int(x['necessary']) for x in scope),count)
                for r in scope:
                    if r['necessary']=='1':
                        self.assertEqual(r['count'],'2')
                        self.assertEqual(r['status'],'clear')
                        self.assertTrue(all(r[k]=='0' for k in ('orphan','small_high','large_high',
                                                                'small_edge','large_edge')))
        self.assertTrue(all(x['gate']=='blind_zone' and x['steps']=='0' for x in read(OUT/'pan.csv')))

    def test_full_chain(self):
        runs = json.loads((OUT/'runs.json').read_bytes())
        prev, = json.loads((FIRST/'runs.json').read_bytes())
        actual = {r['id'].split('-')[-1]:load(r['id'].split('-')[-1],r) for r in [prev,*runs]}
        rows = read(OUT/'paired.csv')
        self.assertEqual(len(rows),39)
        self.assertEqual({r['seed']:r['cohort'] for r in rows},design())
        for row in rows:
            seed = row['seed']
            old,new = ('firstobs','viewpair') if seed in actual['firstobs'] else ('viewbase','viewnew')
            base = actual[old][seed][0]
            trial,trace,_ = actual[new][seed]
            self.assertEqual(base['initial'],trial['initial'])
            self.assertEqual(row['recovered'],trial['recovered'])
            self.assertEqual(row['before_recovered'],base['recovered'])
            if row['cohort']=='success':
                self.assertEqual(base['sha256'],trial['sha256'])
            if row['cohort']=='focus':
                evidence = inspect_views(trace)
                self.assertEqual(evidence['confirmed'],1)
                self.assertEqual(evidence['y2_mm']-evidence['y1_mm'],86)
                self.assertEqual(evidence['shoulder'],'continue_checks')
                self.assertEqual(trial['recovered'],'1')
                self.assertEqual(trial['stop'],'COMPLETE')
                self.assertTrue(all(trial[k]=='1' for k in ('selected','hold','seated60','verified','home15','home')))
                self.assertFalse(any(int(trial[k]) for k in ('wrong','collision','drop','unexpected')))
            if row['arrived']=='1' and row['confirmed']=='0':
                self.assertEqual(trial['issued'],'0')

    def test_occlusion_labels_are_independent(self):
        rows = read(OUT/'visibility.csv')
        confirmed = {r['seed']:r for r in read(OUT/'paired.csv') if r['confirmed']=='1'}
        self.assertEqual(len(confirmed),6)
        self.assertEqual({x['seed'] for x in rows},set(confirmed))
        for seed,pair in confirmed.items():
            initial = [x for x in rows if x['stage']=='before' and x['seed']==seed]
            after = [x for x in rows if x['stage']=='after' and x['seed']==seed]
            self.assertEqual(len(initial),2)
            self.assertTrue(any(int(x['high_px']) for x in initial))
            positions = {int(pair[k]) for k in ('y1_mm','y2_mm')}
            full = {(y,f,k) for y in positions for f in range(80,85) for k in ('round_bin','block')}
            self.assertEqual({(round(1000*float(x['shift'])),int(x['frame']),x['label'])
                              for x in after},full)
            for x in after:
                self.assertAlmostEqual(float(x['pan']),float(pair['actual_rad']),places=6)
                self.assertEqual(float(x['hidden']),0)
                self.assertEqual(x['visible_px'],x['full_px'])
            self.assertEqual(len(after),20)
            self.assertEqual(Counter(x['label'] for x in after),dict(round_bin=10,block=10))
            self.assertTrue(all(x['orphan']==x['high_px']=='0' for x in after))
