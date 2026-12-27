"""Regress the observation-only veto, obscured camera controls and paired task receipts."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_diameter import decision,diameter,BATCH
from phase109_spanrays import blocked_pixels
from phase109_spanscore import OUT,read,compare,totals,probe,timing,screen,screen_counts,summary


class Diameter(unittest.TestCase):
    empty = np.empty((0,3))

    def test_horizontal_closed_boundary(self):
        a = np.array([[0.,0.,.35]])
        b = np.array([[.048,0.,.01]])
        self.assertEqual(decision(a,b)['status'],'continue_checks')
        b[0,0] = np.nextafter(.048,1)
        self.assertEqual(decision(a,b)['status'],'wide_foreground')

    def test_cross_batch_and_cross_view(self):
        pts = np.zeros((BATCH*2+1,3))
        pts[0,1],pts[-1,1] = -.023,.026
        for n in (0,1,BATCH,len(pts)):
            self.assertAlmostEqual(diameter(pts[:n],pts[n:]),.049)
            self.assertEqual(decision(pts[:n],pts[n:])['status'],'wide_foreground')

    def test_no_approval_without_evidence(self):
        for pts in (self.empty,np.zeros((1,3))):
            self.assertEqual(decision(self.empty,pts)['status'],'continue_checks')

    def test_small_diameter_does_not_prove_one_block(self):
        # Equilateral triangle with circumradius 47/sqrt(3) > 24 mm.
        pts = np.array([[0.,0.,0.],[.047,0.,0.],[.0235,.0235*np.sqrt(3),0.]])
        self.assertEqual(decision(pts,self.empty)['status'],'continue_checks')
        self.assertGreater(np.linalg.norm(pts-pts.mean(axis=0),axis=1).min(),.024)

    def test_invalid_points(self):
        for pts in (np.zeros((2,2)),np.full((1,3),np.nan),np.full((3,3),np.inf)):
            with self.assertRaises(ValueError):
                diameter(self.empty,pts)


class Reference(unittest.TestCase):
    def packet(self,depth):
        rays = np.array([[-1.,0.,-1.],[-1.,2.,-1.],[1.,0.,1.]])
        camera = SimpleNamespace(shape=(1,3),origin=np.array([.8,0.,.5]),rays=lambda xy:rays)
        return {'front':(np.ones((1,3)),camera)},{'front':np.array([[depth,.1,.1]])}

    def test_only_reference_rays_hitting_the_table(self):
        self.assertEqual(blocked_pixels(self.packet(.1)),1)
        self.assertEqual(blocked_pixels(self.packet(.5)),0)

    def test_invalid_depth(self):
        for depth in [0,-1,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                blocked_pixels(self.packet(depth))

    def test_over_rejection_with_a_plate(self):
        rows = read(OUT/'reference.csv')
        self.assertEqual(len(rows),208)
        self.assertEqual(len({x['seed'] for x in rows}),104)
        self.assertTrue(all((int(x['blocked'])>0)==(x['width']=='30') for x in rows))


class Ledgers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dual = probe()
        cls.hidden = screen()
        cls.single = compare()

    def check_csv(self,name,records):
        for row,saved in zip(records,read(OUT/name),strict=True):
            self.assertEqual({k:str(row.get(k,'')) for k in saved},saved)

    def test_order_and_timing(self):
        self.check_csv('dual.csv',self.dual)
        self.check_csv('time.csv',timing(self.dual))
        self.assertEqual(Counter(r['first'] for r in self.dual),dict(Guard=77,Span=77))
        self.assertEqual(sum(r['base_look'] for r in self.dual),13)
        self.assertEqual(sum(r['base_steps'] for r in self.dual),7020)
        self.assertFalse(any(r['steps'] or r['plan'] or r['base_plan'] for r in self.dual))

    def test_unknown_is_not_a_diameter_veto(self):
        self.assertEqual(Counter(r['stop'] for r in self.dual),dict(wide_foreground=139,blind_zone=15))
        self.assertTrue(all(bool(x['diameter_mm'])==(x['stop']=='wide_foreground') for x in self.dual))
        self.assertTrue(all(x['base_stop']=='blind_zone' for x in self.dual if not x['diameter_mm']))

    def test_obscured_front_and_top(self):
        self.check_csv('conditions.csv',screen_counts(self.hidden))
        self.check_csv('occluded.csv',self.hidden)
        self.assertEqual(len(self.hidden),60)
        self.assertEqual(len(set(r['parent'] for r in self.hidden)),12)
        self.assertEqual(sum(r['both_hidden'] for r in self.hidden),31)
        self.assertFalse(any(r['Protected'] for r in self.hidden))
        self.assertEqual(sum(r['Span'] for r in self.hidden),11)
        self.assertTrue(all(r['Span']==r['Guard'] for r in self.hidden))
        self.assertEqual(len({x['parent'] for x in self.hidden if x['Span']}),6)
        for r in self.hidden:
            if r['Span']:
                self.assertTrue(r['both_hidden'] and r['blocked'] and r['diameter_mm']<=48)
                self.assertEqual(r['Protected_stop'],'front_obstruction')
                self.assertLess(r['Span_second_mm'],2)
                self.assertGreater(r['Span_original_mm'],74)
            if r['background']=='new':
                self.assertEqual(r['blocked'],0)
                self.assertEqual(r['Span_stop'],'wide_foreground')

    def test_completion(self):
        self.check_csv('paired.csv',self.single)
        self.check_csv('tasks.csv',totals(self.single))
        self.assertEqual(len(self.single),104)
        self.assertEqual(sum(r['base_recovered'] for r in self.single if r['job']!='spannew'),33)
        self.assertTrue(all(x['same'] and x['recovered']==x['base_recovered'] for x in self.single))
        self.assertTrue(all(x['stop']==x['base_stop'] for x in self.single))
        self.assertTrue(all(x['final'] for x in self.single if x['selected']))
        self.assertTrue(any(not x['checked'] and x['recovered'] for x in self.single))

    def test_shoulder_veto_precedes_diameter(self):
        previous = [r for r in self.single if r['job']!='spannew']
        self.assertEqual(Counter(x['first'] for x in previous),
                         dict(continue_checks=63,placement_infeasible=3,unknown=14))
        for row in self.single:
            if row['first']=='placement_infeasible':
                self.assertFalse(row['checked'] or row['steps'] or row['final'])
            if row['first']=='unknown':
                self.assertFalse(row['checked'])

    def test_fresh_scene_selection(self):
        rows = [r for r in self.single if r['job']=='spannew']
        self.assertEqual(Counter(x['group'] for x in rows),dict(random=12,positive=12))
        self.assertEqual(len(read(OUT/'screen.csv')),76)

    def test_rejected_candidates(self):
        from phase109_spanreject import rejected
        data = list(rejected())
        self.check_csv('rejected.csv',data)
        self.assertEqual(len(data),18)
        fresh = [r for r in data if r['job']=='spannew']
        self.assertEqual(len(fresh),7)
        self.assertEqual(sum(r['rate'] for r in fresh),3)
        self.assertEqual(sum(r['initial'] for r in fresh),54)
        self.assertEqual(sum(r['envelope'] for r in fresh),153)
        for row in data:
            if row['initial']:
                self.assertLess(row['best_start_mm'],0)
            if row['envelope']:
                self.assertLess(row['max_gap_mm'],0)
                self.assertLessEqual(row['left_rad'],row['shared_rad'])
                self.assertLessEqual(row['shared_rad'],row['right_rad'])

    def test_receipts(self):
        result = summary(self.single,self.dual,self.hidden)
        self.assertEqual(result,json.loads((OUT/'summary.json').read_bytes()))
        self.assertEqual(result['rollouts'],128)
        self.assertFalse(any(result['incidents'].values()))
