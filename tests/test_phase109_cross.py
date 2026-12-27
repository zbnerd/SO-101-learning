"""Analytic geometry, calibration, observation order and physical ledger regressions."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_crossgrid import Camera,STEP,HALF,EDGE,PAD,GRID,VIEWS,pose,candidates,bound,residual
from phase109_crossaudit import covers
from phase109_crossscore import OUT,read,rejected,static,negatives,compare,tasks,changes,latency,report


class Geometry(unittest.TestCase):
    def setUp(self):
        self.cam = Camera(np.array([0.,0.,1.]),np.eye(3),48.,(101,101))
        self.one = np.zeros((1,2))

    def test_strict_upper_bound_and_empty(self):
        self.assertEqual(bound(self.one[:0]),dict(cells=0,status='no_support'))
        self.assertAlmostEqual(bound(self.one)['upper_mm'],2000*HALF)
        d = np.sqrt(EDGE**2-STEP**2)-STEP
        for offset,expected in [(-1e-9,'continue_checks'),(0,'unseen_space'),(1e-9,'unseen_space')]:
            cells = np.array([[0.,0.],[d+offset,0.]])
            self.assertEqual(bound(cells)['status'],expected)

    def test_far_return_and_blocked_ray(self):
        for depth,expected in [(1.,0),(.90,1),(.976+PAD,1),(.976+PAD+1e-6,0)]:
            result = residual(self.one,(np.full(self.cam.shape,depth),self.cam))
            self.assertEqual(len(result),expected)
        # Out-of-frame cells are unknown even with a distant background.
        a = np.array([[2.,2.]])
        self.assertTrue(np.array_equal(residual(a,(np.ones(self.cam.shape),self.cam)),a))

    def test_pixel_must_cross_common_interior(self):
        # Two neighbouring pixels at this range can be in different cells.
        depth = np.full(self.cam.shape,.92)
        depth[50,52] = 1.
        self.assertEqual(len(residual(self.one,(depth,self.cam))),1)
        depth[50,51] = 1.
        self.assertEqual(len(residual(self.one,(depth,self.cam))),0)

    def test_invalid_depth_and_pose(self):
        for v in (np.nan,np.inf,0.,-1.):
            with self.assertRaisesRegex(ValueError,'invalid_depth'):
                residual(self.one,(np.full(self.cam.shape,v),self.cam))
        with self.assertRaises(ValueError):
            residual(self.one,(np.ones((10,10)),self.cam))
        self.cam.rotation[0,0] = .9
        with self.assertRaises(ValueError):
            residual(self.one,(np.ones(self.cam.shape),self.cam))
        for b in ([],[0.],[0.,np.nan]):
            with self.assertRaisesRegex(ValueError,'invalid_bin'):
                candidates(b)

    def test_edges_and_safe_exclusion(self):
        self.assertTrue(covers(GRID,[[-.29,-.385],[.53,.385],[.172,0.],[0.,-.172]]))
        self.assertLess(.110+HALF+.004,.105+EDGE/2)
        self.assertTrue(covers(candidates([.19,0.]),[[.309,0.]]))

    def test_optical_axis(self):
        for angle in VIEWS:
            origin,R = pose(angle)
            np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(R),1.)
            camera = Camera(origin,R,48.,(101,101))
            np.testing.assert_allclose(camera.plane([[50,50]],0),[[.12,0,0]],atol=1e-9)


class Ledger(unittest.TestCase):
    def check_csv(self,name,records):
        for row,saved in zip(records,read(OUT/name),strict=True):
            self.assertEqual({k:str(row.get(k,'')) for k in saved},saved)


class Checks(Ledger):
    def test_setup_failures_excluded(self):
        rows = list(rejected())
        self.check_csv('excluded.csv',rows)
        self.assertEqual(sum(r['records'] for r in rows),444)
        self.assertEqual(sum(r['affected_arm'] for r in rows),212)
        self.assertFalse(any(r['views'] for r in rows))

    def test_arm_shadow_and_height(self):
        rows = list(static())
        self.check_csv('views.csv',rows)
        index = {(x['group'],x['view']):x for x in rows}
        self.assertEqual(index['pilot_low','a270']['continued'],0)
        self.assertEqual(index['pilot_high','a270']['continued'],13)
        for name,visible,hidden in [('a180',0,100),('a90',2,100),('a270',97,99)]:
            row = index['all',name]
            self.assertEqual((row['eligible'],row['continued'],row['hide_robot']),(100,visible,hidden))
        self.assertEqual(index['all','both']['continued'],100)

    def test_two_block_challenge(self):
        data = negatives()
        self.check_csv('negative.csv',data)
        self.assertEqual(len(data),116)
        self.assertEqual(sum(x['views'] for x in data),112)
        self.assertTrue(all(x['views']==x['identical'] for x in data))
        self.assertFalse(any(x['Cross'] or x['Lock'] or x['Cross_steps'] for x in data))
        for key,n,block in [('previous',11,'hidden_original'),('more',14,'hidden_added')]:
            approved = [x for x in data if x['cohort']==key and x['Span']]
            self.assertEqual(len(approved),n)
            self.assertTrue(all(x[block] and x['Cross_stop']=='unseen_space' and x['views']==2 for x in approved))

    def test_fresh_screen(self):
        self.assertEqual(Counter(x['excluded'] for x in read(OUT/'grid.csv')),
                         {'':56,'overlap_margin':13,'near_block':3})
        rows = read(OUT/'screen.csv')
        self.assertEqual((len(rows),sum(int(r['include']) for r in rows)),(49,12))

    def test_actual_centres_in_domain(self):
        measured = read(OUT/'margin.csv')
        self.assertEqual(Counter(x['cohort'] for x in measured),dict(single=128,previous=60,more=56))
        for x in measured:
            self.assertGreaterEqual(float(x['min_base_mm']),172.)
            self.assertGreaterEqual(float(x['min_bin_mm']),140.)
            if x['separation_mm']:
                self.assertGreaterEqual(float(x['separation_mm']),28.)
            if x['certified']=='1':
                self.assertGreater(float(x['min_cover_margin_mm']),0.)

    def test_unknown_bin_probe(self):
        from phase109_crossbin import OFFSETS
        rows = read(OUT/'bin.csv')
        expected = {(x['seed'],a,str(mm)) for x in read(OUT/'single.csv') if x['gate']=='unknown'
                    for a in ('x','y') for mm in OFFSETS}
        self.assertEqual({(x['seed'],x['axis'],x['offset_mm']) for x in rows},expected)
        self.assertEqual(len(rows),352)
        self.assertTrue(all(x['no_arm_top']=='clear' and x['extra']!='clear' and x['ready']=='0' for x in rows))


class Rollouts(Ledger):
    @classmethod
    def setUpClass(cls):
        cls.rows = compare()

    def test_paired_regression(self):
        self.check_csv('paired.csv',self.rows)
        self.check_csv('changes.csv',changes(self.rows))
        self.check_csv('tasks.csv',tasks(self.rows))
        slices = {x['group']:x for x in tasks(self.rows)}
        self.assertEqual(slices['previous']['clean_recovered'],41)
        self.assertEqual(slices['new']['clean_recovered'],7)
        self.assertEqual(slices['new']['recovered'],4)
        self.assertEqual(slices['all']['n'],128)
        self.assertEqual(slices['all']['lock_plan'],0)
        self.assertEqual(slices['all']['plate_gain'],0)
        self.assertTrue(all(x['cross_plan']==x['plate_plan'] for x in self.rows if x['views']))

    def test_cameras_ran_before_moving(self):
        self.assertEqual(Counter(x['views'] for x in self.rows),{0:29,1:96,2:3})
        self.assertEqual({x['seed'] for x in self.rows if x['views']==2},{'6121018','6163032','6163058'})
        self.assertTrue(all(x['views']==x['identical'] for x in self.rows))
        for x in self.rows:
            if not x['views']:
                self.assertFalse(x['steps'] or x['cross_plan'])
            else:
                self.assertEqual(x['check'],'continue_checks')
                self.assertLess(float(x['upper_mm']),28)

    def test_sigma_threshold_is_not_rounded(self):
        changed, = [x for x in self.rows if x.get('sigma_changed')]
        self.assertEqual((changed['seed'],changed['local_sigma_mm']),('6123076',4.0))
        self.assertGreater(changed['run_sigma_mm'],4.)
        self.assertEqual(changed['gate'],'sigma_limit')
        self.assertFalse(changed['views'] or changed['steps'] or changed['cross_plan'])

    def test_interlocks_and_receipts(self):
        dual = negatives()
        self.check_csv('latency.csv',latency(self.rows,dual))
        result = report(self.rows,dual)
        self.assertEqual(result,json.loads((OUT/'summary.json').read_bytes()))
        self.assertEqual(result['rollouts'],152)
        self.assertFalse(any(result['incidents'].values()))
        self.assertEqual((result['cameras'],result['identical']),(214,214))
        for x in self.rows:
            if x['recovered']:
                self.assertTrue(x['hold'] and x['fresh'] and x['seated60'] and x['home15'] and x['home'])
