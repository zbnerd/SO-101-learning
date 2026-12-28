"""No checkpoints, camera or robot required for these regression checks."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase110_audit import audit
from phase110_data import (OUT, ROOT, FINAL, SPLITS, floor_features, read, separation, swept)
from phase110_height import HeightNet
from phase110_predict import Shadow, features
from phase110_score import architectures, counters, digest, disjoint


class PerceptionTests(unittest.TestCase):
    def test_separating_axes_and_gap(self):
        def gap(xy,a,b,theta=0):
            c,s = np.cos(theta),np.sin(theta)
            return separation(np.zeros((1,2)),np.eye(2)[None],np.array(a),np.array([xy]),
                              np.array([[[c,-s],[s,c]]]),np.array(b))[0]
        self.assertEqual(gap([0,0],[3,1],[1,3]),0)
        self.assertEqual(gap([2,0],[1,1],[1,1]),0)
        self.assertAlmostEqual(gap([5,6],[1,1],[1,1]),5000)
        self.assertAlmostEqual(gap([4,0],[1,1],[1,1],np.pi/4),(3-np.sqrt(2))*1000)
        self.assertAlmostEqual(gap([0,4],[1,1],[2,1],np.pi/2),1000)

    def test_sweep_includes_home_both_endpoints(self):
        a = np.ones(241)
        a[120] = 0
        self.assertFalse(swept(a).any())
        a[120] = 1
        a[0] = a[180] = 0
        np.testing.assert_array_equal(swept(a),[0,1,1,1,1,0,0,0])

    def test_stacked_returns(self):
        grid,_ = floor_features(np.array([[0.,0.,.004],[0.,0.,.110]]),[0,0])
        np.testing.assert_allclose(grid[:,20,20],[.110,.004])

    def test_input_contract(self):
        one = np.ones((10,3))
        with self.assertRaises(ValueError):
            features('dual','fourier',one,goal=np.zeros(2))
        with self.assertRaises(ValueError):
            features('pan','cnn',one*np.nan)
        with self.assertRaises(ValueError):
            Shadow.__new__(Shadow)(np.zeros(6),one)
        self.assertEqual(features('pan','cnn',one).shape,(1,1,64,64))
        both = features('dual','fourier',one,one,np.ones(2))
        self.assertEqual(both.shape,(1,1024,4))
        self.assertEqual(float(both[...,3].sum()),512)

    def test_symmetric_pooling(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(110)
            model = HeightNet('dual').eval()
            x = torch.randn(2,80,4)
            torch.testing.assert_close(model(x),model(x.flip(1)))

    def test_repeated_actions_distinct_from_scenes(self):
        y = np.array([[1,1],[0,1]],bool)
        r = counters(y,np.array([[.1,.2],[.5,.9]]),.5)
        self.assertEqual((r['misses'],r['missed_scenes'],r['false_stops']),(2,1,1))

    def test_no_reuse_or_motion(self):
        disjoint(SPLITS)
        for name,(_,n) in SPLITS.items():
            draws = read(OUT/(name+'_draws.csv'))
            self.assertEqual(sum(int(x['used']) for x in draws),n)
            for d in draws:
                self.assertNotIn(int(d['seed']),FINAL)
                self.assertEqual(int(d['commands']),0)
                if int(d['used']):
                    self.assertEqual((int(d['accepted']),int(d['contacts'])),(1,0))
        for r in read(OUT/'datasets.csv'):
            self.assertEqual(r['draw_sha'],digest(OUT/(r['split']+'_draws.csv')))

    def test_model_selection(self):
        frozen = json.loads((OUT/'freeze.json').read_bytes())
        for name,sha in frozen['code'].items():
            self.assertEqual(digest(ROOT/'research'/name),sha)
        for k in ('design','extension'):
            self.assertEqual(digest(OUT/(k+'.json')),frozen[k])
        scores = read(OUT/'val_scores.csv')
        for task,chosen in frozen['chosen'].items():
            rows = [r for r in scores if r['task']==task and r['model'] in architectures(task)]
            self.assertEqual(chosen,min(rows,key=lambda r:float(r['brier']))['model'])
            self.assertTrue(all(int(r['val_misses'])==0 for r in rows))
        training = read(OUT/'training.csv')
        curves = read(OUT/'curves.csv')
        self.assertEqual(len(training),16)
        self.assertEqual({r['checkpoint']:r['sha256'] for r in training},frozen['files'])
        for r in training:
            epochs = [x for x in curves if all(x[k]==r[k] for k in ('task','arch','seed'))]
            self.assertEqual(len(epochs),24 if r['task']=='pan' else 12)
            self.assertEqual(min(epochs,key=lambda x:float(x['val']))['epoch'],r['epoch'])

    def test_counterfactual(self):
        rows = audit('val')+audit('test')
        self.assertEqual([{k:str(v) for k,v in x.items() if v!=''} for x in read(OUT/'counterfactual.csv')],
                         [{k:str(v) for k,v in x.items()} for x in rows])
        for tag in ('val','test'):
            for r in read(OUT/(tag+'_pan.csv')):
                self.assertEqual(float(r['gap_mm'])==0,bool(int(r['contact'])))

    def test_occlusion_attribution(self):
        misses = read(OUT/'missed_floor.csv')
        for r in read(OUT/'visibility.csv'):
            subset = [m for m in misses if (m['split'],m['task'])==(r['split'],r['task'])]
            self.assertEqual(len(subset),int(r['misses']))
            self.assertEqual(len(subset),sum(int(r[k]) for k in ('blind','sampling','distinct')))
            for m in subset:
                key = 'depth' if int(m['pixels'])==0 else 'sampling' if int(m['changed_rows'])==0 else 'distinct'
                self.assertEqual(m['reason'],key)
            self.assertLessEqual(int(r['same_depth']),int(r['same_cloud']))

    def test_sensor_replay(self):
        rows = read(OUT/'inference.csv')
        self.assertEqual(sum(int(r['comparisons']) for r in rows),12)
        self.assertTrue(all(float(r['max_abs_probability'])<1e-5 for r in rows))
