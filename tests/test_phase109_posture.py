"""Posture study. Check continuous bounds, frozen assignments and independently scored episodes."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
from phase109_shoulder import OUT, bound, clearance
from phase109_postalloc import protocol
from phase109_recovery_score import read


class Geometry(unittest.TestCase):
    def test_vertical_overlap_and_rotation_sign(self):
        # A rotating box corner remains inside the inflated disc. Sign is fixed by shoulder_pan.
        q = np.linspace(-1.9,1.9,41)
        x = .0388353+.05*np.cos(q)+.02*np.sin(q)
        y = .02*np.cos(q)-.05*np.sin(q)
        np.testing.assert_allclose(clearance(q,x,y,0.,14.),-14,atol=1e-10)
        self.assertAlmostEqual(clearance(0.,.0388353+.05+.131,0.,117,14),0)
        self.assertLess(clearance(0.,.17,0.,117,14),0)
        self.assertGreater(clearance(0.,.26,-.15,117,14),0)

    def test_not_a_zero_angle_only_check(self):
        # A marginal failure at the center does not certify exclusion from the entire interval.
        x = .0388353+.05+np.sqrt(.13099**2-.045**2)
        example = bound(x,-.065,117,14)
        self.assertLess(example['zero_mm'],0)
        self.assertGreater(example['home_upper_mm'],0)
        obs = read(OUT/'shoulder.csv')
        self.assertEqual(len(obs),3)
        for r in obs:
            args = [float(r[k]) for k in ('center_x','center_y','radius_mm','pad_mm')]
            upper = bound(*args)['home_upper_mm']
            self.assertAlmostEqual(float(r['home_upper_mm']),upper)
            self.assertLess(upper,0)
            self.assertLessEqual(clearance(np.linspace(-.01,.01,30001),*args).max(),upper)

    def test_static_label_control_is_separate(self):
        meta = json.loads((OUT/'calibration.json').read_bytes())
        self.assertLess(meta['max_error_mm'],1e-9)
        self.assertEqual(meta['samples'],1203)
        rows = read(OUT/'physical.csv')
        self.assertEqual(len(rows),402)
        self.assertTrue(all(r['contacts']==r['issued']=='0' and float(r['lower_mm'])>19 for r in rows))


class Assignments(unittest.TestCase):
    def test_seed_scene_and_group(self):
        spec = protocol()
        self.assertEqual(spec,json.loads((OUT/'protocol.json').read_bytes()))
        self.assertEqual(Counter(s['group'] for s in spec['pilot']),dict(narrow=4,bin=4,both=4))
        for key in ('seed','scene'):
            self.assertEqual(len({s[key] for s in spec['pilot']}),12)
        self.assertEqual(len(set(spec['factorial'])),12)

    def test_matched_rollouts_and_scoring(self):
        from phase109_postscore import load, evaluate
        spec,rows = load()
        self.assertEqual(len(rows),92)
        for (seed,mode),(r,aux) in rows.items():
            info,sweeps = evaluate(r,aux,spec)
            if seed in spec['blocked']:
                self.assertEqual((info['stop'],int(info['issued'])),('SAFE_STOP',0))
                self.assertTrue(sweeps)
                self.assertEqual(info['pan_pairs'],len(sweeps))
                self.assertEqual(info['cross_zero'],len(sweeps))
                self.assertEqual(info['shoulder'],len(sweeps))
                self.assertTrue(all(float(s['upper_mm'])<0<float(s['start_mm']) for s in sweeps))
            if int(info['recovered']):
                self.assertGreaterEqual(info['slack'],0)
            if info['reason']=='horizon':
                self.assertEqual(r['steps'],'18000')
                self.assertEqual(info['recovered'],'0')
        self.assertTrue(all(r['included']=='0' for r in read(OUT/'interrupted.csv')))

    def test_no_label_or_scoring_module_in_controller_bundles(self):
        from phase109_book import bundle
        from phase109_postscore import JOBS
        from zipfile import ZipFile
        from io import BytesIO
        for job in JOBS:
            with ZipFile(BytesIO(bundle(job))) as z:
                for name in ('phase109_shoulder.py','phase109_postscore.py','physical.csv','paired.csv'):
                    self.assertNotIn(name,z.namelist())
                self.assertIn('phase09_fsm_core.py',z.namelist())
                self.assertIn('phase109_settle.py',z.namelist())
                self.assertIn('phase09_gates_chain.py',z.namelist())
