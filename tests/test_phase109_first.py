"""First accepted bin check, paired replays and conditional error distributions."""
from collections import Counter
from contextlib import chdir
from hashlib import sha256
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
from phase109_firstgate import check, gap_mm
from phase109_firstscore import audit_dependency
from phase109_observations import OUT, PRIOR, assign, read
from phase109_book import PREV, bundle


class Shoulder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(sys,'argv',['test','look109']):
            Path('protocol.json').write_bytes((ROOT/'results/phase09-pair-v1/protocol.json').read_bytes())
            Path('records.json').write_text(json.dumps(json.loads((PREV/'zo-bank/runtime.json').read_bytes())['config']))
            Path('allocation.json').write_bytes((PREV/'zo-bank.json').read_bytes())
            import phase109_shell

    def setUp(self):
        self.bin = SimpleNamespace(center=np.array([.21034925,-.06818031]),outer=np.array([.208,.208]),
            height=.048,confidence=1.,floor=.004,uncertainty=.004,yaw=0.,coverage=1.,
            status='clear',name='round_bin',count=25)

    def test_insufficient_observation(self):
        self.assertEqual(check(None,0.),dict(status='unknown'))
        self.assertEqual(check(self.bin,np.nan),dict(status='unknown'))
        for update in (dict(status='occluded'),dict(coverage=.95),dict(name='square_bin'),
                       dict(center=[np.nan,0.]),dict(uncertainty=.0039)):
            self.assertEqual(check(SimpleNamespace(**(vars(self.bin)|update)),0.),dict(status='unknown'))

    def test_current_and_home_are_independent(self):
        b = self.bin
        r = check(b,-1.4)
        self.assertAlmostEqual(r['required_mm'],131.)
        self.assertGreater(r['current_mm'],0)
        self.assertLess(r['home_upper_mm'],0)
        self.assertEqual(r['status'],'placement_infeasible')
        b.center = [.0388353+.05+np.sqrt(.13099**2-.045**2),-.065]
        r = check(b,0.)
        self.assertLess(r['zero_mm'],0)
        self.assertGreater(r['home_upper_mm'],0)
        self.assertEqual(r['status'],'start_blocked')
        self.assertEqual(check(b,-1.4)['status'],'continue_checks')
        b.uncertainty = .0045
        b.outer = [.211,.211]
        self.assertAlmostEqual(check(b,0.)['required_mm'],132.)

    def test_analytic_matches_prior_sweeps(self):
        evidence = audit_dependency()
        self.assertEqual(evidence,json.loads((OUT/'dependencies.json').read_bytes()))
        for r in evidence['prior_observations']:
            center = [r['center_x'],r['center_y']]
            gap = gap_mm(center,np.linspace(-.01,.01,30001),r['required_mm'])
            self.assertLessEqual(gap.max(),r['home_upper_mm'])


class Replays(unittest.TestCase):
    def test_frozen_allocation_and_missingness(self):
        a = assign()
        self.assertEqual([{k:str(v) for k,v in r.items()} for r in a],read(OUT/'alloc.csv'))
        for key in ('seed','scene'):
            self.assertFalse({str(x[key]) for x in a} & {x[key] for x in read(PRIOR/'trials.csv')})
        rows = read(OUT/'errors.csv')
        self.assertEqual(len(rows),300)
        self.assertEqual(Counter(x['source'] for x in rows),dict(stationary=228,look=31,unknown=41))
        for x in rows:
            if x['gate']=='unknown':
                self.assertEqual([x[k] for k in ('center_mm','radial_mm','zero_mm')],['']*3)
            else:
                self.assertEqual(x['gate']=='placement_infeasible',float(x['home_upper_mm'])<=0)
                self.assertAlmostEqual(float(x['center_mm']),np.hypot(float(x['dx_mm']),float(x['dy_mm'])))
                self.assertAlmostEqual(float(x['outside_mm']),float(x['center_mm'])-float(x['radial_mm']))
        for r in read(OUT/'quantiles.csv'):
            values = [float(x[r['metric']]) for x in rows if x['source']!='unknown'
                      and r['part'] in ('all',x['part']) and r['source'] in ('available',x['source'])]
            self.assertEqual(len(values),int(r['n']))
            self.assertAlmostEqual(np.percentile(values,95),float(r['p95']))

    def test_all_rejections_retained(self):
        paired = read(OUT/'paired.csv')
        self.assertEqual(len(paired),19)
        self.assertEqual(sum(int(r['success']) for r in paired),13)
        self.assertTrue(all(x['success']==x['prior_success'] for x in paired))
        early = [r for r in paired if r['decision']=='placement_infeasible']
        self.assertEqual({r['seed'] for r in early},{'4851002','4851022','5942000'})
        for x in early:
            self.assertEqual(x['ticks'],x['first_tick'])
            self.assertEqual(x['choices'],x['issued'])
            self.assertEqual(x['choices'],'0')
        self.assertEqual({x['seed'] for x in paired if x['decision']=='unknown'},{'5942202'})
        self.assertEqual({x['seed'] for x in paired if x['reason']=='target_scene'},{'5943002','5943004'})

    def test_mask_and_strip_are_different(self):
        rows = [r for r in read(OUT/'visibility.csv') if r['frame']=='2']
        self.assertEqual(len(rows),4)
        self.assertTrue(all(int(r['on_mask_px'])==0 for r in rows))
        self.assertEqual({(r['seed'],r['label']):int(r['high_px']) for r in rows},
            {('5943002','round_bin'):68,('5943002','block'):0,('5943004','round_bin'):58,('5943004','block'):18})

    def test_hold_missing_observations_out_of_policy(self):
        oracle = {x['seed']:x for x in read(OUT/'oracle19.csv')}
        self.assertEqual(oracle['5942202']['observed_zero_mm'],'')
        self.assertLess(float(oracle['5942202']['oracle_home_upper_mm']),0)
        self.assertEqual([k for k,r in oracle.items() if r['changed']=='1'],['4851022'])
        self.assertGreater(float(oracle['4851022']['oracle_zero_mm']),0)
        coverage = [x for x in read(OUT/'missingness.csv') if x['part']=='all']
        self.assertEqual({r['oracle_131mm']:int(r['unknown']) for r in coverage},
                         {'excluded':41,'not_excluded':0})
        self.assertEqual(sum(int(r['n']) for r in coverage),300)

    def test_code_and_receipts(self):
        raw = bundle('firstobs')
        run, = json.loads((OUT/'runs.json').read_bytes())
        self.assertEqual(sha256(raw).hexdigest(),run['bundle'])
        for name,digest in run['metrics'].items():
            self.assertEqual(sha256((OUT/'firstobs'/name).read_bytes()).hexdigest(),digest)
        with ZipFile(BytesIO(raw)) as z:
            self.assertIn('phase109_firstgate.py',z.namelist())
            for file in ('phase109_firstscore.py','phase109_failure_views.py','phase109_observations.py',
                         'errors.csv','visibility.csv','oracle19.csv','missingness.csv'):
                self.assertNotIn(file,z.namelist())
