"""Deterministic mathematical checks and paired Phase 10.9 recovery ledger tests."""
import csv
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from contextlib import chdir
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'research'))
OUT = ROOT/'results/phase10-recovery-v1'


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Legacy controller imports metadata at import time. Same files as the CPU bundle.
        from phase109_book import PREV
        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(sys, 'argv', ['test', 'look109']):
            Path('protocol.json').write_bytes((ROOT/'results/phase09-pair-v1/protocol.json').read_bytes())
            runtime = json.loads((PREV/'zo-bank/runtime.json').read_bytes())
            Path('records.json').write_text(json.dumps(runtime['config']))
            Path('allocation.json').write_bytes((PREV/'zo-bank.json').read_bytes())
            import phase109_shell
            cls.shell = phase109_shell

    def test_projection_vs_explicit_eight_corners(self):
        rng = np.random.default_rng(109)
        n = 1000
        rot = Rotation.random(n, random_state=rng).as_matrix()
        delta = rng.normal(0, .15, (n, 3))
        half = rng.uniform(.001, .08, (n,3))
        corners = np.array(list(product([-1,1],repeat=3)))
        pts = delta[:,None]+(corners*half[:,None])@rot.transpose(0,2,1)
        lower = self.shell.projection(delta, rot, half, .117)
        exact = (pts@self.shell.NORMALS.T).min(1).max(1)-.117
        np.testing.assert_allclose(lower,exact,atol=1e-12)
        # A real point in the cylinder cannot be certified clear.
        touch = np.linalg.norm(pts[:,:,:2],axis=2).min(1)<=.117
        self.assertTrue(touch.any())
        self.assertTrue((lower[touch] <= 0).all())

    def test_no_grant_for_unknown_or_incompatible_rim(self):
        b = dict(center=np.array([.15,.08]), outer=np.array([.208,.208]), height=.048,
                 confidence=1., floor=.004, uncertainty=.004, yaw=0., coverage=1.,
                 status='clear', name='round_bin', count=25)
        obj = SimpleNamespace(**b)
        self.assertTrue(self.shell.certified(obj))
        self.assertTrue(np.allclose(self.shell.shape(obj), [.117,.05]))
        for bad in [dict(name='square_bin'), dict(status='occupied'), dict(status='occluded'),
                    dict(coverage=.93), dict(count=0), dict(floor=np.nan), dict(height=.06),
                    dict(outer=np.array([.21,.20])), dict(outer=np.array([.191,.191])),
                    dict(uncertainty=.002), dict(center=[0,np.nan])]:
            self.assertFalse(self.shell.certified(SimpleNamespace(**(b|bad))),bad)

    def test_only_destination_link_changes(self):
        # A robot box in an empty corner and the payload at the same point.
        shell = self.shell
        pl = SimpleNamespace(robot=np.array([0]), bounds=np.array([[0,0,0,.01,.01,.01]]),
             p=SimpleNamespace(d=SimpleNamespace(geom_xmat=np.eye(3)[None])))
        c = np.array([[.112,.112,.025]]*2)
        e = np.full((2,3),.01)
        xyz = np.array([[0,0,.025],[.112,.112,.025]])
        sizes = np.tile([.117,.117,.025],(2,1))
        old = shell.gap(c,e,xyz,sizes)
        new = shell.bounds(pl,c,e,xyz,sizes,.014)
        self.assertLess(old[0,0],0)
        self.assertGreater(new[0,0],.014)
        np.testing.assert_array_equal(old[:,1],new[:,1])
        np.testing.assert_array_equal(old[-1],new[-1])
        self.assertLess(new.min(),0)
        self.assertIs(shell.RoundEnvelope.__mro__[2],shell.Solid)

    def test_inner_is_blocked_not_counted(self):
        endpoints = {r['case']:r for r in read(OUT/'endpoints.csv')}
        self.assertEqual(int(endpoints['inner']['contacts']),729)
        self.assertEqual(int(endpoints['clear']['contacts']),0)
        for r in read(OUT/'controls.csv'):
            if r['case']=='clear':
                self.assertEqual(r['strict'],'1')
            elif r['case']=='sealed':
                self.assertEqual((r['allowed'],r['issued']), ('0',''))
            else:
                self.assertEqual((r['seated60'],r['complete'],r['stop']),('1','0','home_no_path'))


class Regression(unittest.TestCase):
    def test_entry_and_floor_controls(self):
        for name in ('crop_controls.csv','entry_controls.csv'):
            rows = read(OUT/name)
            self.assertTrue(all(r['issued']=='0' for r in rows))
            if name.startswith('crop'):
                x = [r for r in rows if r['crop']=='centered']
                self.assertEqual(len(x),15)
                self.assertTrue(all((r['free']=='1')==(r['case']=='empty') for r in x))
            else:
                self.assertEqual(len(rows),15)
                self.assertTrue(all((r['gate']=='clear')==(r['case']=='clear') for r in rows))

    def test_ledger_and_sources(self):
        from phase109_recovery_score import load, digest, TRACKS, ARMS, JOBS
        frozen = json.loads((OUT/'runs.json').read_bytes())['kaggle']
        self.assertEqual(len(frozen),len(JOBS))
        for run in frozen:
            self.assertTrue(run['private'] and not run['internet'] and run['device']=='CPU')
            folder = OUT/run['id'].split('-')[-1]
            for name,sha in run['metrics'].items():
                self.assertEqual(digest(folder/name),sha)
            setup = json.loads((folder/'setup.json').read_bytes())
            for name,sha in setup['source'].items():
                self.assertEqual(digest(ROOT/'research'/name),sha)
        rows,_,_ = load()
        self.assertEqual(len(rows),len(ARMS)*7)
        for r in read(OUT/'summary.csv'):
            by_scene = [rows[t,r['arm']] for t in TRACKS]
            for k in ('seated60','home','strict_complete','recovered','drop','collision','unexpected'):
                self.assertEqual(sum(int(x[k]) for x in by_scene),int(r[k]))
        for t in TRACKS:
            a,b = (rows[t,arm] for arm in ('focus','settle'))
            self.assertEqual(a['prehome_frame'], b['prehome_frame'])
            if b['verified']=='1':
                self.assertEqual(a['preclose'],b['preclose'])
                self.assertEqual(round(30*(float(a['home_time'])-float(b['home_time']))),9)
        self.assertEqual(rows['both_4852026_C','focus']['reason'],'horizon')
        self.assertEqual(rows['both_4852026_C','focus']['recovered'],'0')


if __name__=='__main__':
    unittest.main()
