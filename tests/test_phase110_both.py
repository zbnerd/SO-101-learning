"""Denominator, group assignment and independent outcome re-counting without private weights."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase09_payload_protocol import fingerprint
import phase09_sight_protocol as layouts
from phase110_layouts import FINAL, MODELS, N, OUT, read
from phase110_roll import ARMS, identity
from phase110_outcomes import pairs, summary, aggregate, MILESTONES, INCIDENTS


def controls(items):
    return [dict(method=arm,seed=x['seed'],initial=x['initial'],scene=x['scene'],
                 shape='round_bin' if x['seed']%2==0 else 'square_bin',ctrl_sha='x',q_sha='y',
                 reason='stop',camera='stock',
                 **dict.fromkeys((*MILESTONES,*INCIDENTS,'scored','changed','moved','robot_wall',
                                  'steps','wall_s'),0))
            for x in items for arm in ARMS]


class Mixed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items=json.loads((OUT/'fixtures.json').read_bytes())['items']

    def test_lock_and_retained_artifacts(self):
        self.assertEqual(json.loads(json.dumps(identity())),json.loads((OUT/'lock.json').read_bytes()))
        self.assertEqual(identity()['models'],dict(pan='cnn',top='fourier',dual='fourier'))
        self.assertEqual(identity()['detector']['depth.joblib'],
                         '334733dcb9c6b2a200b3b0e7894a58cfb2728ed05744f2f6b44f1cf93ca8df44')

    def test_every_resample_was_for_initial_contact(self):
        draws=read(OUT/'draws.csv')
        self.assertEqual(len({r['seed'] for r in draws}),len(draws))
        for d in draws:
            self.assertEqual(int(d['commands']),0)
            self.assertNotIn(int(d['seed']),FINAL)
            collision=any(int(d[k]) for k in ('robot_cube','robot_bin','cube_bin'))
            self.assertEqual(bool(int(d['accepted'])),not collision)
        for i,item in enumerate(self.items):
            rows=[r for r in draws if int(r['slot'])==i]
            self.assertEqual([int(v['accepted']) for v in rows],[0]*(len(rows)-1)+[1])
            self.assertTrue(all(v['shape']==rows[-1]['shape'] for v in rows))
            self.assertEqual(int(rows[-1]['seed']),item['seed'])

    def test_both_random_exact_generation(self):
        self.assertEqual(len(self.items),N)
        self.assertEqual(N,30)
        actual=[]
        for x in self.items:
            with patch.dict(layouts.START,both=x['seed']):
                s=layouts.layout(x['group'],x['seed'])
            self.assertEqual(x['group'],'both')
            self.assertEqual(x['scene'],fingerprint(s))
            actual.append(s)
        self.assertEqual(sum(s.shape=='square_bin' for s in actual),15)
        self.assertEqual(len({tuple(s.cube[:2]) for s in actual}),N)
        self.assertEqual(len({tuple(s.dest[:2]) for s in actual}),N)

    def test_no_overlap_with_network_data(self):
        for f in MODELS.glob('*_draws.csv'):
            rows=read(f)
            for k in ('seed','scene','initial'):
                self.assertTrue({str(x[k]) for x in self.items}.isdisjoint(r[k] for r in rows))

    def test_empty_episode_kept_as_failed(self):
        self.assertEqual(summary([]),dict(hold=0,seated60=0,home15=0,stable_frame=-1))
        rows=controls(self.items)
        counts=aggregate(rows,pairs(rows))
        self.assertEqual([r['n'] for r in counts],[30]*3+[15]*6)
        self.assertTrue(all(r['rate']==0 and r['high95']>0 for r in counts))

    def test_strict_holds_seating_and_home_count_separately(self):
        f=np.zeros((120,4),bool)
        f[:60,1]=1
        f[60:,2]=1
        f[-15:,3]=1
        self.assertEqual(summary(f),dict(hold=1,seated60=1,home15=1,stable_frame=119))
        f[-15,3]=0
        self.assertEqual(summary(f)['home15'],0)
        f[60,2]=0
        self.assertEqual(summary(f)['seated60'],0)
        f[0,1]=0
        self.assertEqual(summary(f)['hold'],0)

    def test_reject_incomplete_or_different_episode(self):
        rows=controls(self.items)
        with self.assertRaises(KeyError):
            pairs(rows[:-1])
        with self.assertRaises(AssertionError):
            pairs(rows+[rows[0]])
        other=deepcopy(rows)
        other[4]['initial']='different'
        with self.assertRaises(AssertionError):
            pairs(other)

    def test_paired_changes_do_not_cancel_in_ledger(self):
        rows=controls(self.items)
        rows[0]['recovered']=1
        rows[5]['recovered']=1
        report=aggregate(rows,pairs(rows))
        self.assertEqual(report[0]['rate'],report[2]['rate'])
        self.assertEqual((report[2]['gains'],report[2]['losses']),(1,1))
