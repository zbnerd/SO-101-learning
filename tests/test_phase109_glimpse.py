"""HOME recovery gates, data separation, and paired task invariants."""
from pathlib import Path
import sys
from types import SimpleNamespace as Item
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_glimpsefront import signature, witness, associated, outside
from phase109_glimpsealloc import OUT, read
from phase109_glimpsediag import diagnose, interval
from phase109_glimpseguardscore import verify as guard_results
from phase109_glimpseledger import attempts
from phase109_glimpsescore import compare, controls, design, summary, evidence


class Front(unittest.TestCase):
    def setUp(self):
        self.cap = np.array([[x,y,.028] for x in [-.014,0.,.014] for y in [-.014,0.,.014]])
        self.cap[:,:2] += [.21,.05]
        self.empty = np.empty((0,3))
        self.bin = Item(class_name='round_bin',status='visible')
        self.block = Item(class_name='block',status='visible',position=np.array([.21,.05,.014]),confirmed=True)

    def test_hidden_on_top(self):
        self.assertEqual(signature([self.bin],'round_bin','not_observed',False),'absent_top')
        xy = witness(self.cap,self.empty)
        np.testing.assert_allclose(xy,self.block.position[:2])
        self.assertTrue(associated(self.block,xy,[self.cap,self.empty]))
        self.assertIsNone(witness(self.empty,self.cap))

    def test_preserve_orphans_duplicates_and_uncertainty(self):
        part = Item(class_name='unknown',status='occluded')
        self.assertEqual(signature([self.bin,part],'round_bin','scene',False),'fragment')
        for objs in ([self.bin,part,part],[part],[self.bin,self.bin],[self.bin,self.block]):
            self.assertIsNone(signature(objs,'round_bin','scene',False))
        self.assertIsNone(signature([self.bin,part],'round_bin','scene',True))
        part.status = 'uncertain'
        self.assertIsNone(signature([self.bin,part],'round_bin','scene',False))
        self.block.status = 'uncertain'
        self.assertEqual(signature([self.bin,self.block],'round_bin','scene',False),'uncertain')

    def test_extra_foreground_stops_request(self):
        for z in (.004,.025,.040):
            stray = np.array([[.28,.075,z]])
            self.assertIsNone(witness(self.cap,stray))
            self.assertIsNone(witness(np.vstack([self.cap,stray]),self.empty))
        self.assertIsNone(witness(self.cap[:4],self.empty))
        self.assertIsNone(witness(self.cap,np.array([[.21,.05,.033]])))

    def test_no_confirmation_or_wrong_position(self):
        xy = witness(self.cap,self.empty)
        self.assertFalse(associated(self.block,xy+[.0041,0],[self.cap]))
        self.block.confirmed = False
        self.assertFalse(associated(self.block,xy,[self.cap]))
        self.block.confirmed = True
        self.assertFalse(associated(self.block,xy,[np.array([[.19,.08,.028]])]))

    def test_reject_nonfinite(self):
        for val in (np.nan,np.inf):
            x = np.array([[val,.1,.02]])
            self.assertIsNone(witness(self.cap,x))
            with self.assertRaises(ValueError):
                outside((dict(front=(x,None)),dict(front=x)),np.zeros(2))


class Geometry(unittest.TestCase):
    def test_shared_witness_only_with_common_interval(self):
        self.assertIsNone(interval([dict(pan_start=0,pan_goal=.5),dict(pan_start=1.,pan_goal=.6)]))
        checks = [x for x in diagnose() if x['cause']=='carry_shoulder']
        self.assertEqual(len(checks),3)
        for x in checks:
            self.assertLess(x['left'],x['shared_pan'])
            self.assertLess(x['shared_pan'],x['right'])
            self.assertLess(x['max_gap_mm'],0)
            self.assertEqual(x['paths'],36)

    def test_prior_stops_and_upper_bound(self):
        checks = diagnose()
        self.assertEqual(len(checks),14)
        self.assertEqual(sum(x['exact_home_upper_mm'].startswith('-') for x in checks),5)
        self.assertEqual(sum(x['cause']=='arm_full' for x in checks),2)
        self.assertEqual(sum(x.get('still_pairs',0) for x in checks),1)
        self.assertEqual(sum(x['cause']=='arm_fragment' for x in checks),3)

    def test_static_controls(self):
        cases = read(OUT/'controls.csv')
        self.assertEqual(len(cases),36)
        for x in cases:
            self.assertEqual(int(x['proposal']),int(x['case']=='present'))
            self.assertEqual(x['steps'],'0')
            if x['case']=='present':
                self.assertLessEqual(float(x['xy_error_mm']),4.)

    def test_no_motion_on_bad_shoulder(self):
        rows = read(OUT/'pairs.csv')
        self.assertTrue(any(x['gate']=='blind_zone' for x in rows))
        for x in rows:
            if x['gate']!='clear':
                self.assertEqual(x['steps'],'0')
                self.assertEqual(x['pair'],'')
            else:
                self.assertGreater(float(x['min_mm']),8.)

    def test_visibility_is_a_separate_diagnostic(self):
        data = read(OUT/'visibility.csv')
        for seed in ('6073048','6073112'):
            post = [x for x in data if x['seed']==seed and x['stage']=='after']
            self.assertEqual(len(post),20)
            self.assertTrue(all(float(x['hidden'])==0 for x in post))


class Ledgers(unittest.TestCase):
    def test_frozen_split(self):
        self.assertEqual(len(design()),56)

    def test_incomplete_evidence_rejected(self):
        with self.assertRaises(AssertionError):
            evidence([dict(kind='glimpse_pair',status='confirmed')])

    def test_paired_checks(self):
        rows = compare()
        self.assertEqual(len(rows),56)
        self.assertEqual([r['seed'] for r in rows],[r['seed'] for r in read(OUT/'paired.csv')])
        for out,line in zip(summary(rows),read(OUT/'tasks.csv'),strict=True):
            self.assertEqual({k:str(v) for k,v in out.items()},line)
        self.assertFalse(any(r['collision'] or r['unexpected'] or r['drop'] or r['wrong'] for r in rows))
        self.assertTrue(all(r['same'] for r in rows if r['base_recovered']))

    def test_retain_preexisting_multiple_block_failures(self):
        checks = controls()
        self.assertEqual(checks['n'],30)
        self.assertEqual(checks['would_request'],0)
        self.assertEqual(checks['selected'],2)
        bad = [x for x in read(OUT/'glimpsefix/boundary.csv') if x['case']!='present' and x['target']=='1']
        self.assertEqual({(x['seed'],x['case']) for x in bad},
                         {('6073048','multiple'),('6073112','multiple')})

    def test_veto_negative_boundary(self):
        checks = guard_results()
        self.assertEqual(checks['baseline'],checks['reviewed'])
        self.assertEqual(checks['veto'],[])
        self.assertEqual(checks['changed'],[])

    def test_closed_and_skipped_attempts(self):
        rows = {x['seed']:x for x in read(OUT/'paired.csv')}
        candidates = attempts(rows)
        self.assertEqual(len(candidates),7*sum(int(x['request']) for x in rows.values()))
        self.assertTrue(all(x['started']==int(x['status']!='not_run') for x in candidates))
        self.assertEqual(sum(x['status']=='confirmed' for x in candidates),9)

    def test_conflict_not_rounded_down(self):
        row, = read(OUT/'identity.csv')
        self.assertGreater(float(row['gap_mm']),4)
        r, = [v for v in read(OUT/'paired.csv') if v['seed']==row['seed']]
        self.assertEqual((r['stop'],r['hold']),('identity_conflict','0'))
