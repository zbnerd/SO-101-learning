"""One-camera isolation, original vetoes, sample pairing and post-run-only obstacles."""
from pathlib import Path
import sys
import json
import unittest
from unittest.mock import patch
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
from phase109_solo import bank,capture_one,decide
from phase109_soloobstacle import OFFSETS,SIZES
from phase109_soloscore import OUT,design,load,read,events
from phase109_soloaudit import audit,OCC,evidence
from test_phase109_floor import scene


class Single(unittest.TestCase):
    def test_single_fixed_pose(self):
        # View count, side and the physical location remain fixed for either bin sign.
        def stub(t,r,seed,index,center):
            self.assertEqual(bank.ANGLES,(90,))
            origin,R = bank.pose(90,np.sign(center[1]))
            np.testing.assert_allclose(origin,[.14,.60,.50])
            np.testing.assert_allclose(origin-R[:,2]*np.hypot(.43,.50),[.14,.17,0],atol=1e-12)
            return [42]
        with patch.object(bank,'capture',stub):
            for y in (-.205,.154):
                self.assertEqual(capture_one(None,None,5,12,np.array([.11,y])),42)
        self.assertEqual(len(bank.ANGLES),8)

    def test_no_evidence_is_not_clear(self):
        b,clouds,info,extra = scene()
        out,row = decide(clouds,b,info,extra[0])
        self.assertIs(out,clouds)
        self.assertEqual(row['status'],'unresolved')
        for r,used in ((.004499,1),(.004501,0)):
            _,row = decide(clouds,b,info,np.array([[r,0,b.floor]]))
            self.assertEqual(row['used'],used)

    def test_locked_grid_and_raised_veto(self):
        b,clouds,info,extra = scene()
        added = clouds[0].copy()
        added[:,0]+=.002
        out,row = decide(clouds,b,info,added)
        self.assertLess(row['hole_mm'],4.5)
        self.assertIs(out,clouds)
        filled = np.array([[0.,0.,b.floor],[.008,.01,.018],[.008,.012,.018]])
        out,row = decide(clouds,b,info,filled)
        self.assertEqual(row['status'],'conflict')
        self.assertIs(out,clouds)

    def test_other_camera_veto_has_no_path_to_single(self):
        b,clouds,info,extra = scene()
        extra[0] = np.array([[0.,0.,b.floor]])
        extra[-1] = np.array([[.008,.01,.018],[.008,.012,.018]])
        out,row = decide(clouds,b,info,extra[0])
        _,combined,_,status = bank.choose(clouds,b,info,extra)
        self.assertEqual(row['used'],1)
        self.assertIsNotNone(bank.scan.measure(out,b)[1])
        self.assertIs(combined,clouds)
        self.assertEqual(status,'conflict')

    def test_depth_id_and_exclusions(self):
        ids = read(OUT/'segid.csv')
        self.assertTrue(all(x['before']==x['after'] for x in ids))
        self.assertEqual([int(x['changed'])>0 for x in ids],[False,False,True])
        excluded = json.loads((OUT/'excluded.json').read_bytes())
        self.assertEqual({x['id'].split('-')[-1] for x in excluded},set(OCC))
        self.assertTrue(all(not x['scored'] and x['version']==1 for x in excluded))
        self.assertEqual(sum(x['poses'] for x in excluded),40)

    def test_stationary_native_depth(self):
        rows = read(OUT/'controls.csv')
        self.assertEqual(len(rows),1+len(OFFSETS)*len(SIZES))
        self.assertEqual(rows[0]['single'],rows[0]['eight'])
        self.assertEqual(rows[0]['single'],'1')
        for x in rows[1:]:
            self.assertEqual(x['commands'],'0')
            self.assertEqual(x['single'],x['eight'])
            self.assertLess(float(x['z_error_m']),1e-6)
            if int(x['width'])>=6:
                self.assertEqual(x['single'],'0')
        self.assertTrue(any(x['single']=='1' for x in rows[1:]))


class Verification(unittest.TestCase):
    def test_pairs(self):
        rows = read(OUT/'paired.csv')
        self.assertEqual(len(rows),87)
        self.assertEqual({x['seed']:x['cohort'] for x in rows},design())
        data = load()
        for row in rows:
            seed = row['seed']
            a = data[row['ref']][seed][0]
            b,trace,_ = data[row['job']][seed]
            self.assertEqual(a['initial'],b['initial'])
            self.assertEqual(a['sha256'],b['sha256'])
            self.assertEqual(a['recovered'],row['before_recovered'])
            self.assertEqual(b['recovered'],row['recovered'])
            self.assertFalse(events(trace,'floor_decision'))
            if row['cohort'] in ('success','recovered'):
                self.assertTrue(all(b[k]=='1' for k in ('strict','verified','seated60','home15','recovered')))
            if row['request']=='1':
                self.assertLessEqual(max(float(row[k]) for k in ('fixed_mm','measured_mm')),4.5)
            self.assertTrue(all(b[k]=='0' for k in ('collision','unexpected','drop')))

    def test_hidden_and_pretrigger_counterexamples(self):
        cases = read(OUT/'occupied.csv')
        hidden = [x for x in cases if x['base_hidden']=='1']
        self.assertEqual(len(hidden),200)
        self.assertEqual(Counter(x['verdict'] for x in hidden),dict(single_only=99,both=6,neither=95))
        full = [x for x in hidden if x['all_single_hidden']=='1' and x['verdict']=='single_only']
        self.assertEqual({x['seed'] for x in full},{'5983022','5983064'})
        for row in full:
            self.assertEqual(row['solo_px'],'0')
            self.assertGreater(int(row['solo_possible']),0)
            self.assertGreater(int(row['raised_all']),1)
        shared = [x for x in cases if x['verdict']=='both']
        self.assertEqual(len(shared),54)
        self.assertTrue(all(x['stage']!='extra' and int(x['post_all'])>1 for x in shared))

    def test_postrun_fixtures(self):
        pairs = {x['seed']:x for x in read(OUT/'paired.csv') if x['transfer']=='1'}
        trials = [x for job in OCC for x in audit(job)]
        self.assertEqual(len(trials),len(pairs)*84)
        for x in trials:
            if x['subset']=='empty':
                self.assertEqual(x['single'],pairs[x['seed']]['fresh'])
                self.assertEqual(x['eight'],pairs[x['seed']]['before_fresh'])
        counts = Counter(evidence(x)['verdict'] for x in trials if x['subset']!='empty')
        all_cases, = [x for x in read(OUT/'probe_totals.csv') if x['part']=='combined' and x['group']=='all']
        for key in ('neither','both','single_only','eight_only'):
            self.assertEqual(int(all_cases[key]),counts[key])
