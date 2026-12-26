"""Frozen block spacing, negative authorization and single-block strict regression checks."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_twincheck import residual
from phase109_twinpairs import ANCHORS,GAPS,design
from phase109_twinscore import OUT,read,groups,pairs,sensors,strata,compare,tasks


class Residual(unittest.TestCase):
    def setUp(self):
        self.zero = np.zeros(2)
        self.empty = np.empty((0,3))
        self.edge = np.array([[.024,.0,.028]])

    def test_closed_radius(self):
        for front,top in ((self.edge,self.empty),(self.empty,self.edge)):
            self.assertEqual(residual(front,top,self.zero)['status'],'clear')
        point = self.edge.copy()
        point[0,0] = np.nextafter(point[0,0],1.)
        self.assertEqual(residual(point,self.edge,self.zero)['status'],'unexplained_foreground')
        self.assertEqual(residual(self.edge,point,self.zero)['status'],'unexplained_foreground')

    def test_veto_does_not_reassign_the_centre(self):
        pts = np.array([[.23,.01,.028],[.23,-.01,.028]])
        self.assertEqual(residual(pts,self.empty,[.23,0])['status'],'clear')
        self.assertEqual(residual(pts,self.empty,[.20,0])['status'],'unexplained_foreground')

    def test_invalid_foreground(self):
        for f,t,xy in [(self.empty,self.empty,self.zero),(np.zeros((5,2)),self.edge,self.zero),
                (self.edge,self.empty,[np.nan,0]),(self.edge,np.full((1,3),np.inf),self.zero)]:
            with self.assertRaises(ValueError):
                residual(f,t,xy)


class Design(unittest.TestCase):
    def test_unseen_singletons(self):
        registry = groups()
        self.assertEqual(Counter(job for job,_,_ in registry.values()),
                         dict(twinold=24,twinprev=24,twincover=8,twinnew=24))

    def test_physical_grid(self):
        cases = design()
        self.assertEqual(len({r['id'] for r in cases}),len(ANCHORS)*len(GAPS)*4)
        self.assertEqual(Counter(x['excluded'] for x in cases),{'':154,'near_base':26,'overlap_margin':12})
        self.assertEqual({x['gap'] for x in cases},{2,17,47,92})
        self.assertTrue(all(np.linalg.norm([r['x'],r['y']])>=.172 for r in cases if not r['excluded']))

    def test_diameter_uses_sensor_evidence(self):
        data = {x['view']:x for x in sensors()}
        self.assertEqual(data['top']['independent'],90)
        self.assertEqual(data['front']['independent'],139)
        self.assertEqual(data['front']['unknown'],15)
        self.assertGreater(data['front']['min_diameter_mm'],48)

    def test_visibility_has_all_levels(self):
        masks = read(OUT/'visibility.csv')
        self.assertEqual(len(masks),154)
        self.assertEqual(sum(r['block_px']=='0' and r['second_block_px']=='0' for r in masks),3)
        self.assertEqual(sum(r['block_px']==r['block_clear'] for r in masks),55)


class Ledgers(unittest.TestCase):
    def test_negative_stops(self):
        data = pairs()
        self.assertEqual(len(data),154)
        for row,saved in zip(strata(data),read(OUT/'strata.csv'),strict=True):
            self.assertEqual({k:str(v) for k,v in row.items()},saved)
        self.assertTrue(any(r['Reviewed'] for r in data))
        self.assertFalse(any(r['Guard'] for r in data))

    def test_not_all_false_choices_are_blocked_at_home(self):
        bad = [x for x in pairs() if x['Reviewed']]
        self.assertEqual(len(bad),6)
        self.assertEqual(Counter(r['distance'] for r in bad),{75:4,120:2})
        self.assertTrue(all(r['exposed_decoy'] and r['Reviewed_pick']=='second' for r in bad))
        missed = [x for x in bad if x['Shield']]
        self.assertEqual({x['id'] for x in missed},{'6073048-north-75','6101012-south-75'})
        self.assertEqual({x['steps'] for x in missed},{0,540})
        for r in missed:
            self.assertTrue(r['Guard_selected'])
            self.assertLessEqual(float(r['final_top_mm']),24)
            self.assertGreater(float(r['final_front_mm']),24)
            self.assertEqual(r['Guard_stop'],'unexplained_foreground')

    def test_no_approach_in_ambiguous_scenes(self):
        data = read(OUT/'twinprobe/boundary.csv')
        self.assertEqual(len(data),462)
        self.assertEqual(sum(int(x['steps']) for x in data),21060)
        for x in data:
            self.assertIn(x['state'],('OBSERVE','SELECT_TARGET','ESTIMATE_POSE'))
            self.assertFalse(x['latched'])
            if int(x['steps']):
                self.assertGreater(float(x['min_mm']),8)

    def test_early_diagnostic_abstains_on_unknown(self):
        data = read(OUT/'before.csv')
        self.assertEqual(len(data),80)
        self.assertEqual(Counter(r['veto'] for r in data),{'':14,'0':66})
        self.assertTrue(all(r['veto']=='' for r in data if r['certified']=='0'))

    def test_single_block_completion(self):
        rows = compare()
        self.assertEqual(len(rows),80)
        self.assertEqual([r['seed'] for r in rows],[r['seed'] for r in read(OUT/'paired.csv')])
        for stats,saved in zip(tasks(rows),read(OUT/'tasks.csv'),strict=True):
            self.assertEqual({k:str(v) for k,v in stats.items()},saved)
        self.assertEqual(sum(r['base_recovered'] for r in rows if r['job']!='twinnew'),25)
        self.assertFalse(any(r['collision'] or r['unexpected'] or r['drop'] or r['wrong'] for r in rows))
        self.assertTrue(all(r['recovered'] and r['same'] for r in rows if r['base_recovered']))
        self.assertTrue(all(r['checked'] and r['status']=='clear' for r in rows if r['plan']))
        self.assertTrue(any(r['checked'] and int(r['tick'])>0 for r in rows))

    def test_summary_physics(self):
        summary = json.loads((OUT/'summary.json').read_bytes())
        self.assertEqual(summary['rollouts'],104)
        self.assertFalse(any(summary['incidents'].values()))
        rows = read(OUT/'paired.csv')
        count = sum(int(x['steps'])+(int(x['base_steps']) if x['job']=='twinnew' else 0) for x in rows)
        self.assertEqual(count,summary['samples'])

    def test_first_view_failure_evidence(self):
        from phase109_twinscore import pair_failures
        records = list(pair_failures('twinbase'))
        self.assertEqual(records,list(pair_failures('twinnew')))
        self.assertEqual(len(records),15)
        self.assertEqual(Counter(r.get('target',r['reason']) for r in records),
                         {'bin_veto':1,'no_block':5,'occluded':9})
        self.assertTrue(all(x['frames']==0 or (x['frames']==1 and x['frame']=='80') for x in records))
