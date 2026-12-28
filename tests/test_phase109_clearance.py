"""Offline verification of the shoulder calibration, contacts and matched margins."""
import json
from collections import Counter
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_gapscore import (OUT,PAIR,read,summaries,calibration,check,xy,
                               visibility,verify,GAP_DEV,GAP_TEST,specs)
from phase109_firstgate import gap_mm
from phase109_metrology import tracking
from so101_shoulder_check import margin


class Shoulder(unittest.TestCase):
    def test_box_formula(self):
        pan=np.linspace(-1.5,1.5,501)
        for r in read(PAIR/'paired.csv'):
            center=xy(r,'dest')
            for need in (122,131):
                np.testing.assert_allclose(margin(center,pan,need),gap_mm(center/1000,pan,need),atol=1e-10)
        fk=json.loads((OUT/'fk.json').read_bytes())
        self.assertEqual(fk['samples'],1203)
        self.assertLess(fk['max_error_mm'],1e-9)

    def test_scope(self):
        s=json.loads((OUT/'scope.json').read_bytes())
        self.assertEqual((s['samples'],s['admission_changes'],s['other_changed']),(303,101,0))
        self.assertLess(s['max_delta_residual_mm'],1e-9)

    def test_original_proxy(self):
        rows=read(PAIR/'paired.csv')
        tag=[check(xy(r,'cube'),xy(r,'dest')) for r in rows]
        self.assertEqual(Counter(tag),{'HOME_blocked':18,'path_blocked':11,'passable':31})
        self.assertEqual(sum(t=='passable' and r['oracle_recovered']=='1' for r,t in zip(rows,tag)),25)
        self.assertEqual(sum(t=='passable' and r['current_recovered']=='1' for r,t in zip(rows,tag)),15)
        self.assertEqual(sum(check(xy(r,'cube'),xy(r,'dest'),104.5)=='passable' for r in rows),57)

    def test_tracking_uses_simultaneous_pan(self):
        self.assertEqual(tracking(dict(ctrl=[])),dict(samples=0))
        q=np.array([[0.,0.],[.03,.7],[.01,.05]])
        ctrl=np.array([[0.,.4],[.02,.3],[-.01,.01]])
        result=tracking(dict(q=q,ctrl=ctrl,v=q))
        self.assertAlmostEqual(result['peak_rad'],.02)
        self.assertAlmostEqual(result['peak_mm'],2*np.hypot(50,20)*np.sin(.01))
        self.assertEqual(result['peak_step'],2)

    def test_source_disjointness(self):
        verify('panlogs')
        cfg,_=calibration()
        self.assertEqual((cfg['samples'],cfg['extra_mm'],cfg['observation_mm'],cfg['nominal_mm']),
                         (522520,3,4,122))
        jobs=dict(specs())
        def split(batch):
            return {e['seed'] for job in batch for e in jobs[job]['items']}
        dev=split(GAP_DEV)
        other=split(GAP_TEST[:2])
        self.assertEqual(other,set(range(6211000,6211120,2)))
        self.assertEqual(other,split(GAP_TEST[2:]))
        self.assertEqual(dev,{int(r['seed']) for r in read(PAIR/'paired.csv')})
        self.assertFalse(other&dev)
        self.assertFalse({int(r['seed']) for r in read(OUT/'panlogs/tracking.csv')
                          if r['part']=='calibration'}&(dev|other))
        for job in jobs.values():
            for item in job['items']:
                self.assertEqual(set(item),{'scene','seed','group','split'})

    def test_coverage(self):
        obs,frames=visibility()
        self.assertEqual(len(obs),14)
        self.assertEqual(len(frames),516)
        self.assertEqual(sum(r['full']>0 for r in obs),12)
        self.assertEqual(sum(r['pair']>0 for r in obs),8)
        self.assertEqual([r['seed'] for r in obs if r['group']=='below_component'],['6141012'])
        self.assertTrue(all(int(x['usable'])<=int(x['visible'])<=int(x['potential']) for x in frames))


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=summaries(['dev','test'])

    def test_evidence_is_recomputed(self):
        for name,rows in self.data.items():
            saved=read(OUT/(name+'.csv'))
            self.assertEqual(len(saved),len(rows))
            for left,right in zip(saved,rows,strict=True):
                self.assertEqual(left,{k:str(right.get(k,'')) for k in left})

    def test_denominators_and_transitions(self):
        for part in ('dev','test'):
            for key in ('all','passable','old_passable','added'):
                totals=[v for v in self.data['results'] if v['part']==part and v['group']==key]
                if not totals and key=='added':
                    continue
                old,new=totals
                self.assertEqual(old['n'],new['n'])
                if key=='all':
                    self.assertEqual(old['n'],60)
                c,=[x for x in self.data['contrasts'] if x['part']==part and x['group']==key and x['metric']=='recovered']
                self.assertEqual(new['recovered']-old['recovered'],c['gained']-c['lost'])
                self.assertEqual(c['n'],sum(c[k] for k in ('gained','lost','kept','neither')))

    def test_contact_at_rest_is_distinct(self):
        rows=self.data['paired']
        self.assertEqual(len(rows),120)
        self.assertEqual({r['seed'] for r in rows if r['part']=='dev' and r['initial_contacts']},
                         {'6071012','6141018','6161006'})
        for row in rows:
            for p in ('baseline','candidate'):
                if row[p+'_recovered']:
                    for k in ('arrival_home','seated60','home15','verified','strict_complete'):
                        self.assertTrue(row[p+'_'+k])
                if row[p+'_steps']==0:
                    self.assertEqual(row[p+'_peak_mm'],'')
                if p+'_roi_locked_mm' in row:
                    self.assertLessEqual(max(row[p+'_roi_locked_mm'],row[p+'_roi_pooled_mm']),4.5)

    def test_contact_identity(self):
        verify('gapcontact')
        rows=read(OUT/'gapcontact/contact.csv')
        names={v['geom']:v for v in read(OUT/'contact_map.csv')}
        flagged=[r for r in self.data['paired'] if r['baseline_collision'] or r['candidate_collision']]
        self.assertEqual([r['seed'] for r in flagged],['6211080'])
        self.assertEqual({r['job'] for r in rows},{'gapbasea','gapnewa'})
        for k in ('map_sha','q_sha','ctrl_sha'):
            self.assertEqual(len({r[k] for r in rows}),1)
            self.assertEqual(len(rows[0][k]),64)
        for r in rows:
            self.assertEqual((r['seed'],r['step'],r['steps'],r['reason']),
                             ('6211080','3493','3493','lower_collision'))
            for suffix in ('1','2'):
                geom=names[r['geom'+suffix]]
                self.assertEqual(geom['map_sha'],r['map_sha'])
                self.assertEqual(geom['body_id'],r['body'+suffix])
        for job in ('gapbasea','gapnewa'):
            pairs=Counter((names[r['geom1']]['name'],names[r['geom2']]['name']) for r in rows if r['job']==job)
            self.assertEqual(pairs,{('table','block_shape'):4,('right_pad','block_shape'):1})
