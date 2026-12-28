"""Robot self-occlusion audit, negative controls and paired rollouts."""
import ast
from collections import Counter
import io
import json
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_sim import FINAL
from phase109_shadescore import OUT,PREV,read,verify,gate,causes,pairs,summary
from phase109_book import SHADE_RUNS,bundle


class ViewAudit(unittest.TestCase):
    def test_geometry_matches_old_frames(self):
        verify('shadeprobe')
        rows=list(causes())
        self.assertEqual(len(rows),23)
        self.assertEqual(Counter(r['visibility'] for r in rows),dict(never_full=11,intermittent=7,always_full=5))
        self.assertEqual(sum(r['hidden'] for r in rows),3761)
        self.assertEqual(sum(r['hidden'] for r in rows if r['visibility']=='never_full'),2391)
        self.assertEqual([sum(r['hidden_'+k] for r in rows) for k in ('wrist','gripper','mount','jaw')],
                         [1021,731,613,1396])
        self.assertEqual([{k:str(v) for k,v in r.items()} for r in rows],read(OUT/'causes.csv'))

    def test_complete_shadow(self):
        rows=read(OUT/'shadeprobe/pixels.csv')
        self.assertEqual(len(rows),709)
        for seed,frames,px,wrist in [('6211040',6,64,56),('6211084',3,69,50)]:
            group=[r for r in rows if r['seed']==seed]
            self.assertEqual(len(group),frames)
            for r in group:
                self.assertEqual(int(r['seen']),0)
                self.assertEqual(int(r['depth_verified']),px)
                self.assertEqual(int(r['hidden_5']),wrist)

    def test_splits(self):
        groups=json.loads((OUT/'groups.json').read_bytes())
        self.assertEqual({k:len(v) for k,v in groups.items()},dict(repair=23,kept=37,fresh=30))
        old=read(PREV/'paired.csv')
        expected={int(x['seed']) for x in old if x['candidate_recovered']=='1'}
        self.assertEqual({x['seed'] for x in groups['kept']},expected)
        for key in ('seed','scene','initial'):
            self.assertEqual(len({r[key] for g in groups.values() for r in g}),90)
            self.assertFalse({str(x[key]) for x in groups['fresh']} & {x[key] for x in old})
        draws=read(OUT/'draws.csv')
        self.assertEqual(len(draws),32)
        for x in draws:
            self.assertNotIn(int(x['seed']),FINAL)
            self.assertEqual(int(x['accepted']),int(x['contacts']=='0'))
            self.assertEqual(x['commands'],'0')
        self.assertEqual({x['seed'] for x in groups['fresh']},{int(x['seed']) for x in draws if int(x['accepted'])})

    def test_camera_recovery(self):
        rows=read(OUT/'stations.csv')
        self.assertEqual(len(rows),80)
        for r in rows:
            self.assertEqual(r['commands'],'0')
            self.assertTrue(all(r[k]=='1' for k in ('restored','reference_matched','wrong_calibration_refused')))
        for job in ('shadeguard','shadewide','shadecheck'):
            views={}
            for r in read(OUT/job/'calls.csv'):
                key=(r['seed'],r['case'])
                if r['kind']=='shade_start':
                    views[key]=[]
                if r['kind']=='shade_view' and r['status']=='visible':
                    views[key].append((float(r['x']),float(r['y'])))
                if r['kind']=='shade_confirm':
                    self.assertEqual(len(set(views[key])),2)
                    self.assertLessEqual(float(r['error_mm']),4.)
                    self.assertEqual(r['case'],'present')

    def test_pregrasp(self):
        for job in ('shadeguard','shadewide','shadecheck'):
            verify(job)
            rows=read(OUT/job/'boundary.csv')
            self.assertEqual(Counter(r['case'] for r in rows),
                             dict(present=23,absent=6,multiple=6,unknown=6,occupied=6,obstacle=6))
        self.assertTrue(gate('shadeguard')<=gate('shadewide'))
        self.assertTrue(gate('shadewide')<=gate('shadecheck'))

    def test_placement_confirmation_not_shadowed(self):
        for key in ('shade','shadeouter','shadepair'):
            node=ast.parse((OUT.parents[1]/'research'/('phase109_'+key+'.py')).read_bytes())
            names={f.name for f in ast.walk(node) if isinstance(f,ast.FunctionDef)}
            self.assertNotIn('confirm',names)
            self.assertIn('confirm_views',names)

    def test_diagnostics_not_in_controller(self):
        for run in ('sim','simshade'):
            with self.assertRaises(ValueError):
                bundle(run,dict(start=FINAL.start,count=1))
            with ZipFile(io.BytesIO(bundle(run,dict(start=6241000,count=1)))) as z:
                self.assertEqual('phase109_shade.py' in z.namelist(),run=='simshade')
                for k in ('phase109_shadescore.py','phase109_shadeprobe.py','phase109_shadealloc.py',
                          'phase109_shadeguard.py','parents.json'):
                    self.assertNotIn(k,z.namelist())


class Rollouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=list(pairs())

    def test_sources_and_archives(self):
        base=None
        for job in (*SHADE_RUNS,'shadetrial'):
            verify(job)
            sources=json.loads((OUT/job/'setup.json').read_bytes())['source']
            if job=='shadebase':
                base=sources
            self.assertTrue(all(sources[k]==v for k,v in base.items()))
            if job in ('shadebase','shadetrial'):
                self.assertNotIn('phase109_shadepair.py',sources)
            else:
                self.assertIn('phase109_shadepair.py',sources)

    def test_paired_outcomes(self):
        from phase109_shadescore import progression
        self.assertEqual(len(self.rows),90)
        for key in ('seed','scene','initial'):
            self.assertEqual(len(set(x[key] for x in self.rows)),90)
        for file,entries in [('paired',self.rows),('summary',summary(self.rows)),
                             ('progression',progression(self.rows))]:
            result=read(OUT/(file+'.csv'))
            for new,saved in zip(entries,result,strict=True):
                self.assertEqual({k:str(v) for k,v in new.items() if v!=''},
                                 {k:v for k,v in saved.items() if v!=''})

    def test_no_motion_during_extra_views(self):
        for r in self.rows:
            if r['confirm']:
                self.assertEqual(r['visible'],2)
                self.assertEqual(r['new_selected'],1)
                self.assertLessEqual(r['views'],20)
            if not r['attempt']:
                self.assertEqual(r['base_stop'],r['new_stop'])
                self.assertEqual(r['base_steps'],r['new_steps'])
            if r['cohort']=='kept':
                self.assertEqual(r['same_trajectory'],1)
                self.assertEqual(r['new_recovered'],1)
                self.assertEqual(r['attempt'],0)

    def test_strict_and_safety(self):
        for row in self.rows:
            for side in ('base_','new_'):
                self.assertLessEqual(row[side+'steps'],18000)
                self.assertEqual(row[side+'recovered'],int(all(row[side+k] for k in
                    ('verified','strict_complete','seated60','home','home15'))))
                if row[side+'fresh']:
                    self.assertLessEqual(row[side+'roi_locked_mm'],4.5)
                    self.assertLessEqual(row[side+'roi_pooled_mm'],4.5)
                for k in ('contacts','collision','drop','wrong','unexpected'):
                    self.assertEqual(row[side+k],0,(row['seed'],k))


if __name__=='__main__':
    unittest.main()
