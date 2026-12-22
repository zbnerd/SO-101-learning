"""Only isolated functions and saved data. No robot, new inference or simulation."""
import ast
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase10_loop_sensor import propose
from phase10_k5_cpu import PROGRAM, FROZEN, FINAL, OLD_RUN, OUT, JOBS, sources, read, load, digest
from phase10_k5_stats import OLD, NEW, contrast, crosscheck, enriched, outcome, flag
from phase10_k5_collect import audit, validate_saved
from phase09_pair_protocol import START, layout, fingerprint


class K5(unittest.TestCase):
    def test_only_foreground_within_two_pixels(self):
        # Avoid running the Kaggle-only CLI module on import.
        node,=[n for n in ast.parse(PROGRAM.read_text()).body if getattr(n,'name','')=='five']
        scope=dict(np=np,cv2=cv2)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(PROGRAM),'exec'),scope)
        five=scope['five']
        mask=np.zeros((96,128),bool)
        mask[41,50]=True
        fg=np.ones((192,256),bool)
        fg[83,100]=False
        expected=np.zeros_like(fg)
        expected[78:88,96:106]=True
        self.assertTrue(np.array_equal(five(fg,mask),expected & fg))
        self.assertEqual(propose(fg,mask).sum(),35)
        with self.assertRaises(ValueError):
            five(fg,mask.T)

    def test_score_interval(self):
        x=contrast(Counter({(1,1):20,(0,1):12,(1,0):2,(0,0):16}))
        self.assertAlmostEqual(x['delta'],.20)
        self.assertAlmostEqual(x['low'],.0561564,6)
        self.assertAlmostEqual(x['high'],.329207,6)
        self.assertAlmostEqual(x['p_exact'],.012939453125)
        for v in (0,1):
            equal=contrast(Counter({(v,v):30}))
            self.assertEqual(equal['p_exact'],1)
            self.assertLess(equal['low'],0)
            self.assertGreater(equal['high'],0)
        for cells in ([(0,1)]*5+[(1,0)]*4,[(0,0),(0,1),(1,1)]):
            f=contrast(Counter(cells))
            b=contrast(Counter((y,x) for x,y in cells))
            self.assertAlmostEqual(f['low'],-b['high'])

    def test_frozen_inputs(self):
        cfg=load(FROZEN)
        self.assertEqual(digest(FROZEN),'f356f781709a340ba81df80ac2a1e327b4e0c2be9ad1399d607d770c803ee4e5')
        self.assertEqual(cfg['sources'],sources())
        self.assertEqual(cfg['program'],digest(PROGRAM))
        self.assertEqual(cfg['previous'],digest(FINAL))
        items=sum(cfg['jobs'].values(),[])
        old=sum(load(FINAL)['jobs'].values(),[])
        self.assertEqual({r['scene'] for r in items if r['cohort']==OLD},{r['scene'] for r in old})
        for k in ('seed','scene'):
            self.assertEqual(len({r[k] for r in items}),240)
        for r in items:
            with patch.dict(START,{r['group']:r['seed']}):
                self.assertEqual(fingerprint(layout(r['group'],r['seed'])),r['scene'])
        new=[r for r in items if r['cohort']==NEW]
        self.assertEqual(Counter((r['group'],r['arms'][0]) for r in new),{(g,k):15 for g in JOBS for k in 'AC'})
        self.assertEqual(Counter((r['group'],r['seed']%2) for r in new),{(g,k):15 for g in JOBS for k in (0,1)})

    def test_historical_only(self):
        all_rows=[r for j in load(FINAL)['jobs'] for r,_ in enriched(OLD_RUN/j,True)]
        depth={r['seed']:r for r in all_rows if r['method']=='Depth'}
        k3={r['seed']:r for r in all_rows if r['method']=='K3'}
        self.assertEqual(depth.keys(),k3.keys())
        self.assertEqual([sum(flag(r) for r in m.values()) for m in (depth,k3)],[49,35])
        self.assertEqual([sum(r['initial_clear'] for r in m.values()) for m in (depth,k3)],[92,77])
        self.assertEqual(Counter(k3[s]['terminal'] for s in depth if flag(depth[s]) and not flag(k3[s])),
                         {'bin_occluded':9,'target_scene':2,'destination_lost':3})
        self.assertEqual(outcome({'complete':'1','reason':'uncertain_view'}),'complete')
        self.assertEqual(outcome({'reason':'plan_budget'}),'planning_budget')

    @unittest.skipUnless((OUT/'summary.json').exists(),'three saved Kaggle blocks required')
    def test_saved_results(self):
        summary=crosscheck()
        for j in load(FROZEN)['jobs']:
            t,o=audit(j)
            self.assertEqual(validate_saved(j),120)
            self.assertEqual(sum(int(r['actual_calls']) for r in t),sum(r['source']=='whole_depth' for r in o))
            for r in t:
                self.assertEqual(sha256(r['shape'].encode()+np.array([r[k] for k in
                    ('cube_x','cube_y','cube_yaw','dest_x','dest_y','dest_yaw')],'<f8').tobytes()).hexdigest(),r['scene'])
        self.assertEqual(summary['weight'],load(FINAL)['weight'])
        self.assertEqual(summary['initial_pairs'],240)
        self.assertEqual(len(read(OUT/'recovery14.csv')),14)

    def test_recovery_refuses_cross_block_and_damage(self):
        from phase10_k5_restore import restore
        from tempfile import TemporaryDirectory
        import json
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            src=root/'source'
            dst=root/'target'
            (src/'verified').mkdir(parents=True)
            item=load(FROZEN)['jobs']['k5-a'][0]
            track=f"{item['group']}_{item['seed']}_C"
            folder=f"blocks/k5-a-{item['seed']}-C"
            (src/folder).mkdir(parents=True)
            sha=sha256(b'fixture').hexdigest()
            tables=[[{'track':track,'scene':item['scene'],'sha256':sha}],[],[],[],[],[],[],
                    [{'track':track,'path':folder,'payload':sha,'index':sha}]]
            f=src/'verified'/(track+'.json')
            for name in ('index.json','payload.zst'):
                (src/folder/name).write_bytes(b'fixture')
            (src/(track+'.npz')).write_bytes(b'fixture')
            f.write_text(json.dumps(dict(spec='wrong',tables=tables)))
            with self.assertRaises(ValueError):
                restore(FROZEN,'k5-a',src,dst)
            f.write_text(json.dumps(dict(spec=digest(FROZEN),tables=tables)))
            self.assertEqual(restore(FROZEN,'k5-b',src,dst),0)
            self.assertEqual(restore(FROZEN,'k5-a',src,dst),1)
            (dst/folder/'payload.zst').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                restore(FROZEN,'k5-a',src,dst)

    @unittest.skipUnless((OUT/'summary.json').exists(),'three saved Kaggle blocks required')
    def test_published_counts(self):
        def tables(name):
            path=Path(__file__).resolve().parents[1]/'reports'/name
            data=[]
            active=False
            for line in path.read_text().splitlines():
                if line.startswith('|---'):
                    data.append([])
                    active=True
                elif active and line.startswith('|'):
                    data[-1].append(line.split('|')[1:-1])
                else:
                    active=False
            return data
        def counts(row,keys):
            return [row[k] for k in keys.split()]
        def ci(r):
            return f"[{100*float(r['low']):.1f}, {100*float(r['high']):.1f}]"
        stages=read(OUT/'stages.csv')
        t1,t2,t3=tables('phase10_k5_paper.md')
        results=tables('phase10_k5.md')[0]
        for text,row in zip(results,[r for r in stages if r['group']=='all'],strict=True):
            self.assertEqual(text[1:],counts(row,'initial_clear select_ok plan gate hold reconfirmed transfer physical complete strict_complete'))
        for text,row in zip(t1,read(OUT/'table1.csv'),strict=True):
            groups=[x['complete'] for x in stages if x['group']!='all' and x['cohort']==OLD and x['method']==row['method']]
            rate=f"{row['complete']}/120, {100*float(row['rate']):.1f}% "+ci(row)
            self.assertEqual(text[1:],[row['initial_clear'],*groups,rate,row['strict_complete']])
        for text,row in zip(t2,sorted(read(OUT/'table2.csv'),key=lambda r:r['group']=='all'),strict=True):
            def result(field):
                return row['Depth_'+field]+' / '+row['K5_'+field]
            interval=f"[{float(row['low'])*100:+.2f}, {float(row['high'])*100:+.2f}]".replace('-','−')
            self.assertEqual(text[1:],[row['n'],result('initial_clear'),result('complete'),
                f"{float(row['K5_rate'])*100:.1f}%",result('strict_complete'),row['gain']+' / '+row['loss'],interval])
        for text,row in zip(t3,read(OUT/'table3.csv'),strict=True):
            self.assertEqual(text[1:],[row['n'],row['k3_clear']+' / '+row['k5_clear'],row['recovered'],row['remaining']])
