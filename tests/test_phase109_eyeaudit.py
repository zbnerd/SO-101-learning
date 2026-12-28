"""The simulation defaults, archived decisions and held-out seeds must remain separate."""
import json
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_eyeset import OUT,PREV,read,verify
from phase109_eyescore import compute
from phase109_sim import FINAL,request,generate


class Generation(unittest.TestCase):
    def test_spares_are_checked_and_logged(self):
        def check(_,seed):
            hit=int(seed in (2,6))
            return dict(seed=seed,scene=str(seed),accepted=1-hit,contacts=hit,commands=0)
        jobs,draws=generate(None,[2,4],[6,8],probe=check)
        self.assertEqual([r['seed'] for r in draws],[2,6,8,4])
        self.assertEqual([r['seed'] for r in jobs],[8,4])
        with self.assertRaises(RuntimeError):
            generate(None,[2],[6],probe=check)
        with self.assertRaises(RuntimeError):
            generate(None,[2],[6,8],limit=2,probe=check)
        with self.assertRaises(ValueError):
            generate(None,[2,4],[4],probe=check)

    def test_no_final_draws(self):
        for seed in (6211000,FINAL.start,FINAL.start+1000):
            with self.assertRaises(ValueError):
                request(seed,60)
        with self.assertRaises(ValueError):
            generate(None,[FINAL.start],[])
        with self.assertRaises(ValueError):
            generate(None,[2],[FINAL.start],probe=lambda *_:dict(scene='x',contacts=1,accepted=0,commands=0))
        self.assertEqual(request(6241000,60),dict(start=6241000,count=60))

    def test_placement_ledger(self):
        old={r['seed']:r for r in read(PREV/'paired.csv')}
        rows=read(OUT/'draws.csv')
        self.assertEqual(len(rows),len(set(r['scene'] for r in rows)))
        self.assertEqual(len(rows),len(set(r['seed'] for r in rows)))
        self.assertEqual(len(old),120)
        self.assertEqual(Counter(r['part'] for r in rows if r['accepted']=='1'),dict(dev=60,test=60))
        self.assertEqual(sum(int(r['attempt'])>1 for r in rows),12)
        self.assertEqual({r['requested'] for r in rows if r['accepted']=='1'},set(old))
        for r in rows:
            self.assertNotIn(int(r['seed']),FINAL)
            self.assertEqual(r['commands'],'0')
            self.assertEqual(int(r['contacts']),sum(int(r[k]) for k in ('robot_bin','robot_block','block_bin')))
            self.assertEqual(r['accepted']=='1',int(r['contacts'])==0)
            if int(r['attempt'])==1:
                orig=old[r['seed']]
                self.assertEqual((r['scene'],r['initial'],r['robot_bin']),
                                 (orig['scene'],orig['initial'],orig['initial_contacts']))

    def test_default_and_legacy(self):
        s=json.loads((OUT/'generator.json').read_bytes())
        self.assertEqual([s[k] for k in ('nominal_mm','sigma6_mm','legacy_mm')],[122,124,131])
        self.assertEqual(s['generated_final'],0)
        verify('sim')
        self.assertTrue(all(int(r['seed']) not in FINAL for r in read(OUT/'sim/draws.csv')))


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=compute()

    def test_recomputed(self):
        for k,v in self.data.items():
            saved=read(OUT/(k+'.csv'))
            for a,b in zip(saved,v,strict=True):
                self.assertEqual(a,{field:str(b.get(field,'')) for field in a})

    def test_denominators(self):
        counts={(r['part'],r['group']):r for r in self.data['summary']}
        for part,n,win,pas,obs,plan in [('dev',57,20,39,12,4),('test',52,17,33,11,2)]:
            for group,size in [('all',60),('valid',n),('passable',pas)]:
                row=counts[part,group]
                self.assertEqual((row['n'],row['baseline'],row['completed']),(size,15,win))
            self.assertEqual((row['observation'],row['approach'],row['other']),(obs,plan,3))

    def test_one_decision_per_failure(self):
        rows=self.data['failures']
        self.assertEqual(len(rows),len(set(r['seed'] for r in rows)))
        self.assertEqual(Counter(r['part'] for r in rows),dict(dev=12,test=11))
        self.assertEqual(sum(x['full_frames']>0 for x in rows),12)
        self.assertEqual(sum(x['simultaneous']>0 for x in rows),6)
        self.assertEqual([x['seed'] for x in rows if x['pair_views']>1],['6161012'])
        for r in rows:
            self.assertTrue(all(r[k] for k in ('rule','value','truth','gate_camera')))
        for f in read(OUT/'eyeprobe/frames.csv'):
            self.assertEqual(int(f['outside']),0)
            if f['b_name']:
                self.assertEqual(f['b_status']=='occluded',int(f['b_high5'])>0)

    def test_position_gate(self):
        pts=[r for r in self.data['attempts'] if r['decision']=='identity_veto']
        self.assertEqual(len(pts),3)
        self.assertTrue(all(r['seed']=='6161012' and r['delta3_mm']>6 and r['true_delta3_mm']<1 for r in pts))
        pair,=[r for r in self.data['matches'] if r['seed']=='6161012']
        self.assertLess(pair['max_mm'],1.15)
        self.assertEqual(pair['views'],3)
        a,=read(OUT/'eyeprobe/association.csv')
        self.assertGreater(float(a['dist']),4)
        self.assertLess(max(float(a[k]) for k in ('block_error','cap_error')),4)

    def test_front_conflicts(self):
        front=read(OUT/'eyeprobe/front.csv')
        self.assertEqual(len(front),3)
        for f in front:
            for kind in ('true','pred'):
                self.assertGreater(int(f[kind+'_n']),0)
                self.assertEqual(f[kind+'_n'],f[kind+'_rim'])
                self.assertLess(float(f[kind+'_near']),65)
                self.assertGreater(float(f[kind+'_high']),6)

    def test_coverage_and_errors(self):
        stats=self.data['strips']
        self.assertEqual(sum(r['frames'] for r in stats if r['side']==5),618)
        self.assertEqual(sum(r['flagged'] for r in stats if r['side']==5 and r['full']),22)
        self.assertEqual(sum(r['flagged'] for r in stats if r['side']==3 and r['full']),13)
        self.assertEqual(sum(r['clear'] for r in stats if r['side']>1 and not r['full']),0)
        self.assertEqual(sum(r['above4'] for r in self.data['errors'] if r['status']=='visible'),0)
