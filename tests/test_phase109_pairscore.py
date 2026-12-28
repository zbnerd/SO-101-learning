"""Matched development-only intervention. The simulator and private inputs are not required."""
import json
from pathlib import Path
import sys
import unittest
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_pairscore import OUT, JOBS, POLICIES, cohort, outputs, contrast, read, fields, floor_checks


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=outputs()
        cls.pairs=cls.data['paired']

    def test_denominator(self):
        seeds={str(base+j) for base in (6071000,6091000,6121000,6141000,6161000)
               for j in range(0,24,2)}
        self.assertEqual({r['seed'] for r in self.pairs},seeds)
        self.assertEqual(len(self.pairs),60)
        for key in ('scene','initial'):
            self.assertEqual(len({r[key] for r in self.pairs}),60)
        a,b,c=[cohort(job)['items'] for job in JOBS]
        self.assertEqual([v for p in zip(b,c,strict=True) for v in p],a)
        for item in a:
            self.assertEqual(set(item),{'seed','scene','initial','group','split'})
            self.assertEqual(item['split'],'diagnostic')

    def test_which_twelve(self):
        checks=self.data['denominators']
        random=[r for r in checks if r['group']=='random']
        self.assertEqual(sum(r['single'] for r in random),13)
        self.assertEqual(sum(r['single'] for r in random if r['included']),10)
        self.assertEqual([r['first'] for r in random if not r['included']],['6181000'])
        self.assertEqual(len([r for r in checks if r['group']=='positive' and r['included']]),0)

    def test_prior_stops(self):
        self.assertEqual(Counter(r['category'] for r in self.pairs),
            dict(home=8,blind=10,plan=11,observation=14,late=2,success=15))
        evidence=self.data['certificates']
        self.assertEqual(sum(x.get('records',0) for x in evidence),306)
        self.assertEqual(sum('home_upper_mm' in x for x in evidence),8)

    def test_exact_test_and_direction(self):
        rows=[dict(a=0,b=1)]*6+[dict(a=0,b=0)]
        result=contrast([dict(x_a=r['a'],y_a=r['b']) for r in rows],'x','y','a')
        self.assertEqual((result['gained'],result['lost'],result['paired_exact_p']),(6,0,2/64))
        self.assertEqual(contrast([dict(x_a=0,y_a=0)],'x','y','a')['paired_exact_p'],1.)

    def test_success_is_not_transfer(self):
        for p in POLICIES:
            for r in self.pairs:
                if r[p+'_recovered']:
                    self.assertTrue(all(r[p+'_'+f] for f in
                        ('selected','hold','transfer','fresh','lower','verified','arrival_home','strict_complete')))
        r=next(v for v in read(OUT/'fsmorigin/trials.csv') if v['transfer']=='1')
        self.assertFalse(fields(r)['recovered'])
        with self.assertRaises(AssertionError):
            fields(dict(r,recovered='1'))

    def test_raw_and_summary(self):
        for name,rows in self.data.items():
            for raw,calc in zip(read(OUT/(name+'.csv')),rows,strict=True):
                self.assertEqual(raw,{k:str(calc.get(k,'')) for k in raw})
        for r in self.data['contrasts']:
            self.assertEqual(sum(r[k] for k in ('gained','lost','kept','neither')),60)

    def test_unchanged_limit(self):
        events=[dict(kind=k,tick='120',index='2',views='8',guard='clear',allow='1',prior_veto='0',
                     branch='primary',locked_mm='4.500',pooled_mm='4.2') for k in ('precheck','roi_guard')]
        self.assertEqual(floor_checks({'fresh':'1'},events)['roi_locked_mm'],4.5)
        for field,value in [('locked_mm','4.501'),('views','7'),('tick','140'),('guard','missing')]:
            with self.assertRaises(AssertionError):
                floor_checks({'fresh':'1'},[events[0],dict(events[1],**{field:value})])

    def test_safety_evidence(self):
        for t in self.data['totals']:
            self.assertEqual(t['n'],60)
            self.assertEqual(t['recovered']+sum(1 for r in self.pairs if r[t['policy']+'_stop']!='COMPLETE'),60)
        for job in JOBS:
            meta=json.loads((OUT/job/'run.json').read_bytes())
            self.assertEqual((meta['version'],meta['device'],meta['private'],meta['internet']),(1,'CPU',True,False))

    def test_native_obstacle_and_home_bounds(self):
        info=self.data['information']
        self.assertEqual({r['seed'] for r in info},{r['seed'] for r in self.pairs})
        self.assertEqual({r['seed'] for r in info if r['native_refresh']=='obstacle'},
                         {'6091006','6141022'})
        self.assertEqual(sum(r['with_native_refresh'] for r in info),23)
        self.assertEqual(sum(r.get('records',0) for r in info),576)
        for r in info:
            self.assertEqual(r['home_upper_mm']<0,r['category'] in ('home','blind'))
            self.assertEqual(r['with_native_refresh'],
                             int(r['native_refresh']=='front' and r['oracle_stop']=='COMPLETE'))
        self.assertEqual([t['recovered'] for t in self.data['totals']],[0,15,25])
        self.assertEqual([t['arrival_home'] for t in self.data['totals']],[0,16,25])
        self.assertEqual([r['seed'] for r in self.pairs if r['current_recovered']
                         and not r['oracle_recovered']],['6121014'])
