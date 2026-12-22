import json
import unittest
from collections import Counter
from pathlib import Path
import numpy as np

import phase10_aff_decide as policy
from phase10_aff_metrics import comparison, quality

ROOT=Path(__file__).resolve().parents[1]/'results/phase10-affordance-v1'


class AffordanceTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros(30)
        self.scores=np.arange(9)/10

    def test_no_dispatch_on_bad_probabilities(self):
        for p in ([.1]*8,[.1]*8+[np.nan],[.1]*8+[1.1]):
            self.assertIsNone(policy.propose(p,'clear'))
        for code in policy.VETO:
            self.assertIsNone(policy.propose(self.scores,code))
            self.assertIsNone(policy.rule(self.x,code,True))

    def test_only_requested_actions_can_affect_decision(self):
        seen=[]
        def callback(j):
            seen.append(j)
            return policy.Reply(j,'target_scene',False,True,.004,.15)
        for name, expected in [('B',[3]),('D',[8]),('repeat',[8,7,6])]:
            seen.clear()
            replies,reason,log=policy.sequential({},self.x,'occluded',self.scores,name,callback)
            self.assertEqual(seen,expected)
            self.assertEqual([r.action for r in replies],expected)
            self.assertEqual(reason,'exhausted')
            self.assertEqual(len(log),len(seen))

    def test_conflicting_confirmation_stops(self):
        def batch(j):
            return policy.Reply(j,'target_scene' if j==8 else 'ok',j!=8,True,.004,.25,(.01*j,0))
        seq,reason,_=policy.sequential({},self.x,'clear',self.scores,'repeat',batch)
        self.assertEqual(len(seq),2)
        self.assertEqual(reason,'disagreement')

    def test_stop_cannot_be_undone(self):
        for why in ('bin_occupied','bin_conflict','calibration'):
            cb=lambda j:policy.Reply(j,why,False,False,0.,.1)
            path,why,_=policy.sequential({},self.x,'clear',self.scores,'E',cb)
            self.assertEqual((len(path),why),(1,'veto'))

    def test_reward_integrity(self):
        self.x[20]=.3
        a=policy.Reply(1,'target_scene',False,True,.004,.15)
        stopped=policy.rewards(self.x,[a],[1200],False,False,True)
        self.assertEqual((stopped['sparse'],stopped['dense']),(0.,0.))
        once=policy.rewards(self.x,[a],[20],False,False)
        twice=policy.rewards(self.x,[a,a],[20,20],False,False)
        self.assertEqual(once['destination'],twice['destination'])
        self.assertGreater(once['dense'],twice['dense'])
        self.assertLess(policy.rewards(self.x,[a],[20],False,True)['dense'],0)

    def test_single_class(self):
        out=quality([1,1],[1,1])
        self.assertEqual((out['roc'],out['ap'],out['ece'],out['brier']),(None,None,0.,0.))

    def test_paired(self):
        y=np.array([[0,1,1],[1,0,0],[0,0,0]])
        m=comparison(y,np.tile([1,0,2],(3,1)),y[:,0])
        self.assertEqual((m['gain'],m['loss'],m['top1'],m['top2'],m['upper']),(1,1,1,2,2))

    def test_parent_audit(self):
        import csv
        def read(name):
            with (ROOT/name).open() as f:
                return list(csv.DictReader(f))
        turns=read('aff-turn/turns.csv')
        parents={(x['seed'],x['action']):x for shard in 'abc' for x in read(f'aff-data-{shard}/previews.csv')}
        self.assertEqual(len(parents),500*4)
        for trial in turns:
            ref=parents[trial['seed'],trial['action']]
            self.assertEqual(ref['issued'],'0')
            self.assertFalse(ref['success'])
            self.assertEqual(trial['preview'],ref['reason'])
            self.assertEqual(trial['parent'],ref['parent'])
            if ref['reason']!='clear':
                self.assertEqual(trial['steps'],'0')
                self.assertFalse(trial['success'])
                self.assertFalse(trial['sha'])
            else:
                self.assertGreater(int(trial['steps']),0)
                self.assertEqual(len(trial['sha']),64)
                self.assertEqual(trial['wrong'],'0')

    def test_frozen_sources_and_data(self):
        import hashlib
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        cfg=json.loads((ROOT/'freeze.json').read_text())
        self.assertEqual(cfg['weight'],json.loads((ROOT/'aff-fit/runtime.json').read_text())['model'])
        self.assertEqual(sha(ROOT/'allocation.json'),cfg['allocation'])
        for key,source in cfg['modules'].items():
            self.assertEqual(sha(ROOT.parents[1]/'research'/(key+'.py')),source)
        for file in ROOT.glob('aff-*/run.json'):
            run=json.loads(file.read_text())
            self.assertTrue(run['private'])
            self.assertEqual(run['device'],'CPU')
            for name,digest in run['sha256'].items():
                self.assertEqual(sha(file.parent/name),digest)

    def test_recovery_uses_only_latest_failure_and_never_repeats(self):
        class Always:
            classes_=np.arange(2)

            def __init__(self,index):
                self.index=index

            def predict_proba(self,z):
                self.assert_state(z)
                p=self.index/10
                return np.array([[1-p,p]])

            def assert_state(self,z):
                assert z.shape==(1,44)
                assert z[0,30:39].sum()==1

        def reply(j):
            return policy.Reply(j,'target_scene',False,True,.004,.15)

        card={'history':[Always(i) for i in range(9)]}
        path,reason,log=policy.sequential(card,self.x,'clear',self.scores[::-1],'E',reply)
        self.assertEqual([x.action for x in path],[0,8,7])
        self.assertEqual(reason,'exhausted')
        self.assertEqual([i for i,p in log],[0,8,7])

    def test_scene_splits(self):
        jobs=json.loads((ROOT/'allocation.json').read_text())['jobs']
        data=[r for job,rows in jobs.items() if job.startswith('aff-data-') for r in rows]
        self.assertEqual(Counter((r['group'],r['split']) for r in data),
                         {(k,s):n for k in ('narrow','cube','bin','both') for s,n in [('train',100),('validation',25)]})
        self.assertEqual(sum(r['seed']%2 for r in data),250)
        all_rows=sum(jobs.values(),[])
        if (ROOT/'freeze.json').exists():
            test=sum(json.loads((ROOT/'freeze.json').read_text())['jobs'].values(),[])
            self.assertEqual(len(test),120)
            self.assertEqual(set(Counter((r['group'],r['seed']%2) for r in test).values()),{15})
            all_rows+=test
        for key in ('scene','seed'):
            self.assertEqual(len({r[key] for r in all_rows}),len(all_rows))


    def test_independent_live_history_and_scores(self):
        import csv
        def rows(path):
            with path.open() as stream:
                return list(csv.DictReader(stream))
        plan=json.loads((ROOT/'freeze.json').read_text())
        model=json.loads((ROOT/'aff-score/runtime.json').read_text())
        self.assertEqual(model['model'],plan['weight'])
        self.assertEqual(model['fit'],0)
        data=rows(ROOT/'analysis/test_scenes.csv')
        self.assertEqual(len(data),120)
        self.assertEqual({int(r['seed']) for r in data},{s['seed'] for v in plan['jobs'].values() for s in v})
        self.assertTrue(all(r['live_success']==r['E'] and r['live_match']==r['live_score_match']=='1'
                            and r['live_wrong']=='0' and 1<=int(r['live_requests'])<=3 for r in data))
        steps=rows(ROOT/'aff-score/test_steps.csv')
        self.assertEqual(len(steps),model['output']['test']['requests'])
        for r in data:
            actions=[x['action'] for x in steps if x['seed']==r['seed'] and x['policy']=='E']
            self.assertEqual(len(set(actions)),int(r['live_requests']))
        for pair in rows(ROOT/'analysis/test_pairs.csv'):
            if pair['group']!='all':
                continue
            a,b=pair['pair'].split(':')
            observed=Counter((int(x[a]),int(x[b])) for x in data)
            self.assertEqual([observed[k] for k in [(1,1),(0,1),(1,0),(0,0)]],
                             [int(pair[k]) for k in ('kept','gain','lost','failed')])


if __name__=='__main__':
    unittest.main()
