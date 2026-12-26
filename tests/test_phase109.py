"""Phase 10.9 independent ledger checks. No Kaggle, robot, GPU or model required."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase109_audit import read,ACTIONS,CONSTANT
from phase109_collect import permitted,verify,identity,signature,digest
from phase109_score import KG,OUT,PREV,combine,key,mapping

def load(name):
    return json.loads((OUT/name).read_bytes())

class ObservationTests(unittest.TestCase):
    def test_original_only(self):
        row=dict(eligible=1,gate='clear',supervisor='dry_pass')
        def eligible(split='train',mode='original',status='clear',aligned=True,**kw):
            return permitted(split,mode,row|kw,status,aligned,{'conflict'})
        self.assertTrue(eligible())
        self.assertTrue(eligible(split='validation'))
        for bad in (dict(split='diagnostic'),dict(mode='fusion'),dict(mode='interval'),
                    dict(eligible=0),dict(gate='unknown_height'),dict(supervisor='blocked'),
                    dict(aligned=False),dict(status='conflict')):
            self.assertFalse(eligible(**bad))

    def test_checkpoint_isolation(self):
        alloc=json.loads((PREV/'zo-bank.json').read_bytes())
        meta=load('collection.json')
        legacy=identity(alloc)
        self.assertNotEqual(legacy,meta['spec'])
        with self.assertRaises(ValueError):
            verify({'spec':legacy,'rows':[{}]*8},meta['spec'])
        self.assertNotEqual(identity(dict(mode='original',actions=ACTIONS)),
                            identity(dict(mode='all_original',actions=ACTIONS)))
        self.assertNotEqual(identity(dict(version=1,actions=ACTIONS)),
                            identity(dict(version=2,actions=ACTIONS)))
        self.assertNotEqual(identity(dict(actions=ACTIONS)),identity(dict(actions=ACTIONS[:-1])))

    def test_pilot_order(self):
        trial=defaultdict(list)
        for r in read(OUT/'pilot.csv'): trial[r['seed'],r['order']].append(r)
        self.assertEqual(len(trial),9)
        for s,_ in trial:
            f=trial[s,'forward']
            self.assertEqual([x['action'] for x in f],ACTIONS)
            self.assertEqual([x['action'] for x in trial[s,'reverse']],ACTIONS[::-1])
            for tag in ('reverse','shuffle'):
                self.assertEqual(signature(f),signature(trial[s,tag]))
                self.assertEqual({(r['action'],r['observation'],r['verdict']) for r in f},
                                 {(r['action'],r['observation'],r['verdict']) for r in trial[s,tag]})

    def test_missing_label_and_mismatched_pose(self):
        sample=dict(seed='1',action='a',issued='1',parent='root',pose_sha='p',success='',reason='unknown')
        self.assertEqual(combine(sample,None)['success'],'')
        with self.assertRaises(ValueError):
            combine(sample,dict(sample,pose_sha='other',success='1'))

    def test_supervised_recollection(self):
        rows=read(OUT/'choices.csv')
        old=mapping([x for x in read(PREV/'zo-bank/choices.csv')
                     if x['mode']=='original' and x['split'] in ('train','validation')])
        backup=mapping(read(KG/'reobserved.csv'))
        endpoints=mapping(read(KG/'endpoints.csv'))
        self.assertEqual(len(rows),4800)
        self.assertEqual(sum(int(r['issued']) for r in old.values()),928)
        self.assertEqual(len(backup),3337)
        self.assertEqual(set(endpoints),set(backup))
        for r in rows:
            k=key(r)
            self.assertEqual(r['parent'],r['after_parent'])
            self.assertEqual(old[k]['gate'],r['gate'])
            self.assertEqual(r['eligible'],r['issued'])
            if r['issued']=='1':
                self.assertEqual((r['supervisor'],r['gate'],r['aligned'],r['veto']),('dry_pass','clear','1','0'))
                self.assertEqual(r['success'],backup[k]['success'])
                self.assertEqual(r['reason'],backup[k]['reason'])
                self.assertEqual(r['pose_sha'],endpoints[k]['pose_sha'])
                self.assertEqual(r['steps'],r['checks_600'])
                self.assertGreaterEqual(float(r['min_mm']),8.)
                self.assertEqual(int(r['steps'])%20,0)
            else:
                self.assertEqual((r['steps'],r['success']),('0',''))
        self.assertEqual(sum(int(r['issued']) for r in rows if r['action']=='adapt_turn'),462)
        self.assertEqual(load('collection.json')['diagnostic_issued'],0)
        self.assertEqual(sum(int(x['steps']) for x in rows),2438840)

    def test_matrix_and_frozen_policy(self):
        old=load('old/audit.json')
        self.assertEqual(old['validation']['all8_oracle_bounds'],[62,80])
        data=read(OUT/'matrix.csv')
        train=[r for r in data if r['split']=='train']
        valid=[r for r in data if r['split']=='validation']
        self.assertEqual((len(train),len(valid)),(500,100))
        chosen=max(CONSTANT,key=lambda a:sum(r[a]=='1' for r in train))
        self.assertEqual(chosen,load('frozen_all.json')['action'])
        self.assertEqual(chosen,'shoulder')
        self.assertEqual(Counter(x[a] for a in ACTIONS for x in valid),{'1':231,'0':346,'X':223})
        self.assertEqual(sum(any(x[a]=='1' for a in ACTIONS) for x in valid),75)
        self.assertEqual(sum(x[chosen]=='1' for x in valid),55)
        self.assertEqual(sum(x['minus_turn']=='1' for x in valid),59)
        self.assertAlmostEqual(old['best_of_k_rad']['kmeans_32']['other'],.07451,5)

    def test_waypoint_baseline(self):
        windows=read(KG/'knots.csv')
        self.assertEqual(len(windows),77*4)
        self.assertEqual(len({key(x) for x in windows}),77)
        self.assertTrue(all(x['q_match']=='1' for x in windows))
        avg=lambda k:np.mean([float(x['rmse_rad']) for x in windows if x['method']==k])
        self.assertEqual(avg('servo'),0.)
        self.assertLess(avg('hold7'),avg('residual'))
        self.assertLess(avg('residual'),avg('quintic'))

class TransportTests(unittest.TestCase):
    def test_offline_only(self):
        rows=read(KG/'diagnosis.csv')
        self.assertEqual(len({(x['track'],x['rank']) for x in rows}),78)
        self.assertEqual(Counter(x['offset_mm'] for x in rows),{'0':78,'8':78,'-8':78})
        self.assertEqual(sum(float(x['goal_mm'])<=0 for x in rows),231)
        self.assertTrue(all(x['reproduced']=='1' and x['issued']=='0' and x['link']=='shoulder' for x in rows))
        self.assertTrue(all(float(x['error_mm'])==0 for x in rows))
        self.assertTrue(all(float(x['geom_lower_mm'])>8 for x in rows))

    def test_request_identity_and_no_retry(self):
        train={x['seed'] for x in load('scenes/train.json')['training']}
        selections=read(OUT/'selections.csv')
        scenes=read(OUT/'transport.csv')
        self.assertEqual(sum(int(x['two_or_more']) for x in scenes),2)
        self.assertEqual(sum(int(x['strict_oracle']) for x in scenes),4)
        for s in scenes:
            d=load('scenes/'+s['case']+'.json')
            self.assertNotIn(d['seed'],train)
            for k in ['start','ctrl','jaw','observed_bin','sim_start','held']:
                self.assertEqual(len({str(x[k]) for x in d['rows']}),1)
            self.assertEqual(len({tuple(x['knots'][-1]) for x in d['rows'] if 'knots' in x}),1)
            self.assertEqual(set(d['results']),{x['name'] for x in d['rows'] if x['valid']})
            for r in d['rows']:
                if not r['valid']: continue
                self.assertGreater(float(r['servo_mm']),0)
                self.assertEqual(r['n600'],20*len(r['q30']))
                self.assertLessEqual(d['results'][r['name']]['steps'],18000)
            for method,names in [('rules',['left','right','above','direct']),('kmeans',['km0','km1','km2'])]:
                valid=sorted((r['seconds'],r['length'],r['name']) for r in d['rows'] if r['valid'] and r['name'] in names)
                picked=next(r for r in selections if r['case']==s['case'] and r['method']==method)
                self.assertEqual(picked['chosen'],valid[0][-1] if valid else '')
        f={r['name']:r for r in load('scenes/fork.json')['rows']}
        np.testing.assert_allclose(f['mean']['knots'][0],np.mean([f[k]['knots'][0] for k in ('left','right')],0))
        self.assertEqual(f['direct']['valid'],0)
        self.assertEqual(f['mean']['kind'],'above')

    def test_verified_clearance_and_repeat(self):
        details=read(OUT/'carry_diagnosis.csv')
        self.assertEqual(Counter(x['location'] for x in details),{'interior':3,'endpoint':231})
        self.assertTrue(all(float(x['final_bound_mm'])>0 and x['classification']=='conservative_envelope' for x in details))
        self.assertEqual(len(read(KG/'tight.csv')),18)
        repeat=read(KG/'replica.csv')
        self.assertEqual(len(repeat),72)
        self.assertEqual(sum(x['valid']=='1' for x in repeat),30)
        self.assertTrue(all(x['measured_kind']==x['planned_kind'] for x in repeat if x['valid']=='1'))
        self.assertTrue(all(x['valid']=='0' for x in repeat if x['case'].startswith('tall')))

    def test_candidate_budget(self):
        from phase109_budget import candidates
        copies=np.zeros((32,5))
        self.assertEqual(len(candidates(copies,'mse',32)),1)
        copies[:,0]=np.arange(32)
        self.assertEqual(len(candidates(copies,'directional',4)),4)
        with self.assertRaises(ValueError): candidates(copies,'mse',32)
        with self.assertRaises(ValueError): candidates(copies,'diffusion',33)
        with self.assertRaises(ValueError): candidates(np.full((2,5),np.nan),'diffusion',32)

    def test_private_outputs_and_no_training(self):
        runs=load('runs.json')['kaggle']
        self.assertEqual(len(runs),8)
        for job in runs:
            self.assertEqual(job['accelerator'],'CPU')
            self.assertTrue(job['private'] and not job['internet'])
            self.assertEqual(job['status'],'COMPLETE')
            for file,h in job['metrics'].items():
                self.assertEqual(digest(KG/file),h)
        controls=read(KG/'expert.csv')
        self.assertTrue(all(x['strict']=='1' and x['complete']=='1' for x in controls))
        self.assertEqual(len({(x['seed'],x['initial'],x['sha']) for x in controls}),2)
        rows=read(KG/'schedules.csv')
        self.assertEqual(len(rows),14)
        self.assertFalse({r['seed'] for r in rows}&{x['seed'] for x in read(OUT/'nine_paired.csv')})
        self.assertEqual(sum(int(x['complete']) for x in rows),0)
        self.assertEqual(sum(int(x['hold']) for x in rows if x['policy']=='diffusion' and x['schedule']=='ensemble'),2)
