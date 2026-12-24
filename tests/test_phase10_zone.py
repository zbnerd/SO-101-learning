import json
import unittest
from collections import Counter
from pathlib import Path
import numpy as np

import phase10_zone_map as mapping

ROOT=Path(__file__).resolve().parents[1]/'results/phase10-spatial-v1'


class ZoneTests(unittest.TestCase):
    def test_split(self):
        batch=json.loads((ROOT/'zo-probe.json').read_text())['jobs']['zo-probe']
        self.assertEqual(Counter(r['split'] for r in batch),dict(pilot=16,archive=114,posthoc=19))
        for k in ['scene','seed']:
            self.assertEqual(len({r[k] for r in batch}),len(batch))

    def test_support_includes_hidden_corners_and_round_wall(self):
        for yaw in np.linspace(-.12,.12,25):
            c,s=np.cos(yaw),np.sin(yaw)
            for r in (0,.1046):
                a=np.arange(64)*np.pi/32
                xy=(np.array([np.cos(a),np.sin(a)]).T*r if r else
                    np.array([[x,y] for x in (-.104,.104) for y in (-.091,.091)])@[[c,s],[-s,c]])
                points=np.resize(xy,(64,2))
                points[:,0]+=.0039
                axis,limit=mapping.support([np.c_[points,np.full(64,.048)]])
                self.assertLessEqual(float((xy@axis-limit).max()),1e-12)

    def test_reject_uncorroborated(self):
        for z in (.059,.01,np.nan):
            with self.assertRaises(ValueError):
                mapping.support([np.full((33,3),z)])

    def test_unknown_and_conflict(self):
        n=len(mapping.GRID)
        no=np.zeros(n,bool)
        yes=~no
        hit=(yes,no,yes,no.astype(float))
        empty=(no,yes,no,yes.astype(float))
        for readings in [[(no,no,no,no.astype(float))],[hit,empty,empty,empty]]:
            grids=mapping.grids(readings)
            for name in ('voxel','probabilistic','surface','history'):
                self.assertFalse((grids[name]==0).any())
            self.assertTrue((grids['esdf']==0).all())

    def test_balanced(self):
        data=json.loads((ROOT/'zo-bank.json').read_text())['jobs']['zo-bank']
        for label,n in [('train',500),('validation',100)]:
            rows=[r for r in data if r['split']==label]
            self.assertEqual(Counter(r['seed']%2 for r in rows),{0:n//2,1:n//2})
            self.assertEqual(Counter(r['group'] for r in rows),dict.fromkeys(('narrow','cube','bin','both'),n//4))

    def test_graph_input(self):
        import phase10_zone_graph as scene
        links=[([0.,0.,.05],[1.,0.,0.],[.03,.02,.04])]*6
        cameras=[np.r_[0.,0.,.87,np.eye(3).ravel(),48.]]*3
        nodes=scene.graph(links,np.zeros(25),[np.empty((0,3))],cameras,.3)
        self.assertTrue((nodes[8:11,11]==0).all())
        self.assertTrue(nodes[11,11]==1)
        edges=scene.edges(nodes)
        self.assertEqual(edges.shape,(17,17,11))
        self.assertTrue((edges[16,:,-1]==0).all())
        self.assertTrue(np.allclose(edges[:,:,:3],-edges.transpose(1,0,2)[:,:,:3]))

    def test_reproduction(self):
        import csv
        with (ROOT/'zo-probe/choices.csv').open() as fp:
            data=list(csv.DictReader(fp))
        self.assertTrue(all(not r['success'] for r in data if r['issued']=='0'))
        self.assertTrue(all(r['mode']=='original' and r['gate']=='clear' and r['split']=='pilot'
                            for r in data if r['issued']=='1'))
        before=Counter(r['gate'] for r in data if r['split']=='archive' and r['mode']=='original')
        self.assertEqual(before,dict(blind_zone=416,blind_sweep=11,clear=29))
        self.assertTrue(all(float(r['least_mm'])>=0 for r in data if r['least_mm']))


class SpatialModelTests(unittest.TestCase):
    def test_tensor_contracts(self):
        import torch
        import phase10_zone_net as net
        n=torch.zeros(3,17,31)
        n[:,:,11]=1
        e=torch.ones(3,17,17,11)
        p=torch.zeros(3,128,3)
        x=torch.zeros(3,30)
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            for name in net.METHODS:
                model=net.Score(name).eval()
                pred=model(n,e,p,x,torch.zeros(3,6),x)
                self.assertEqual(pred.shape,(3,4))
                self.assertTrue(torch.isfinite(pred).all())
            for name in net.PROPOSALS[4:]:
                model=net.Proposal(name).eval()
                a=model.draw(x,n,e,p,4,torch.Generator().manual_seed(803))
                self.assertEqual(a.shape,(3,4,5))
                self.assertTrue(torch.isfinite(a).all())

    def test_missing_observation_not_negative(self):
        import torch
        from phase10_zone_net import masked_loss
        y=torch.tensor([[0.,-1.,2.,1.],[1.,1.,3.,0.]])
        scores=torch.zeros(2,4)
        ref=masked_loss(scores,y)
        scores[0,1]=101.
        self.assertEqual(ref.item(),masked_loss(scores,y).item())
        scores[1,1]=101.
        self.assertNotEqual(ref.item(),masked_loss(scores,y).item())

    def test_alternatives_and_veto(self):
        from phase10_zone_search import budgeted,contingent
        c=[dict(seconds=.4,delta=[a]*5,prediction=[p,.8,30.,.1])
           for a,p in [(0.,.03),(0.,.99),(.03,.7),(.06,np.nan)]]
        self.assertEqual([j for _,j,_ in budgeted(c,True,4)],[2,0])
        seen=[]
        def check(action):
            seen.append(action)
            return 'occluded' if action==0 else 'overload'
        records=list(contingent([0,1,2],[.8,.6,.2],[1,1,1],check))
        self.assertEqual(seen,[0,1])
        self.assertEqual(records[1]['parent'],0)

    def test_waypoint_head(self):
        import torch
        from phase10_zone_route import Knots
        n=torch.zeros(3,17,31)
        n[:,:,11]=1
        e=torch.ones(3,17,17,11)
        p=torch.zeros(3,128,3)
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            for name in ('bc','act','diffusion','graph_diffusion','residual'):
                y=Knots(name).eval()(torch.zeros(3,30),torch.zeros(3,5),(n,e,p))
                self.assertTrue(torch.isfinite(y).all())
                self.assertEqual(tuple(y.shape),(3,15))

    def test_regional_bank_has_no_heldout_or_missing_actions(self):
        import csv
        ref=json.loads((ROOT/'zo-bank.json').read_text())['jobs']['zo-bank']
        assert {r['split'] for r in ref}=={'train','validation','diagnostic'}
        self.assertEqual(len({x['scene'] for x in ref}),648)
        with (ROOT/'zo-bank/choices.csv').open() as f:
            raw=[x for x in csv.DictReader(f) if x['mode']=='original']
        self.assertEqual(Counter(r['split'] for r in raw),dict(train=4000,validation=800,diagnostic=192))
        self.assertEqual(sum(not x['preview_ms'] for x in raw),8)
        self.assertEqual(sum(x['issued']=='1' for x in raw),928)
        for x in raw:
            if x['issued']=='0':
                self.assertEqual(x['success'],'')
            else:
                self.assertEqual(x['supervisor'],'dry_pass')
                self.assertEqual(x['gate'],'clear')

    def test_missing_timing_is_not_zero_cost(self):
        from phase10_zone_net import masked_loss
        import torch
        y=torch.tensor([[0.,-1.,-1.,0.]])
        p=torch.zeros_like(y)
        before=masked_loss(p,y)
        p[0,2]=300.
        self.assertEqual(before.item(),masked_loss(p,y).item())

    def test_proof_manifest_and_discordance(self):
        from phase10_zone_outcomes import registry, paired, holm
        data=registry('zo-proof')
        self.assertEqual(len(data),72)
        old={r['seed']:r for r in data if r['policy']=='A'}
        new={r['seed']:r for r in data if r['policy']=='C'}
        self.assertEqual({s:r['initial'] for s,r in old.items()},{s:r['initial'] for s,r in new.items()})
        moved=[s for s,r in old.items() if r['zone'] and new[s]['observed']]
        self.assertEqual(len(moved),7)
        self.assertTrue(all(new[s]['reason']=='approach_tamp_unverified' for s in moved))
        self.assertTrue(all(old[s]['complete']==new[s]['complete'] for s in old))
        table=paired([0]*6,[1]*6)
        self.assertEqual(table['p'],.03125)
        self.assertEqual(table['zero_to_one'],6)
        more=[dict(p=1.),table,dict(p=.05)]
        holm(more)
        self.assertEqual([r['holm'] for r in more],[1.,.09375,.1])
        with self.assertRaises(ValueError):
            paired([0,1],[1])

    def test_archive_version_hashes(self):
        import hashlib
        for k in ('zo-bank','zo-probe','zo-proof'):
            card=json.loads((ROOT/k/'run.json').read_text())
            self.assertTrue(card['private'])
            self.assertEqual(card['device'],'CPU')
            for f,h in card['sha256'].items():
                self.assertEqual(hashlib.sha256((ROOT/k/f).read_bytes()).hexdigest(),h)

    def test_qualification_requires_safe_controls_and_real_task(self):
        from phase10_zone_freeze import screen
        neg=[dict(arm=a,case=k,issued=0,danger=0) for a in 'ABCDEFGHI' for k in range(14)]
        trials=[dict(policy=a,seed=i,complete=int(i<2),select_ok=1,observed=1,safety=0,
                    split='validation' if i<16 else 'diagnostic') for a in 'ABCDEFGHI' for i in range(36)]
        self.assertTrue(all(r['eligible'] for r in screen(trials,neg).values()))
        neg[0]['danger']=1
        trials[37]['safety']=1
        trials[72]['checked_observation']=0
        trials[108]['complete']=trials[109]['complete']=0
        result=screen(trials,neg)
        self.assertEqual([a for a,r in result.items() if not r['eligible']],list('ABCD'))
        with self.assertRaises(AssertionError):
            screen(trials,neg[:-1])

    def test_fit_validation_and_missing_labels(self):
        from phase10_zone_models import verified, rows
        folder,inventory=verified('zo-fit')
        self.assertIn('training.pt',inventory)
        bank=rows(ROOT/'zo-bank/scenes.csv')
        valid={r['seed'] for r in bank if r['split']=='validation'}
        preds=rows(folder/'forecast.csv')
        self.assertEqual(len(preds),6000)
        self.assertEqual({r['seed'] for r in preds},valid)
        options=[r for r in rows(ROOT/'zo-bank/choices.csv') if r['seed'] in valid and r['mode']=='original']
        self.assertEqual(sum(r['success']!='' for r in options),160)
        self.assertTrue(all(r['issued']=='1' or r['success']=='' for r in options))
        seen=[r for r in rows(folder/'curves.csv') if r['kind']=='diffusion']
        self.assertEqual(len(seen),36)
        self.assertEqual(seen[:18],seen[18:])
        self.assertEqual({r['count'] for r in seen},{'368'})

    def test_development_protocol_prevents_test_reuse(self):
        from phase10_zone_cpu import config_for, digest
        dev=json.loads((ROOT/'zo-dev.json').read_text())
        self.assertEqual(dev['reuse'],digest(ROOT/'zo-proof.json'))
        self.assertEqual(len(dev['shadow']),12)
        self.assertFalse({r['split'] for r in dev['shadow']}-{'validation','diagnostic'})
        self.assertEqual(dev['weights'],config_for('BDEFGHI')['weights'])
        self.assertEqual(dev['margin_mm'],8)
        self.assertEqual(dev['hz'],[600,30])
        self.assertEqual(len(dev['jobs']['zo-dev']),36)
        self.assertEqual(len(dev['safety']),14)
        self.assertFalse(set(dev['labels'])&set('AC'))

    def test_manual_ddp_receipt(self):
        from phase10_zone_models import verified, rows, load
        folder,_=verified('zo-verify')
        card=load(ROOT/'zo-dual-v2.json')
        self.assertTrue(card['private'] and card['manual'])
        self.assertEqual(card['progress']['done'],240)
        self.assertEqual(len(card['files']),16)
        snapshots=rows(folder/'snapshots.csv')
        self.assertEqual(len({x['sha'] for x in snapshots}),16)
        self.assertEqual(Counter(x['epoch'] for x in snapshots),{'29':8,'30':8})
        self.assertTrue(all(x['rank_states']=='2' for x in snapshots))
        seq=rows(folder/'curves.csv')
        self.assertEqual([int(x['done']) for x in seq],list(range(1,241)))
        self.assertEqual(seq[-1]['config'],card['progress']['config'])
        self.assertEqual(float(seq[-1]['validation']),card['progress']['validation'])
        self.assertTrue(all(x['issued']=='0' and x['positive_labels']=='77' for x in rows(folder/'scores.csv')))

    def test_encoder_and_sampler_not_combined(self):
        from phase10_zone_models import verified, rows, load
        folder,files=verified('zo-encoder')
        cfg=load(folder/'runtime.json')['config']
        self.assertIn('checkpoint_frozen_diffusion.pt',files)
        self.assertEqual({r['model'] for r in rows(folder/'quality.csv')},{'frozen_diffusion'})
        self.assertEqual(cfg['training'],load(ROOT/'zo-fit/runtime.json')['training'])
        self.assertEqual(len(rows(ROOT/'analysis/loss.csv')),21)
