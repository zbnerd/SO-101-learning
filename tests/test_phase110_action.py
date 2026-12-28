"""Regression checks for the two tasks, using only small synthetic inputs and public metadata."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))

from phase110_clips import windows, reduce_rgb, PAST, FUTURE
from phase110_rgbpath import generate, PathNet, inputs, groups
from phase110_action import ranked, features, FIELDS
from phase110_evaluate import endpoint
from phase110_explore import lock, OUT, read
from phase110_value import evaluate


def box():
    return SimpleNamespace(name='square_bin',outer=OUTER.copy(),inner=OUTER-.008,
           center=np.zeros(2),yaw=0.,coverage=1.,uncertainty=.004,height=.049,
           status='clear',confidence=1.,count=180,floor=.004)


class CameraPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Same read-only rig bootstrap as the 10.9 tests. No network or camera weights.
        from phase109_book import PREV
        from contextlib import chdir
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        root=Path(__file__).resolve().parents[1]
        global bound, square, remaining, valid, window, OUTER, shell
        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(sys,'argv',['test','look109']):
            Path('protocol.json').write_bytes((root/'results/phase09-pair-v1/protocol.json').read_bytes())
            Path('records.json').write_text(json.dumps(json.loads((PREV/'zo-bank/runtime.json').read_bytes())['config']))
            Path('allocation.json').write_bytes((PREV/'zo-bank.json').read_bytes())
            from phase110_mixed import bound, square, remaining, valid, window, OUTER, shell

    def test_alignment(self):
        time=np.arange(152)/30
        task=np.zeros(len(time),int)
        anchors=windows(18,136,task,0,time)
        self.assertTrue(np.all(anchors+PAST.min()>=18))
        self.assertTrue(np.all(anchors+FUTURE.max()<136))
        self.assertEqual(FUTURE.tolist(),list(range(1,31)))
        task[53]=1
        time[95:]+=.3
        kept=windows(18,136,task,0,time)
        self.assertLess(len(kept),len(anchors))
        for tick in kept:
            self.assertFalse(tick-15<=53<=tick+30 or tick-15<95<=tick+30)

    def test_rgb_axes(self):
        pair=np.zeros((2,96,128,3),np.uint8)
        pair[0,:4,:4,1]=255
        pair[1,:,:,0]=10
        x=reduce_rgb(pair)
        self.assertEqual(x.shape,(2,3,24,32))
        self.assertEqual(x[0,1,0,0],255)
        self.assertTrue((x[1,0]==10).all())
        self.assertEqual(x[0,0].sum(),0)

    def test_prediction_is_camera_conditioned(self):
        with torch.random.fork_rng():
            torch.manual_seed(1)
            x=torch.ones(2,6,6)
            frames=torch.zeros((2,2,3,24,32),dtype=torch.uint8)
            frames[0,1]=255
            stats=(torch.zeros(36),torch.ones(36),torch.ones(6))
            self.assertEqual(inputs(x).shape,(2,36))
            for visual in (False,True):
                model=PathNet(visual).eval()
                out=generate(model,stats,x,frames)
                self.assertEqual(out.shape,(2,30,6))
                self.assertEqual(torch.allclose(out[0],out[1]),not visual)

    def test_episode_lock(self):
        ep=np.repeat(np.arange(12),3)
        labels=np.repeat(['train','validation','test','probe'],9)
        split=groups(ep,labels)
        val=set(ep[split['val'].numpy()])
        held=set(ep[split['held'].numpy()])
        self.assertTrue(val.isdisjoint(held))
        self.assertEqual(val|held,{3,4,5})

    def test_registered_extent(self):
        b=box()
        self.assertTrue(square(b))
        for yaw in np.linspace(-.12,.12,21):
            b.yaw=yaw
            self.assertGreaterEqual(bound(b)[0],np.linalg.norm(OUTER)/2+.012)
            self.assertGreater(window(b)[0],bound(b)[0])
        b.outer[1]=.22
        self.assertFalse(square(b))

    def test_unassigned_returns_retained(self):
        b=box()
        pts=np.array([[0,0,.004],[.103,.088,.049],[.07,.01,.018],
                      [.16,.08,.028],[.104,0,.07]])
        np.testing.assert_array_equal(remaining(pts,b),pts[2:])
        b.status='occluded'
        self.assertFalse(square(b))

    def test_floor_conflict_never_cleared(self):
        b=box()
        info=dict(hole_mm=1.,raised=0,coverage=1.,delta_mm=0.,ox=.208,oy=.182,x=0.,
                  y=0.,floor=.004,rim_z=.049,yaw=.0)
        self.assertTrue(valid(info,b))
        for k,v in [('raised',2),('coverage',.92),('delta_mm',4.1),('yaw',.05),('ox',.25),('floor',np.nan)]:
            self.assertFalse(valid(dict(info,**{k:v}),b))

    def test_existing_round_bound(self):
        b=box()
        b.name='round_bin'
        b.outer=np.array([.21,.21])
        self.assertEqual(bound(b),shell.shape(b))
        self.assertFalse(square(b))

    def test_only_clear_options(self):
        e=[dict(phase='arm_view',result='clear',score=s,angle=q) for s,q in [(1,.7),(.9,.35),(.7,.175)]]
        e[0]['result']='blind_sweep'
        self.assertEqual([v['angle'] for v in ranked(e,.35)],[.35,.175])
        self.assertFalse(ranked(e[:2],.35))
        with self.assertRaises(ValueError):
            ranked(e,.7)
        v=features(np.empty((0,3)),dict(angle=.7,seconds=1.,min_mm=14.,visible=0.))
        self.assertEqual(len(v),len(FIELDS))
        self.assertTrue(np.isfinite(v).all())

    def test_angles_do_not_average_opposite_routes(self):
        self.assertAlmostEqual(endpoint([.35,.7],[.6,.4])[0],.49)
        self.assertEqual(endpoint([-.7,.7],[.5,.5])[0],-.7)
        self.assertEqual(endpoint([.7,-.7],[.1,.9])[0],-.7)
        with self.assertRaises(ValueError):
            endpoint([.2,.4],[float('nan'),.9])

    def test_oracle_and_paired_labels(self):
        y=torch.tensor([[[1.,1.],[0.,0.]],[[0.,1.],[1.,1.]]])
        out=evaluate(torch.zeros_like(y),y)
        self.assertEqual((out['upper'],out['complete'],out['different']),(2,1,2))

    def test_offline_cameras(self):
        from phase110_infer import cameras
        batch=np.full((3,2,96,128,3),42,np.uint8)
        result=cameras(batch)
        np.testing.assert_array_equal(result,cameras(result))
        self.assertEqual(result.shape,(3,2,3,24,32))
        batch[0,1]=0
        with self.assertRaises(ValueError):
            cameras(batch)

    def test_unreported_incidents(self):
        from phase110_task_score import ARMS,FLAGS,table
        cases=[dict(method=arm,source='rule',seed='1',shape='round_bin',paired=0,
                    ctrl_sha='none',steps=0,**{k:'' if k=='wrong' else '0' for k in FLAGS})
               for arm in ARMS]
        summaries,_=table(cases)
        self.assertEqual(summaries[0]['wrong_recorded'],0)
        cases[0]['collision']='1'
        with self.assertRaises(AssertionError):
            table(cases)

    def test_original_and_new_denominators(self):
        from phase110_task_score import table
        from phase110_compare import counts
        from phase110_explore import digest
        checked=json.loads((OUT/'audit.json').read_text())
        for key,h in checked['ledger_sha'].items():
            self.assertEqual(h,digest(OUT/(key+'.csv')))
        rows=read(OUT/'policies.csv')
        for r in rows:
            r['paired']=int(r['paired'])
        summary,_=table(rows)
        self.assertEqual({r['n'] for r in summary if r['group']=='eligible'},{6})
        self.assertEqual({r['n'] for r in summary if r['group']=='all'},{30})
        for row in summary:
            self.assertGreaterEqual(row['complete'],row['recovered'])
            self.assertEqual(row['strict_complete'],row['recovered'])
        self.assertAlmostEqual(counts('both','arm',30,9,8)['rate'],.3)

    def test_direct_and_smoothness(self):
        from phase110_smoothness import rates
        q=np.zeros((1,30,6))
        q[0,:,5]=np.arange(30)
        np.testing.assert_array_equal(rates(q),[[0,0,0]])
        q[0,:,0]=np.arange(30)
        np.testing.assert_array_equal(rates(q),[[30,0,0]])
        direct=read(OUT/'direct.csv')
        self.assertEqual(len(direct),60)
        self.assertEqual(len(set(v['initial'] for v in direct)),30)
        self.assertTrue(all(v['gate']=='look_rate' and v['rate_ok']=='0' for v in direct))
        self.assertTrue(all(float(v['internal_a'])>6.1 for v in direct))

    def test_locked_seeds(self):
        self.assertEqual(json.loads(json.dumps(lock())),json.loads((OUT/'lock.json').read_text()))
        seeds=set()
        for fname in sorted(OUT.glob('*_draws.csv')):
            for r in read(fname):
                self.assertNotIn(r['seed'],seeds)
                seeds.add(r['seed'])
                self.assertEqual(bool(int(r['accepted'])),not any(int(r[k]) for k in ('robot_cube','robot_bin','cube_bin')))
