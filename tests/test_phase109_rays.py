"""Stationary safety, evidence isolation and paired ray ledgers."""
from contextlib import ExitStack,nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock,patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase09_fsm_core import Stop,Supervisor
from phase09_fsm_task import Task
import phase109_rayguard as guard
from phase109_rayscore import OUT,read,design,tasks,audit,RAY_REPLAY
from test_phase109_precheck import setup


class DenseGuard(unittest.TestCase):
    def test_primary_and_recovery_keep_thresholds(self):
        b,missing,good,extra = setup()
        for primary in (missing,good):
            self.assertEqual(guard.check(primary,b,extra)['guard'],'clear')
            one = extra.copy()
            one[3] = np.array([[0.,0.,b.floor+.0031]])
            self.assertEqual(guard.check(primary,b,one)['guard'],'clear')
            one[5] = np.array([[.01,0.,b.floor+.0031]])
            self.assertEqual(guard.check(primary,b,one)['guard'],'occupied')
            self.assertEqual(guard.check(primary,b,one)['pooled'],2)

    def test_incomplete_camera_set_fails_closed(self):
        b,missing,good,extra = setup()
        for primary in (missing,good):
            for invalid in (extra[:-1],extra[:-1]+[np.full((1,3),np.nan)],extra[:-1]+[np.empty((0,3))]):
                self.assertEqual(guard.check(primary,b,invalid)['guard'],'missing')

    def test_cannot_fill_5mm_gap_without_evidence(self):
        b,missing,good,extra = setup()
        other = [np.array([[.02,.01,b.floor]]) for _ in extra]
        self.assertEqual(guard.check(missing,b,other)['guard'],'unresolved')

    def install(self,b,packet,extra):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(guard.bank.scan,'depths',return_value=packet))
        mock = stack.enter_context(patch.object(guard,'second',return_value=extra))
        a = SimpleNamespace(s=Supervisor(None,None),tape=SimpleNamespace(steps=20),
            c=SimpleNamespace(state='VERIFY_FREE_SPACE'),guard=SimpleNamespace(instance=SimpleNamespace(bin=b)),
            robot=lambda:(np.zeros(6),)*3,record=Mock(),go=Mock(),again=Mock(),observed=Mock())
        t = SimpleNamespace(m=None,mj=SimpleNamespace(Renderer=lambda *a,**k:nullcontext(None)))
        guard.attach(a,stack)
        def scan(index):
            return guard.bank.scan.measure(guard.bank.scan.depths(t,None,1,index),b)
        return a,mock,lambda:Task.inspect(a,scan)

    def test_original_veto_never_asks_for_more_points(self):
        b,missing,_,extra = setup()
        a,cam,run = self.install(b,missing,extra)
        self.assertIsNone(run()[1])
        a.observed.assert_not_called()
        cam.assert_not_called()

    def test_late_only_obstacle_fires_supervisor(self):
        b,_,good,extra = setup()
        extra[5] = np.array([[0.,0.,.009],[0.,.01,.009]])
        a,cam,run = self.install(b,good,extra)
        with self.assertRaisesRegex(Stop,'ray_occupied'):
            run()
        self.assertEqual(a.s.latched,'ray_occupied')
        a.observed.assert_not_called()
        cam.assert_called_once()

    def test_changed_state_fails_closed(self):
        b,_,good,extra = setup()
        a,cam,run = self.install(b,good,extra)
        def shifted(*args):
            a.tape.steps += 1
            return extra
        cam.side_effect = shifted
        with self.assertRaisesRegex(Stop,'changed_state'):
            run()
        a.observed.assert_not_called()

    def test_clear_uses_original_evidence(self):
        b,_,good,extra = setup()
        a,cam,run = self.install(b,good,extra)
        self.assertEqual(run()[0],guard.bank.scan.measure(good,b)[0])
        self.assertEqual(a.c.occupancy,'free_patch')
        cam.assert_called_once()

    def test_native_chain(self):
        rows = read(OUT/'controls.csv')
        self.assertEqual(len(rows),29)
        self.assertTrue(all(x['commands']=='0' for x in rows))
        self.assertEqual([r['mode'] for r in rows if int(r['authorized'])],['empty'])
        self.assertEqual(sum(x['mode']=='late' and x['latch']=='ray_occupied' for x in rows),14)

    def test_no_reselection(self):
        self.assertEqual(len(design()),24)


class Recorded(unittest.TestCase):
    def test_replayed_evidence(self):
        rows = sum([audit(job) for job in RAY_REPLAY],[])
        fixed = [r for r in rows if r['part']=='prior' and r['subset']=='stress']
        self.assertEqual(len(fixed),686)
        self.assertEqual(sum(int(r['combined']) for r in fixed),19)
        fresh = [r for r in rows if r['part']=='new']
        self.assertEqual(len(fresh),112*sum(r['subset']=='empty' for r in fresh))

    def test_task_stages(self):
        rows = tasks()
        self.assertEqual(len(rows),24)
        self.assertTrue(all(x['recovered']<=x['arrival_home'] for x in rows))
        self.assertTrue(all(x['same'] or x['false_stop'] for x in rows))
