"""Verify the pre-descent veto, one-retry semantics and the paired ledger."""
from contextlib import ExitStack,chdir
from pathlib import Path
from types import SimpleNamespace
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
from phase09_fsm_core import Stop,Supervisor
from phase09_fsm_task import Task
from phase109_precheck import attach,bank,assess,verdict
from phase109_prescore import OUT,read,design,load,REFS
from phase109_preaudit import compare
from test_phase109_floor import scene


def setup():
    b,missing,old,_ = scene()
    b.count,b.confidence,b.status,b.uncertainty = 289,1.,'clear',.004
    floor = np.array([[0.,0.,b.floor]])
    good = missing.copy()
    good[1] = np.vstack([good[1],floor])
    extra = [floor.copy() for _ in range(8)]
    return b,missing,good,extra


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from phase109_book import PREV
        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(sys,'argv',['test','look109']):
            Path('protocol.json').write_bytes((ROOT/'results/phase09-pair-v1/protocol.json').read_bytes())
            runtime = json.loads((PREV/'zo-bank/runtime.json').read_bytes())
            Path('records.json').write_text(json.dumps(runtime['config']))
            Path('allocation.json').write_bytes((PREV/'zo-bank.json').read_bytes())
            import phase109_shell
            cls.shell = phase109_shell

    def test_pooled_veto(self):
        b,_,good,extra = setup()
        ref,bin_ = bank.scan.measure(good,b)
        self.assertIsNotNone(bin_)
        for idx,xy in enumerate(((.016,.024),(.019,.022))):
            extra[idx] = np.vstack([extra[idx],[*xy,.011]])
            self.assertIsNotNone(bank.scan.measure(good+[extra[idx]],b)[1])
        log = assess(good,b,ref,extra)
        self.assertEqual(log['guard'],'occupied')
        self.assertEqual(log['pooled'],2)
        self.assertLess(log['locked_mm'],4.5)
        self.assertFalse(verdict(ref,log)['allow'])

    def test_missing_camera_or_nan(self):
        b,_,good,extra = setup()
        ref,_ = bank.scan.measure(good,b)
        for invalid in [extra[:-1],extra[1:]+[np.empty((0,3))],extra[1:]+[np.full((1,3),np.nan)]]:
            self.assertEqual(assess(good,b,ref,invalid)['guard'],'missing')

    def install(self,b,packets,extra):
        stack = ExitStack()
        self.addCleanup(stack.close)
        sensor = stack.enter_context(patch.object(bank.scan,'depths',side_effect=packets))
        capture = stack.enter_context(patch.object(bank,'capture',return_value=extra))
        events = []
        self.agent = a = SimpleNamespace(s=Supervisor(None,None),tape=SimpleNamespace(steps=120),
            c=SimpleNamespace(state='VERIFY_FREE_SPACE'),guard=SimpleNamespace(instance=SimpleNamespace(bin=b)),
            robot=lambda:(np.zeros(6),)*3,record=lambda kind,**row:events.append((kind,row)),
            go=Mock(),again=Mock(),observed=Mock())
        t = SimpleNamespace(top=0,d=SimpleNamespace(cam_xpos=np.zeros((1,3))))
        attach(a,stack)
        def scan(index):
            return bank.scan.measure(bank.scan.depths(t,None,1,index),b)
        return a,sensor,capture,events,lambda:Task.inspect(a,scan)

    def test_veto_latches_before_authorization(self):
        b,_,good,extra = setup()
        extra[7] = np.array([[0.,.01,.013],[0.,.02,.014]])
        a,raw,cam,log,run = self.install(b,[good],extra)
        with self.assertRaisesRegex(Stop,'precheck_occupied'):
            run()
        self.assertEqual(a.s.latched,'precheck_occupied')
        a.observed.assert_not_called()
        a.again.assert_not_called()
        self.assertEqual((raw.call_count,cam.call_count),(1,1))

    def test_first_veto_survives_clear_retry(self):
        b,_,good,extra = setup()
        occupied = good.copy()
        occupied[2] = np.vstack([occupied[2],[[0.,.02,.014],[0.,.03,.012]]])
        a,raw,cam,log,run = self.install(b,[occupied,good],extra)
        with self.assertRaisesRegex(Stop,'precheck_history'):
            run()
        self.assertEqual(log[-1][1]['guard'],'clear')
        a.again.assert_called_once()
        a.observed.assert_not_called()
        self.assertEqual((raw.call_count,cam.call_count),(2,1))

    def test_unchanged_recovery_no_duplicate(self):
        b,missing,_,extra = setup()
        a,raw,cam,log,run = self.install(b,[missing,missing],extra)
        self.assertIsNotNone(run()[1])
        self.assertEqual((raw.call_count,cam.call_count),(2,1))
        self.assertEqual(log[-1][1]['branch'],'recovery')
        self.assertEqual(a.c.occupancy,'free_patch')

    def test_original_clouds_retained(self):
        b,_,good,extra = setup()
        expected = bank.scan.measure(good,b)[0]
        a,raw,cam,log,run = self.install(b,[good],extra)
        self.assertEqual(expected,run()[0])
        self.assertEqual((raw.call_count,cam.call_count),(1,1))
        self.assertEqual(log[-1][1]['branch'],'primary')
        a.observed.assert_called_once()

    def test_no_recovery_for_repeated_obstruction(self):
        b,_,good,extra = setup()
        good[2] = np.vstack([good[2],[[0.,.02,.014],[0.,.03,.012]]])
        a,raw,cam,log,run = self.install(b,[good,good],extra)
        self.assertIsNone(run()[1])
        a.observed.assert_not_called()
        self.assertEqual((raw.call_count,cam.call_count),(2,0))


class Ledgers(unittest.TestCase):
    def test_native_depth_authorization(self):
        rows = read(OUT/'controls.csv')
        self.assertEqual(len(rows),57)
        self.assertEqual(rows[0]['authorized'],'1')
        blocked = [r for r in rows[1:] if r['baseline']=='1']
        self.assertEqual(len(blocked),8)
        self.assertTrue(all(r['latch']=='precheck_occupied' for r in blocked))
        self.assertTrue(all(r['authorized']==r['commands']=='0' for r in rows[1:]))

    def test_paired_execution(self):
        rows = read(OUT/'paired.csv')
        self.assertEqual(len(rows),111)
        self.assertEqual({x['seed']:x['cohort'] for x in rows},design())
        data = {job:load(job) for job in REFS}
        for row in rows:
            trial = data[row['job']][row['seed']][0]
            self.assertEqual(trial['recovered'],row['recovered'])
            self.assertLessEqual(int(row['fresh']),int(row['base_fresh']))
            self.assertTrue(all(row[k]=='0' for k in ('collision','drop','unexpected')))

    def test_occupied_pairs(self):
        # Recompute into a temporary directory so tests do not mutate the ledgers.
        import phase109_preaudit as module
        import phase109_prescore as score
        def redirect(path,rows):
            score.write(tmp/path.name,rows)
        with TemporaryDirectory() as work:
            tmp = Path(work)
            with patch.object(module,'write',redirect):
                compare()
            for name in ('probe_totals.csv','empty.csv','by_scene.csv','exceptions.csv'):
                self.assertEqual((OUT/name).read_bytes(),(tmp/name).read_bytes())
