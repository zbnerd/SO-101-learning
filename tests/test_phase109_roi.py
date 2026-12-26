"""Region coverage, exact rays, unchanged vetoes and replay consistency."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock,patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
from phase09_fsm_core import Stop,Supervisor
from phase09_fsm_task import Task
from phase09_instances import Camera
import phase109_roi as roi
from phase109_roiscore import OUT,read,design,tasks,audit,ROI_REPLAY,FULL
from test_phase109_precheck import setup


class Geometry(unittest.TestCase):
    def test_all_angles_cover_admissible_volume(self):
        b,_,_,_ = setup()
        for side in (-1,1):
            for shift in (-.08,0,.08):
                b.center = np.array([.14+shift,side*.195])
                rad,cap = roi.limits(b)
                theta = np.arange(720)*np.pi/360
                xy = b.center+rad*np.c_[np.cos(theta),np.sin(theta)]
                ends = np.c_[np.tile(xy,(2,1)),np.repeat([0.,cap],720)]
                for a in roi.bank.ANGLES:
                    origin,R = roi.bank.pose(a,side)
                    x,y,u,v = roi.window(b,origin,R,48.)
                    c = (ends-origin)@R
                    uv = c[:,:2]/(-c[:,2:])*[1,-1]*(192/np.tan(np.deg2rad(24)))+[256,192]
                    seen = uv[((uv>=[0,0]) & (uv<[512,384])).all(axis=1)]
                    self.assertTrue(np.all((seen>=[x,y]) & (seen<[u,v])))

    def test_crop_keeps_principal_point_and_full_image_noise(self):
        xyz,R = roi.bank.pose(45,-1)
        a,c,u,v = (113,71,258,199)
        z = np.linspace(.50,.75,roi.H*roi.W).reshape(roi.H,roi.W)
        y,x = np.indices(z.shape)
        camera = Camera(xyz,R,48.,z.shape)
        rays = camera.rays(np.c_[x.ravel(),y.ravel()])
        noise = np.random.default_rng([6070000,112,9,261]).normal(0,.00015,z.size)
        full = xyz+rays*(z.ravel()+noise)[:,None]
        observed = roi.project(xyz,R,48.,(a,c,u,v),z[c:v,a:u],6070000,12,9)
        np.testing.assert_allclose(full.reshape(roi.H,roi.W,3)[c:v,a:u].reshape(-1,3),
                                   observed,rtol=0,atol=1e-14)

    def test_window_and_sensor_fail_closed(self):
        b,_,_,_ = setup()
        p,R = roi.bank.pose(90,1)
        for img in (np.zeros((2,3)),np.full((2,2),np.nan)):
            with self.assertRaises(ValueError):
                roi.project(p,R,48.,(1,1,3,3),img,1,2,5)
        b.center[:] = np.nan
        with self.assertRaises(ValueError):
            roi.window(b,p,R,48.)

    def test_height_and_rim_survive_trimming(self):
        b,_,_,_ = setup()
        rad,cap = roi.limits(b)
        self.assertGreater(rad,.101+.011)
        self.assertGreater(cap,b.height+.0015+.004)
        mask = roi.useful(np.array([[.111,0,b.height],[0,.090,b.floor+.0031],
                                    [0,.090,b.height+.0054],[0,.090,b.floor],
                                    [0,.198,b.floor],[.02,0,.11]]),b)
        self.assertEqual(mask.tolist(),[True]*4+[False]*2)


class Control(unittest.TestCase):
    def install(self,b,packet,extra):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(roi.bank.scan,'depths',return_value=packet))
        camera = stack.enter_context(patch.object(roi,'capture',return_value=(extra,100)))
        a = SimpleNamespace(s=Supervisor(None,None),tape=SimpleNamespace(steps=20),
            c=SimpleNamespace(state='VERIFY_FREE_SPACE'),guard=SimpleNamespace(instance=SimpleNamespace(bin=b)),
            robot=lambda:(np.zeros(6),)*3,record=Mock(),go=Mock(),again=Mock(),observed=Mock())
        roi.attach(a,stack)
        def scan(index):
            return roi.bank.scan.measure(roi.bank.scan.depths(None,None,1,index),b)
        return a,camera,lambda:Task.inspect(a,scan)

    def test_prior_stop_is_final(self):
        b,missing,_,extra = setup()
        a,cam,run = self.install(b,missing,extra)
        self.assertIsNone(run()[1])
        a.observed.assert_not_called()
        cam.assert_not_called()

    def test_late_obstacle(self):
        b,_,good,extra = setup()
        extra[2] = np.array([[0.,0.,.009],[0.,.01,.009]])
        a,cam,run = self.install(b,good,extra)
        with self.assertRaisesRegex(Stop,'roi_occupied'):
            run()
        self.assertEqual(a.s.latched,'roi_occupied')
        a.observed.assert_not_called()
        cam.assert_called_once()

    def test_crop_error_latches(self):
        b,_,good,extra = setup()
        a,cam,run = self.install(b,good,extra)
        cam.side_effect = ValueError('undersized buffer')
        with self.assertRaisesRegex(Stop,'roi_invalid'):
            run()
        a.observed.assert_not_called()

    def test_state_change_latches(self):
        b,_,good,extra = setup()
        a,cam,run = self.install(b,good,extra)
        def shifted(*args):
            a.tape.steps += 1
            return extra,100
        cam.side_effect = shifted
        with self.assertRaisesRegex(Stop,'changed_state'):
            run()
        a.observed.assert_not_called()

    def test_original_clouds_used_when_clear(self):
        b,_,good,extra = setup()
        a,cam,run = self.install(b,good,extra)
        self.assertEqual(run()[0],roi.bank.scan.measure(good,b)[0])
        self.assertEqual(a.c.occupancy,'free_patch')
        cam.assert_called_once()

    def test_native_chain(self):
        records = read(OUT/'controls.csv')
        self.assertEqual(len(records),29)
        self.assertTrue(all(x['commands']=='0' for x in records))
        self.assertEqual([r['mode'] for r in records if int(r['authorized'])],['empty'])
        self.assertEqual(sum(x['mode']=='late' and x['latch']=='roi_occupied' for x in records),14)


class Ledgers(unittest.TestCase):
    def test_preserved_denominators_and_clocks(self):
        groups = [audit(job) for job in ROI_REPLAY]
        old = [x for rows,_ in groups for x in rows if x['part']=='prior' and x['subset']!='empty']
        self.assertEqual(len(old),910)
        self.assertEqual(sum(int(r['combined']) for r in old),28)
        self.assertTrue(all(r['full']==r['roi']=='0' for r in old))
        self.assertTrue(all(0<x['pixels']<FULL for _,clocks in groups for x in clocks))

    def test_local_cost_control(self):
        rows = read(OUT/'cost.csv')
        self.assertEqual(len(rows),96)
        for seed in range(6089000,6089012,2):
            samples = [x for x in rows if int(x['seed'])==seed]
            for method in ('original','trim','cpu_crop','roi'):
                data = [x for x in samples if x['method']==method]
                self.assertEqual(sorted(int(x['position']) for x in data),[0,1,2,3])
                self.assertTrue(all(x['guard']=='clear' and x['commands']=='0' for x in data))
            self.assertEqual(len({x['points'] for x in samples if x['method']!='original'}),1)

    def test_border_probe(self):
        examined = read(OUT/'border.csv')
        expected = {(x['seed'],x['angle']) for j in ('roia','roib','roic')
                    for x in read(OUT/j/'views.csv')
                    if x['subset']=='empty' and int(x['tile_over_50um'])>0}
        self.assertEqual({(x['seed'],x['angle']) for x in examined},expected)
        self.assertTrue(all(x['commands']=='0' and float(x['roi_error_m'])==0 for x in examined))
        self.assertEqual(sum(int(x['has_background']) for x in examined),2)

    def test_independent_pairs(self):
        self.assertEqual(len(design()),24)
        rows = tasks()
        self.assertEqual(len(rows),24)
        self.assertTrue(all(x['same'] and x['recovered']==x['base_recovered'] for x in rows))
