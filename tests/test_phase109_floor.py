"""The floor guard only adds evidence on a missing-depth retry."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
from phase109_floor import (ANGLES,GRID,scan,pose,valid,only_hole,choose)
from phase109_floorscore import OUT,TARGETS,read,design,load_all,candidate_rows


@dataclass
class Prior:
    center: np.ndarray
    outer: np.ndarray
    inner: np.ndarray
    name: str = 'round_bin'
    floor: float = .005
    height: float = .05
    yaw: float = 0.
    coverage: float = 1.


def scene():
    b = Prior(np.zeros(2),np.full(2,.210),np.full(2,.202))
    a = np.arange(160)*2*np.pi/160
    rim = np.c_[.103*np.cos(a),.103*np.sin(a),np.full(160,b.height)]
    floor = np.c_[GRID,np.full(289,b.floor)]
    # All floor points except the central return. Four nearest points at 5 mm.
    clouds = [rim,*np.array_split(np.delete(floor,144,axis=0),4)]
    info,estimate = scan.measure(clouds,b)
    assert estimate is None and only_hole(info,b)
    return b,clouds,info,[np.empty((0,3)) for _ in ANGLES]


class Geometry(unittest.TestCase):
    def test_camera_calibration(self):
        for sign in (-1,1):
            for angle in ANGLES:
                origin,R = pose(angle,sign)
                np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(R),1.)
                aim = origin - R[:,2]*np.hypot(.43,.50)
                np.testing.assert_allclose(aim,[.14,sign*.17,0],atol=1e-12)

    def test_exact_distance_rule(self):
        b,_,info,_ = scene()
        self.assertTrue(valid(info,b))
        self.assertFalse(only_hole(dict(info,hole_mm=4.5),b))
        self.assertTrue(only_hole(dict(info,hole_mm=4.500001),b))
        for key,x in (('raised',2),('coverage',.92999),('delta_mm',4.01),
                      ('ox',.21601),('floor',np.nan)):
            self.assertFalse(only_hole(dict(info,**{key:x}),b))

    def test_fixed_grid_cannot_be_bypassed(self):
        b,clouds,ref,extra = scene()
        # Re-fitting the rim can move the centre away from a missing return.
        rim = clouds[0].copy()
        rim[:,0] += .002
        extra[0] = rim
        name,out,rows,status = choose(clouds,b,ref,extra)
        self.assertLess(rows[1]['hole_mm'],4.5)
        self.assertGreater(rows[1]['locked_mm'],4.5)
        self.assertEqual(rows[1]['eligible'],0)
        self.assertIsNone(name)
        self.assertIs(out,clouds)
        self.assertEqual(status,'unresolved')

    def test_additive_not_replacement(self):
        b,clouds,ref,extra = scene()
        extra[0] = np.array([[.00453,0.,b.floor]])
        extra[1] = np.array([[.0044,0.,b.floor]])
        extra[2] = np.array([[0.,0.,b.floor]])
        name,out,rows,status = choose(clouds,b,ref,extra)
        self.assertEqual(name,str(ANGLES[1]))
        self.assertTrue(all(x is y for x,y in zip(clouds,out)))
        self.assertEqual(status,'clear')
        self.assertEqual(rows[1]['eligible'],0)
        self.assertEqual(rows[2]['eligible'],1)
        self.assertIsNotNone(scan.measure(out,b)[1])

    def test_another_camera_can_veto(self):
        b,clouds,ref,extra = scene()
        extra[0] = np.array([[0.,0.,b.floor]])
        # Each individual camera sees at most one raised point. Together two.
        extra[-1] = np.array([[.008,.01,.018]])
        extra[-2] = np.array([[.008,.012,.018]])
        name,out,rows,status = choose(clouds,b,ref,extra)
        self.assertEqual(rows[1]['eligible'],1)
        self.assertEqual(rows[-1]['raised_locked'],2)
        self.assertEqual(status,'conflict')
        self.assertIsNone(name)
        self.assertIs(out,clouds)

    def test_stationary_controls(self):
        rows = read(OUT/'controls.csv')
        self.assertEqual(len(rows),18)
        self.assertEqual(Counter(x['case'] for x in rows),
            {k:3 for k in ('empty','occupied','shifted','absent','unseen','blind')})
        for row in rows:
            self.assertEqual(row['free']=='1',row['case']=='empty')
            self.assertEqual(row['commands'],'0')
            if row['case']=='occupied':
                self.assertEqual(row['status'],'conflict')


class Paired(unittest.TestCase):
    def test_scene_allocation(self):
        self.assertEqual(Counter(design().values()),dict(success=18,focus=2,other_floor=1,
                        other_stop=18,random=12,positive=12))

    def test_verified_receipts_and_safety(self):
        data = load_all()
        pairs = read(OUT/'paired.csv')
        self.assertEqual(len(pairs),63)
        self.assertEqual(design(),{x['seed']:x['group'] for x in pairs})
        views = read(OUT/'cameras.csv')
        for r in pairs:
            seed = r['seed']
            base = data[r['source']][seed][0]
            trial,trace,_ = data[r['job']][seed]
            self.assertEqual(base['initial'],trial['initial'])
            self.assertEqual(base['preclose'],trial['preclose'])
            self.assertEqual(r['before_recovered'],base['recovered'])
            self.assertEqual(r['recovered'],trial['recovered'])
            if base['recovered']=='1':
                self.assertEqual(trial['sha256'],base['sha256'])
                self.assertEqual(trial['recovered'],'1')
            checks = list(candidate_rows(seed,trace,base,trial))
            stored = [x for x in views if x['seed']==seed]
            self.assertEqual(len(checks),len(stored))
            for a,b in zip(checks,stored):
                self.assertTrue(all(str(v)==b[k] for k,v in a.items()))
            if seed in TARGETS:
                self.assertEqual(base['reason'],'no_free_patch')
                self.assertEqual(r['requested'],'1')
            if trial['recovered']=='1':
                self.assertTrue(all(trial[k]=='1' for k in ('verified','seated60','home15','strict')))
                self.assertEqual(trial['stop'],'COMPLETE')
            self.assertTrue(all(trial[k]=='0' for k in ('unexpected','collision','drop')))

    def test_no_command_on_missing_depth_or_geometry_conflict(self):
        for row in read(OUT/'paired.csv'):
            if row['requested']=='1':
                self.assertEqual(row['baseline'],'no_free_patch')
                self.assertEqual(row['before_transfer'],'1')
                if row['activated']=='0':
                    self.assertEqual(row['lower'],'0')
                    self.assertEqual(row['opened'],'0')
            else:
                self.assertEqual(row['same_trajectory'],'1')
            if row['activated']=='1':
                self.assertLessEqual(max(float(row[k]) for k in ('fixed_mm','measured_mm')),4.5)

    def test_oblique_field_of_view(self):
        rows = read(OUT/'fov.csv')
        for seed,expected in zip(TARGETS,([26,0,289,289],[0,0,289,289])):
            state = [x for x in rows if x['seed']==seed]
            self.assertEqual(len(state),12)
            self.assertEqual([int(r['frame']) for r in state[:4]],expected)
            chosen, = [x for x in state if x['camera']=='90']
            self.assertEqual(chosen['missed'],chosen['missed_rim_clear'])
