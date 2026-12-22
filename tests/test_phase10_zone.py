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
