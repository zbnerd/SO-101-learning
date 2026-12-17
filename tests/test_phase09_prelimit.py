"""Guard the matched observation boundary without running policy inference."""
import unittest

import numpy as np

from research.phase09_prelimit import aggregate, compare, endpoints, oppose


class Prelimit(unittest.TestCase):
    def test_entry_is_excluded_even_after_overshoot(self):
        lo, hi = -np.ones(5), np.ones(5)
        q = np.zeros((8,5))
        q[2:5,0] = [.1,.2,.4]
        q[4,3] = .99
        q[5,1] = -1.02
        clipped = np.zeros(7, bool)
        self.assertEqual(endpoints(q,lo,hi,clipped), (5,4))
        clipped[2] = True
        self.assertEqual(endpoints(q,lo,hi,clipped), (5,3))
        self.assertEqual(endpoints(q[:4],lo,hi,np.zeros(3,bool)), (4,4))
        paired = compare(q, q*.5, 5)
        self.assertEqual(paired["last_frame"], 4)
        self.assertAlmostEqual(paired["accel_rad_s2_drop_pct"], 50)
        q[5:] = 100
        self.assertEqual(paired, compare(q,q*.5,5))

    def test_pool_counts_differences_within_each_run(self):
        q = (np.arange(9)**2)[:,None] * np.ones((1,5))
        rows = [compare(q, q*.5, stop) for stop in (4,8)]
        metrics = aggregate(rows)
        self.assertEqual(metrics["deg_step"]["samples"], 3+7)
        self.assertEqual(metrics["accel_rad_s2"]["samples"], 2+6)
        self.assertAlmostEqual(metrics["accel_rad_s2"]["masked"], 900)
        with self.assertRaises(ValueError):
            compare(q,q,2)

    def test_applied_target_is_distinct_from_movement(self):
        q = np.zeros((7,5))
        q[4:,0] = [1,2,3]
        raw, applied = q[:-1].copy(), q[:-1].copy()
        raw[3:,0] += 1
        applied[4:,0] -= 1
        counts = oppose(q, raw, raw, applied)
        self.assertEqual(counts["raw_applied_valid"], 2)
        self.assertEqual(counts["raw_applied_opposite"], 2)
        self.assertEqual(counts["raw_movement_opposite"], 0)
