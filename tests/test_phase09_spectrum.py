"""Check the frequency estimator and paired, saved Kaggle measurements."""
import json
import unittest

import numpy as np

from research.phase09_spectrum import DESIGN, FPS, OUT, RESULTS, SEEDS, measure, power


class ArmSpectrum(unittest.TestCase):
    def test_bin_normalization(self):
        for n in (299, 300):
            time = np.arange(n)
            x = np.cos(2*np.pi*60*time/n)[:, None] + 4
            hz, p = power(x)
            self.assertAlmostEqual(hz[p.argmax()], FPS*60/n)
            self.assertAlmostEqual(p.sum(), .5)
            self.assertEqual(p[0], 0)
        hz, p = power((-1.)**np.arange(300)[:, None])
        self.assertAlmostEqual(hz[-1], FPS/2)
        self.assertAlmostEqual(p[-1], 1.)

    def test_known_velocity_and_single_contact(self):
        v = np.repeat(np.cos(2*np.pi*6*np.arange(300)/FPS)[:, None], 5, axis=1)
        q = np.vstack((np.zeros(5), np.cumsum(v, axis=0)/FPS))
        hits = np.zeros(len(q), bool)
        hits[60] = True
        row, _ = measure(q, hits)
        self.assertAlmostEqual(row["peak_hz"], 6.)
        self.assertAlmostEqual(row["band_rms"], .5**.5)
        self.assertAlmostEqual(row["high_pct"], 100.)
        self.assertAlmostEqual(row["lag5"], 1.)
        a = np.diff(v, axis=0)*FPS
        self.assertEqual(row["kept"], len(a)-3)
        self.assertAlmostEqual(row["clean_accel"], np.sqrt(np.mean(np.delete(a, [58,59,60], axis=0)**2)))

    def test_matched_measurements(self):
        summary = json.loads((OUT/"spectrum.json").read_text())["summary"]
        for label, (delay, multiplier) in DESIGN.items():
            data = json.loads((RESULTS/f"phase09-delay-mask-v1/mask_{label}.json").read_text())
            settings = data["settings"]
            self.assertEqual((settings.get("delay", 0), settings.get("kv", 1)), (delay, multiplier))
            self.assertTrue(settings["mask_arm_history"])
            self.assertEqual(tuple(e["seed"] for e in data["episodes"]), SEEDS)
            peaks = []
            for episode in data["episodes"]:
                self.assertNotIn("success", episode)
                q = np.array(episode["q_arm_rad"])
                self.assertEqual(q.shape, (301,5))
                row, _ = measure(q)
                self.assertAlmostEqual(row["accel_rms"], episode["arm_accel"])
                peaks.append(row["peak_hz"])
            self.assertEqual(peaks, summary["mask10"][label]["peak_hz"])
