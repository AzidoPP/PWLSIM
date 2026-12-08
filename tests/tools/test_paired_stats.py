"""Pairing and detection-limit checks independent of machine load."""
import unittest

from tools.paired_stats import inference


class PairedStatsTest(unittest.TestCase):
    def test_constant_gain_with_unbalanced_trial_cost(self):
        pairs = [(float(k*k), .97*k*k) for k in range(1, 11)]
        r = inference(pairs)
        for k in ("median_gain_pct", "lo_pct", "hi_pct"):
            self.assertAlmostEqual(r[k], 3.)
        self.assertAlmostEqual(r["mde_pct"], 0., places=12)
        self.assertEqual(r["critical_positive"], 9)
        self.assertAlmostEqual(r["confidence"], .978515625)

    def test_noise_and_zero_time(self):
        ratios = [.8,.9,.95,.98,1.,1.,1.02,1.05,1.10,1.20]
        r = inference([(k, 1.) for k in ratios])
        self.assertLess(r["lo_pct"], 0.)
        self.assertGreater(r["hi_pct"], 0.)
        self.assertAlmostEqual(r["mde_pct"], 20.)
        self.assertNotEqual(inference([(0., 0.)]*10)["status"], "ok")
        with self.assertRaises(ValueError):
            inference([(1.,1.)]*5)


if __name__ == "__main__":
    unittest.main()
