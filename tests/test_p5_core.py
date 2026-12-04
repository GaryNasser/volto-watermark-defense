import unittest

import numpy as np

from improvement.p5_core import (
    calibration_indices,
    split_protected_ids,
    window_max_corr,
)


def zero_lag_corr(seg, pat):
    seg = np.asarray(seg, dtype=np.float64)
    pat = np.asarray(pat, dtype=np.float64)
    seg = seg - seg.mean()
    pat = pat - pat.mean()
    den = np.linalg.norm(seg) * np.linalg.norm(pat)
    return float(seg @ pat / den) if den > 1e-12 else 0.0


class P5CoreTest(unittest.TestCase):
    def test_shift_invariance(self):
        rng = np.random.RandomState(0)
        tlen = 1600
        pat = rng.randn(tlen)
        base = 0.1 * rng.randn(4000)
        pos = 1200

        for shift in (0, 16, 160, 800):
            wav = base.copy()
            wav[pos + shift:pos + shift + tlen] += pat
            slide = window_max_corr(wav, pos, pat, tlen, max_shift=800)
            self.assertGreater(slide, 0.9)
            if shift:
                zero = zero_lag_corr(wav[pos:pos + tlen], pat)
                self.assertLess(zero, 0.2)

    def test_scale_invariance(self):
        rng = np.random.RandomState(1)
        tlen = 512
        pat = rng.randn(tlen)
        wav = rng.randn(1600)
        wav[400:400 + tlen] += 2.0 * pat
        a = window_max_corr(wav, 400, pat, tlen, max_shift=64)
        b = window_max_corr(3.0 * wav, 400, 5.0 * pat, tlen, max_shift=64)
        self.assertAlmostEqual(a, b, places=6)

    def test_split_protected_ids(self):
        ids = [f"u{i}" for i in range(20)]
        enroll, defense, attack = split_protected_ids(ids)
        self.assertEqual(enroll, ids[0])
        self.assertEqual(len(defense), 10)
        self.assertEqual(len(attack), 9)
        self.assertEqual(len({enroll, *defense, *attack}), 20)
        self.assertFalse(set(defense) & set(attack))

    def test_split_too_few_samples(self):
        with self.assertRaises(ValueError):
            split_protected_ids([f"u{i}" for i in range(19)])

    def test_calibration_indices(self):
        calib, test = calibration_indices(100)
        self.assertEqual(len(calib), 50)
        self.assertEqual(len(test), 50)
        self.assertFalse(set(calib) & set(test))
        self.assertEqual(set(calib) | set(test), set(range(100)))


if __name__ == "__main__":
    unittest.main()
