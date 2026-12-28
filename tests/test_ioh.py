import unittest
import numpy as np
from analyze import detect, align, labels

H = [80]
L = [64]
G = [np.nan]


def count(x):
    return len(detect(x)[0])


class Detector(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(count(H + [65] * 50), 0)
        self.assertEqual(count(H + L * 29), 0)
        e = detect(H + L * 30)[0][0]
        self.assertEqual((e["onset"], e["confirmed"], e["low_seconds"]), (4, 62, 60))
        self.assertTrue(e["censored"])

    def test_merge(self):
        e = detect(H + L * 30 + H * 29 + L * 30 + H * 30)[0]
        self.assertEqual(len(e), 1)
        self.assertEqual((e[0]["low_seconds"], e[0]["span_seconds"]), (120, 178))
        self.assertFalse(e[0]["censored"])

    def test_separate(self):
        self.assertEqual(count(H + L * 30 + [65] * 30 + L * 30), 2)

    def test_left(self):
        self.assertEqual(count(L * 60 + H * 30 + L * 30), 1)

    def test_gap(self):
        self.assertEqual(count(H + L * 20 + G + L * 25), 0)
        e = detect(H + L * 35 + G + L * 40 + H * 30 + L * 40)[0]
        self.assertEqual(len(e), 2)
        self.assertTrue(e[0]["censored"])

    def test_alignment(self):
        z, q = align([0, 1, 2, 2, 9, 14], [88, 80, 77, 90, 0, 60], 0, 14, 20, 200)
        np.testing.assert_equal(z, [90, 90, 90, np.nan, np.nan, np.nan, 60])
        self.assertEqual(q["duplicates"], 1)

    def test_no_future(self):
        x = align([2, 5], [80, 90], 0, 8, 20, 200)[0]
        y = align([2, 5], [80, 40], 0, 8, 20, 200)[0]
        np.testing.assert_equal(x[:2], y[:2])

    def test_horizon(self):
        e, g, b = detect(H * 299 + L * 30 + H * 180)
        self.assertTrue(e[0]["primary"])
        self.assertEqual(labels(e, g, b)[0], (300, 1, 600))
        self.assertFalse(any(t == 600 for t, _, _ in labels(e, g, b)))
        self.assertEqual(labels(*detect(H * 300 + L * 30 + H * 180))[0], (300, 0, None))

    def test_none(self):
        self.assertEqual(labels(*detect(G * 400)), [])
        self.assertTrue(all(not y for t, y, _ in labels(*detect(H * 600))))

    def test_causal_recovery(self):
        _, _, b = detect(H + L * 30 + H * 30)
        self.assertTrue(b[-2])
        self.assertFalse(b[-1])
