import unittest
import pandas as pd
import numpy as np
from baseline import features, replay, fire, select


class Baseline(unittest.TestCase):
    def test_future(self):
        t = np.arange(2, 402, 2)
        g = pd.DataFrame(dict(t=t, ART_MBP=70 + t / 60, ART_SBP=110.0, ART_DBP=75.0, HR=60.0, y=0))
        v = features(g, np.array([300]))
        g.loc[g.t > 300, "ART_MBP"] = 20
        g.y = 1
        pd.testing.assert_frame_equal(features(g, np.array([300])), v)
        self.assertEqual(v.shape, (1, 80))
        self.assertAlmostEqual(v.MAP_5m_slope[0], 1)
        self.assertAlmostEqual(v.PP_now[0], 35)

    def test_alarm_boundary(self):
        t = np.array([300, 570, 600, 900, 1200])
        z = (t, np.zeros(5), np.array([600, 600, 720, 990, -1]), [600, 720, 990, 1600], 1)
        counts, _, lead = replay(z, np.ones(5), 1)
        self.assertEqual(counts, (1, 2, 3, 4))
        self.assertEqual(lead, [300, 120, 90, 0])

    def test_gap_reset(self):
        self.assertEqual(list(fire(np.array([0, 30, 60]), np.ones(3), [0, 0, 1], 1)), [0, 2])

    def test_no_positive(self):
        z = (np.array([30]), [0], [-1], [], 1)
        self.assertTrue(np.isinf(select({1: z}, {1: np.array([0.2])})[0]))
