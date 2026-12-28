"""Offline checks for the exploratory extension. No protected records required."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference/exploratory"
sys.path.insert(0, str(ROOT))
from exploratory.discounted import update
from frailty_fit import cuts, posterior, predict, quadrature


class DecayTests(unittest.TestCase):
    def setUp(self):
        times = [300, 630, 660, 960]
        idx = np.array([[case, t, 0, -1] for case in [1, 2] for t in times])
        self.pool = SimpleNamespace(i=idx, ix={1: np.arange(4), 2: np.arange(4, 8)})
        self.raw = np.full((8, len(cuts)), 0.015)
        self.m, self.w = quadrature(-0.4, 0.65, 81)

    def test_verification_time_and_decay(self):
        scores, weights = update(self.pool, self.raw, 5, self.m, self.w)
        np.testing.assert_allclose(weights, [0, 0, 1, 0.5] * 2)
        self.assertLess(scores[2], scores[3])
        self.assertLess(scores[3], scores[0])
        self.assertEqual(scores[4], scores[0])

    def test_no_future_label_access(self):
        baseline = update(self.pool, self.raw, 30, self.m, self.w)[0]
        self.pool.i[0, 3] = 450
        changed = update(self.pool, self.raw, 30, self.m, self.w)[0]
        np.testing.assert_array_equal(changed[:2], baseline[:2])
        self.assertGreater(changed[2], baseline[2])
        np.testing.assert_array_equal(changed[4:], baseline[4:])

    def test_infinite_half_life(self):
        original = posterior(self.raw, self.pool.i, self.m, self.w)[0]
        np.testing.assert_allclose(
            update(self.pool, self.raw, np.inf, self.m, self.w)[0],
            predict(self.raw, self.m, original)[0],
            atol=1e-12,
        )
        with self.assertRaises(ValueError):
            update(self.pool, self.raw, 0, self.m, self.w)


class ExploratoryTables(unittest.TestCase):
    def test_audit(self):
        a = pd.read_csv(REF / "audit/summary.csv", index_col=0).value
        self.assertEqual(a.below + a.suppressed, 90)
        self.assertEqual(a.decreased + a.unchanged + a.increased, a.below)
        self.assertEqual(pd.read_csv(REF / "audit/groups.csv").n.sum(), 85)

    def test_selection_and_intervals(self):
        dev = (
            pd.read_csv(REF / "discounted/development.csv").query("mode=='0.5'").set_index("model")
        )
        ok = dev.drop("Adaptive_any").loc[lambda d: d.miss <= dev.loc["Adaptive_any", "miss"]]
        chosen = ok.sort_values(["timely", "miss"], ascending=[False, True]).index[0]
        self.assertEqual(chosen, "DAF_30")
        test = pd.read_csv(REF / "discounted/replay.csv").query("mode=='0.5'").set_index("model")
        np.testing.assert_allclose(test.fph, 0.5)
        for r in pd.read_csv(REF / "discounted/paired.csv").itertuples():
            self.assertEqual(r.model, chosen)
            self.assertAlmostEqual(
                test.at[chosen, r.metric] - test.at[r.reference, r.metric], r.delta
            )
            self.assertLessEqual(r.low, r.high)

    def test_replay_switches(self):
        table = pd.read_csv(REF / "discounted/replay.csv").query("mode=='fixed'").set_index("model")
        for r in pd.read_csv(REF / "discounted/switches.csv").itertuples():
            self.assertAlmostEqual(
                (table.at["Adaptive_any", "miss"] - table.at[r.model, "miss"]) * 579,
                r.gained579 - r.lost579,
            )
            self.assertTrue(0 <= r.timely85 <= r.detected85 <= r.crossed85 <= 85)
