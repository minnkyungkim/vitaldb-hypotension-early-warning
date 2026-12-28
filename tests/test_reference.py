"""Offline checks using only aggregate statistics distributed with the repository."""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

REF = Path(__file__).resolve().parents[1] / "reference"


class AggregateResults(unittest.TestCase):
    def setUp(self):
        self.table = pd.read_csv(REF / "metrics.csv")
        self.fixed = self.table.query("mode == 'fixed'").set_index("model")

    def test_endpoints(self):
        policy = pd.read_csv(REF / "locked.csv").set_index("model")
        self.assertEqual(len(policy), 27)
        self.assertTrue(policy.index.is_unique)
        pd.testing.assert_series_equal(policy.threshold, self.fixed.threshold)
        self.assertEqual(len(self.table), 54)
        matched = self.table.query("mode == 'matched'")
        self.assertCountEqual(matched.model, policy.index)
        np.testing.assert_allclose(matched.FPH, 0.5)
        np.testing.assert_allclose(self.table.early + self.table.late + self.table.miss, 579)
        np.testing.assert_allclose(self.table.TES, self.table.early / 579)
        np.testing.assert_allclose(self.table.miss_rate, self.table.miss / 579)

    def test_transition(self):
        matrix = pd.read_csv(REF / "transition.csv", index_col=0).rename(
            index={"timely": "early"}, columns={"timely": "early"}
        )
        for key, axis in [("DT_any", 1), ("Adaptive_any", 0)]:
            counts = matrix.sum(axis=axis)
            np.testing.assert_array_equal(counts, self.fixed.loc[key, counts.index])

    def test_paired_estimates(self):
        intervals = pd.read_csv(REF / "intervals.csv")
        table = self.table.set_index(["model", "mode"])
        for row in intervals.itertuples():
            value = table.loc[(row.model, row.mode), row.metric]
            if pd.notna(row.reference):
                value -= table.loc[(row.reference, row.mode), row.metric]
            self.assertAlmostEqual(value, row.estimate)
            self.assertLessEqual(row.low, row.high)
