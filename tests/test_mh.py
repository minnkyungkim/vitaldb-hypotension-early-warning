import unittest
import numpy as np
import pandas as pd
from mh_fit import outcomes, R, M
from mh_eval import blend, match


class Horizons(unittest.TestCase):
    def test_labels(self):
        i = np.array([[1, 300, 0, x] for x in (-1, 418, 420, 422, 600)])
        np.testing.assert_array_equal(outcomes(i), [[0, 0], [1, 1], [1, 1], [0, 1], [0, 1]])

    def test_projection(self):
        np.testing.assert_allclose(blend(np.array([[0.6, 0.4], [0.1, 0.6]]), 0.75), [0.125, 0.525])

    def test_match(self):
        z = np.array([[0.9, 0, 1, 1, 1], [0.9, 1, 2, 0, 0], [0.8, 1, -1, 1, 1], [0.7, 0, 3, 0, 0]])
        curve = z, np.array([1, 2, 3])
        np.testing.assert_allclose(match(curve, 1.5)[0], [1.5, 0.5, 0.5])
        np.testing.assert_allclose(match(curve, 2, np.array([2, 0]))[0], [2, 2, 2])

    @unittest.skipUnless((M / "oof.npz").exists(), "requires model training")
    def test_cv(self):
        from mh_fit import D, O

        idx = np.load(D / "train.npz")["index"]
        m = pd.read_csv(O / "train_cases.csv").set_index("caseid")
        df = pd.DataFrame(
            {
                "patient": m.loc[idx[:, 0], "subjectid"].values,
                "fold": np.load(M / "oof.npz")["fold"],
            }
        )
        self.assertEqual(df.fold.nunique(), 5)
        self.assertEqual(df.groupby("patient").fold.nunique().max(), 1)

    @unittest.skipUnless((R / "metrics.csv").exists(), "requires comparison")
    def test_budget(self):
        d = pd.read_csv(R / "metrics.csv")
        np.testing.assert_allclose(d.early + d.late + d.miss, 579)
        for rate in [0.25, 0.5, 0.75]:
            subset = d[d["mode"] == f"match_{rate}"]
            self.assertEqual(len(subset), 11)
            np.testing.assert_allclose(subset.FPH, rate)
