import unittest
import numpy as np
import pandas as pd
from survival_fit import S, R, cuts, times, risk, distribute, dataset, joblib


class Discrete(unittest.TestCase):
    def test_endpoints(self):
        dt = times(np.array([[1, 300, 0, t] for t in [330, 418, 420, 422, 600, -1]]))
        raw = np.zeros((len(dt), 11))
        for k, (l, u) in enumerate(zip(np.r_[0, cuts[:-1]], cuts)):
            at, y = risk(dt, l, u)
            raw[at, k] = y
        h, m, F, p = distribute(raw)
        np.testing.assert_array_equal(p, [0, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(m[:, 3], [0, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(F[:, -1], [1, 1, 1, 1, 1, 0])

    def test_product(self):
        h, m, F, p = distribute(np.full((2, 11), 0.2))
        np.testing.assert_allclose(h[:, 3], 0.36)
        np.testing.assert_allclose(p, 0.8**4 - 0.8**11)
        np.testing.assert_allclose(F[:, -1], 1 - 0.8**11)


@unittest.skipUnless((R / "metrics.csv").exists(), "requires survival evaluation")
class Output(unittest.TestCase):
    def test_model(self):
        names, edges, models = joblib.load(S / "hazard.joblib")
        x, i, c = dataset("tune")
        np.testing.assert_array_equal(names, c)
        np.testing.assert_array_equal(edges, cuts)
        raw = np.load(S / "raw.npy")[-len(i) :]
        pred = np.column_stack([a.predict_proba(x[::103])[:, 1] for a in models])
        np.testing.assert_allclose(pred, raw[::103])
        h, m, F, p = distribute(raw)
        self.assertTrue((np.diff(F, axis=1) >= 0).all())
        self.assertTrue(((p >= 0) & (p <= F[:, -1] + 1e-12)).all())
        np.testing.assert_allclose(np.load(S / "scores.npz")["DT_timely"][-len(i) :], p)

    def test_incidence(self):
        a = pd.read_csv(R / "risk_sets.csv")
        self.assertEqual(a.events.sum(), 21087)
        np.testing.assert_array_equal(a.at_risk.iloc[1:], (a.at_risk - a.events).iloc[:-1])
        self.assertEqual(pd.read_csv(R / "profile.csv").events.sum(), 5353)

    def test_results(self):
        d = pd.read_csv(R / "metrics.csv")
        self.assertEqual(len(d), 52)
        np.testing.assert_allclose(d.early + d.late + d.miss, 579)
        np.testing.assert_allclose(d[d["mode"] == "match_0.5"].FPH, 0.5)
