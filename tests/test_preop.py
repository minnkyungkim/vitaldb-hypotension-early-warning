import unittest
from preop_fit import *


@unittest.skipUnless((R / "metrics.csv").exists(), "requires preop analysis")
class Preop(unittest.TestCase):
    def test_design(self):
        x = design()
        self.assertEqual(len(x), 2072 + 348 + 513)
        self.assertEqual(x.asa_unknown.sum(), 61)
        self.assertTrue((x[["asa2", "asa3plus", "asa_unknown"]].sum(axis=1) <= 1).all())

    def test_gradient(self):
        a = np.load(F / "oof.npz")
        ll = Likelihood(a["p"][:1200], a["i"][:1200], a["ids"][:1200], design(), 21)
        t = np.linspace(-0.3, 0.5, 11)
        h = np.eye(11) * 1e-5
        numerical = [(ll.objective(t + v)[0] - ll.objective(t - v)[0]) / 2e-5 for v in h]
        np.testing.assert_allclose(numerical, ll.objective(t)[1], atol=1e-6)

    def test_base(self):
        a = pd.read_csv(R / "parameters.csv")
        old = pd.read_csv(O.parent / "frailty/parameters.csv").iloc[-1]
        self.assertAlmostEqual(a.iloc[0].sigma, old.sigma, places=6)
        self.assertAlmostEqual(a.iloc[1].variance, a.iloc[3].variance, places=5)
        self.assertEqual(a.iloc[0].windows, a.iloc[1].windows)

    def test_history(self):
        d = pd.read_csv(R / "predictions.csv.gz")
        z = d[d.verified_windows == 0]
        self.assertGreater(len(z), 0)
        np.testing.assert_allclose(z.Static7_any, z.Preop7_any)
        self.assertTrue((np.diff(d.filter(regex="^cdf_").values, axis=1) >= -1e-12).all())
        self.assertTrue((d.Preop7_any >= d.Preop7_timely).all())

    def test_rates(self):
        d = pd.read_csv(R / "metrics.csv")
        self.assertEqual(len(d), 92)
        np.testing.assert_allclose(d.early + d.late + d.miss, 579)
        np.testing.assert_allclose(d[d["mode"] == "match_0.5"].FPH, 0.5)
