import unittest
from time_fit import *


class TimeEffects(unittest.TestCase):
    def test_phase(self):
        i = np.array([[1, t, 0, -1] for t in [1799, 1800, 3599, 3600, 7199, 7200]])
        np.testing.assert_array_equal(band(i), [0, 1, 1, 2, 2, 3])

    @unittest.skipUnless((O / "train_cases.csv").exists(), "requires expanded cohort")
    def test_nesting(self):
        x = design()
        mu = x.mean()
        for vary in (False, True):
            mat = basis(x, mu, vary)
            self.assertEqual(mat.shape[1], 37 if vary else 13)
            for name in x:
                expect = (
                    np.ones(len(mat))
                    if name == "intercept"
                    else (x[name] - mu[name]).loc[mat.index // 4].values
                )
                cols = [c for c in mat if c == name or c.startswith(name + "_")]
                np.testing.assert_allclose(mat[cols].sum(axis=1), expect)

    @unittest.skipUnless((R / "bands.csv").exists(), "requires evaluation")
    def test_results(self):
        d = pd.read_csv(R / "metrics.csv")
        self.assertEqual(len(d), 108)
        np.testing.assert_allclose(d.early + d.late + d.miss, 579)
        np.testing.assert_allclose(d[d["mode"] == "match_0.5"].FPH, 0.5)
        p = pd.read_csv(R / "parameters.csv")
        for model in ["TA", "TVC"]:
            self.assertLess(p[p.model == model].sigma.std(), 0.0001)
            y = pd.read_csv(R / "predictions.csv.gz").filter(regex="^" + model + "_cdf_").values
            self.assertEqual(y.shape, (128722, 10))
            self.assertTrue((np.diff(y, axis=1) >= -1e-10).all())
