import unittest
from frailty_fit import *


class Frailty(unittest.TestCase):
    def test_no_overlap(self):
        i = np.array([[c, t, 0, -1] for c, t in [(1, 300), (1, 570), (1, 600), (1, 960), (2, 300)]])
        np.testing.assert_array_equal(landmarks(i), [1, 0, 1, 1, 1])

    def test_history(self):
        i = np.array([[1, t, 0, -1] for t in [300, 600, 630, 660, 690]] + [[2, 300, 0, -1]])
        m, w = quadrature(-0.2, 0.6, 41)
        raw = np.full((len(i), len(cuts)), 0.02)
        p, k = posterior(raw, i, m, w)
        np.testing.assert_array_equal(k, [0, 0, 0, 1, 1, 0])
        j = i.copy()
        j[0, 3] = 600
        q, _ = posterior(raw, j, m, w)
        np.testing.assert_allclose(p[k == 0], q[k == 0])
        self.assertLess(p[3] @ m, p[0] @ m)
        self.assertGreater(q[3] @ m, p[3] @ m)
        j[1, 3] = 720
        np.testing.assert_allclose(posterior(raw, j, m, w)[0], q)

    def test_shared_integral(self):
        m, w = quadrature(0, 0.8, 61)
        r = np.full((3, 11), 0.02)
        r[:, 3] = 0.1
        s, t, c = predict(r, m, np.exp(w))
        np.testing.assert_allclose(s, 1 - np.sum(np.exp(w) * (0.98**10 * 0.9) ** m))
        self.assertTrue((np.diff(c, axis=1) >= 0).all())
        self.assertTrue(((t >= 0) & (t <= s)).all())

    def test_null(self):
        r = np.random.default_rng(1).uniform(0, 0.05, (5, 11))
        m, w = quadrature(0, 0, 41)
        s, t, c = predict(r, m, np.exp(w))
        np.testing.assert_allclose(s, 1 - (1 - r).prod(1))
        np.testing.assert_allclose(t, (1 - r[:, :4]).prod(1) - (1 - r).prod(1))

    def test_event_likelihood(self):
        i = np.array([[1, 300, 0, x] for x in [-1, 420, 600]])
        r = np.full((3, 11), 0.01)
        ll = history_ll(*exposure(r, i), np.array([1.0]))
        np.testing.assert_allclose(np.exp(ll[:, 0]), [0.99**11, 0.99**4 * 0.01, 0.99**10 * 0.01])


@unittest.skipUnless((R / "metrics.csv").exists(), "requires fitted frailty")
class Audit(unittest.TestCase):
    def test_crossfit(self):
        a = np.load(F / "oof.npz")
        self.assertTrue(np.isfinite(a["p"]).all())
        self.assertEqual(len(set(a["ids"])), 2004)
        self.assertEqual(len(set(a["fold"])), 5)
        e = a["i"][a["i"][:, 3] > 0][:, [0, 3]]
        self.assertEqual(len(np.unique(e, axis=0)), len(e))

    def test_quadrature(self):
        p = pd.read_csv(R / "parameters.csv")
        np.testing.assert_allclose(
            p.iloc[1:2][["alpha", "sigma"]].values,
            p.iloc[2:][["alpha", "sigma"]].values,
            atol=0.001,
        )

    def test_comparison(self):
        a = pd.read_csv(R / "metrics.csv")
        self.assertEqual(len(a), 76)
        np.testing.assert_allclose(a.early + a.late + a.miss, 579)
        np.testing.assert_allclose(a[a["mode"] == "match_0.5"].FPH, 0.5)
