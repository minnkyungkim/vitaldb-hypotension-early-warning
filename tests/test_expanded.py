import unittest
import joblib
from train_expanded import D, O, np, pd, target, dataset


class Timing(unittest.TestCase):
    def test_bounds(self):
        idx = np.array([[1, 300, 0, a] for a in (-1, 302, 418, 420, 600)])
        np.testing.assert_array_equal(target(idx), [0, 1, 1, 2, 2])
        with self.assertRaises(AssertionError):
            target(np.array([[1, 300, 0, 602]]))


@unittest.skipUnless(
    (D / "scores.npz").exists() and (O / "metrics.csv").exists(), "run expanded models first"
)
class Validation(unittest.TestCase):
    def test_cohort(self):
        sp = pd.read_csv("data/splits.csv")
        self.assertEqual(sp.groupby("subjectid").split.nunique().max(), 1)
        for k, n in [("train", 2191), ("threshold", 368), ("tune", 538)]:
            c = pd.read_csv(O / (k + "_cases.csv"))
            self.assertEqual(len(c), n)
            self.assertEqual(set(c.caseid), set(sp[sp.split == k].caseid))

    def test_scores(self):
        X, i, cols = dataset("tune")
        with np.load(D / "scores.npz") as scores:
            for name in scores.files:
                self.assertTrue(np.isfinite(scores[name]).all())
                if name == "MAP":
                    continue
                names, model = joblib.load(D / (name + ".joblib"))
                np.testing.assert_array_equal(cols[: len(names)], names)
                pred = model.predict_proba(X[::101, : len(names)])[:, -1]
                np.testing.assert_allclose(pred, scores[name][-len(i) :: 101], atol=1e-6)

    def test_outcomes(self):
        e = pd.read_csv(O / "event_leads.csv")
        m = pd.read_csv(O / "metrics.csv")
        self.assertEqual(len(e), 579)
        for r in m.itertuples():
            self.assertTrue(e[r.model].between(0, 300).all())
            self.assertEqual((e[r.model] >= 120).sum(), r.early)
            self.assertEqual((e[r.model] > 0).sum(), r.detected)
            self.assertLessEqual(r.selection_fph, 0.5)

    @unittest.skipUnless(
        (O.parent / "baseline/features.csv.gz").exists(), "requires pilot features"
    )
    def test_pilot(self):
        X, i, cols = dataset("train")
        p = pd.read_csv(O.parent / "baseline/features.csv.gz").sort_values(["caseid", "t"])
        mask = np.isin(i[:, 0], p.caseid)
        order = np.lexsort((i[mask, 1], i[mask, 0]))
        np.testing.assert_array_equal(i[mask, :2][order], p[["caseid", "t"]].values)
        np.testing.assert_allclose(
            X[mask][order], p[cols].values, rtol=1e-5, atol=1e-5, equal_nan=True
        )
