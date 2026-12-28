import unittest
from elapsed import *


class Boundaries(unittest.TestCase):
    def test_across(self):
        info = (np.array([1650, 1800]), np.array([0, 0]), np.array([1800, -1]), [1800], 1.0)
        a = counts(info, np.array([1, 1]), 0.5)
        np.testing.assert_array_equal(a[1], [0, 1, 1])
        np.testing.assert_array_equal(a[-1], [0, 1, 1])

    def test_edge_false(self):
        info = (np.array([1800]), np.array([0]), np.array([-1]), [], 1.0)
        np.testing.assert_array_equal(counts(info, np.ones(1), 0.5)[1], [1, 0, 0])


@unittest.skipUnless((R / "common/metrics.csv").exists(), "run elapsed.py")
class Results(unittest.TestCase):
    def test_exposure(self):
        d = np.load(R / "exposure.npz")
        np.testing.assert_array_equal(d["events"].sum(0), [99, 76, 133, 271, 579])
        np.testing.assert_allclose(d["hours"][:, :4].sum(1), d["hours"][:, 4])
        self.assertEqual((d["hours"][:, :4] > 0).all(1).sum(), 301)

    def test_matching(self):
        for root in [R, R / "common"]:
            d = pd.read_csv(root / "metrics.csv")
            self.assertEqual(len(d), 50)
            np.testing.assert_allclose(d.early + d.late + d.miss, d.events)
            for mode in ["0.25", "0.5", "0.75"]:
                np.testing.assert_allclose(d.loc[d["mode"] == mode, "fph"], float(mode))

    def test_pages(self):
        html = (R / "comparison.html").read_text()
        self.assertEqual(html.count("data-view="), 10)
        self.assertEqual(html.count("class=plot"), 20)
