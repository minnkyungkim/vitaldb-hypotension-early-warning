import unittest
from final_eval import *


@unittest.skipUnless((out / "metrics.csv").exists(), "requires final evaluation")
class FinalTests(unittest.TestCase):
    def test_split(self):
        sp = pd.read_csv("data/splits.csv")
        self.assertEqual(sp.groupby("subjectid").split.nunique().max(), 1)
        cohort = read("expanded/test_cases.csv")
        self.assertEqual(set(sp.query("split=='test'").caseid), set(cohort.caseid))
        self.assertEqual(len(cohort), 557)
        self.assertEqual(cohort[cohort.n == 0].primary.sum(), 0)
        self.assertEqual(cohort[cohort.n > 0].subjectid.nunique(), 492)
        self.assertTrue(set(cohort.caseid).isdisjoint(read("expanded/tune_cases.csv").caseid))

    def test_match(self):
        d = read("final/metrics.csv")
        self.assertEqual(len(d), 54)
        np.testing.assert_allclose(d.early + d.late + d.miss, 579)
        np.testing.assert_allclose(d[d["mode"] == "matched"].FPH, 0.5)

    def test_leads(self):
        d = read("final/leads.csv")
        self.assertEqual(len(d), len(d.drop_duplicates(["caseid", "onset"])))
        for a in read("final/metrics.csv").query("mode=='fixed'").itertuples():
            self.assertEqual((d[a.model] >= 120).sum(), a.early)
            self.assertEqual((d[a.model] == 0).sum(), a.miss)

    def test_replay_independent(self):
        # Verify the primary comparison using a forward scan, without baseline.replay.
        pool = Pool("test")
        keys = read("final/locked.csv").set_index("model").threshold
        scores = np.load(D / "final/scores.npz")
        leads = read("final/leads.csv").set_index(["caseid", "onset"])
        for key in [A, B]:
            s = scores[key]
            fp = 0
            alarms = 0
            for c, j in pool.ix.items():
                next_allowed = {}
                seen = {}
                for (_, t, g, on), x in zip(pool.i[j], s[j]):
                    if x < keys[key] or t < next_allowed.get(g, 0):
                        continue
                    next_allowed[g] = t + 300
                    alarms += 1
                    if on > 0:
                        seen[on] = on - t
                    else:
                        fp += 1
                for on in pool.info[c][3]:
                    self.assertEqual(seen.get(on, 0), leads.at[(c, on), key])
            row = read("final/metrics.csv").query("mode=='fixed' and model==@key").iloc[0]
            self.assertEqual(fp, row.fp)
            self.assertEqual(alarms, row.alarms)
