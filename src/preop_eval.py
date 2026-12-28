from mh_eval import Pool, match, blend, select, SEED, M, D
from mh_fit import R as prior
from survival_fit import S, R as surv
from frailty_fit import F, R as reference
from preop_fit import P, R
import numpy as np
import pandas as pd


def compare():
    cal, dev = Pool("threshold"), Pool("tune")
    prev = pd.read_csv(reference / "metrics.csv", float_precision="round_trip").set_index(
        ["model", "mode"]
    )
    p = np.vstack([np.load(M / (k + ".npy")) for k in ["threshold", "tune"]])
    scores = dict(np.load(D / "scores.npz"))
    for a in pd.read_csv(prior / "policy.csv").itertuples():
        scores[a.model] = blend(p, a.weight)
    scores.update(dict(np.load(S / "scores.npz")))
    scores.update(dict(np.load(F / "scores.npz")))
    new = dict(np.load(P / "scores.npz"))
    scores.update(new)
    policies = []
    rng = np.random.default_rng(SEED)
    n = dev.patient.max() + 1
    wt = rng.multinomial(n, np.ones(n) / n, 2000)
    hours = wt @ np.bincount(dev.patient, weights=dev.meta.sec) / 3600
    events = wt @ np.bincount(dev.patient, weights=dev.meta.primary)
    rows = []
    ci = []
    boot = {}

    def record(key, mode, a, t1, t2, mix):
        fp, hits, det = a
        rows.append(
            [
                key,
                mode,
                fp / dev.h,
                fp,
                hits,
                det - hits,
                dev.n - det,
                hits / dev.n,
                1 - det / dev.n,
                t1,
                t2,
                mix,
            ]
        )

    for key, s in scores.items():
        sc = s[: len(cal.i)]
        sv = s[len(cal.i) :]
        if key in new:
            th, f, h = select(cal.info, cal.split(sc))
            policies.append([key, th, f, h])
        else:
            th = prev.loc[(key, "fixed"), "low_cut"]
        counts = dev.counts(sv, th)
        if key in prev.index.levels[0]:
            np.testing.assert_array_equal(
                counts.sum(0),
                prev.loc[(key, "fixed"), ["fp", "early"]].tolist()
                + [dev.n - prev.loc[(key, "fixed"), "miss"]],
            )
        record(key, "fixed", counts.sum(0), th, th, 1)
        grouped = np.zeros((n, 3))
        np.add.at(grouped, dev.patient, counts)
        fixed = wt @ grouped
        boot[key, "fixed"] = np.c_[fixed[:, 1] / events, 1 - fixed[:, 2] / events]
        curve = dev.curve(sv, 0.95 * dev.h)
        for rate in [0.25, 0.5, 0.75]:
            a, t1, t2, mix = match(curve, rate * dev.h)
            check = (1 - mix) * dev.counts(sv, t1).sum(0) + mix * dev.counts(sv, t2).sum(0)
            np.testing.assert_allclose(a, check)
            record(key, f"match_{rate}", a, t1, t2, mix)
        sim = np.array([match(curve, b * 0.5, u)[0] for b, u in zip(hours, wt)])
        boot[key, "match_0.5"] = np.c_[sim[:, 1] / events, 1 - sim[:, 2] / events]

    pd.DataFrame(policies, columns=["model", "cut", "selection_fph", "selection_hits"]).to_csv(
        R / "policy.csv", index=False
    )
    res = pd.DataFrame(
        rows,
        columns="model mode FPH fp early late miss TES miss_rate high_cut low_cut low_fraction".split(),
    )
    old = res[res.model.isin(prev.index.levels[0])].set_index(["model", "mode"])
    pd.testing.assert_frame_equal(old.sort_index(), prev.sort_index(), check_exact=False, atol=1e-9)
    res.to_csv(R / "metrics.csv", index=False)
    frame = res.set_index(["model", "mode"])
    for model in new:
        for (key, mode), v in boot.items():
            if key == model:
                continue
            for j, col in enumerate(["TES", "miss_rate"]):
                diff = frame.loc[(model, mode), col] - frame.loc[(key, mode), col]
                lo, hi = np.quantile(boot[model, mode][:, j] - v[:, j], [0.025, 0.975])
                ci.append([model, key, mode, col, diff, lo, hi])
    pd.DataFrame(ci, columns="model reference mode metric difference low high".split()).to_csv(
        R / "paired_ci.csv", index=False
    )


def transitions():
    from mh_eval import Pool, replay
    from frailty_fit import S, F

    dev = Pool("tune")
    m = pd.read_csv(R / "metrics.csv", float_precision="round_trip")
    m = m[m["mode"] == "match_0.5"].set_index("model")
    data = {}
    for name, folder in [("Adaptive_any", F), ("Preop7_any", P)]:
        s = np.load(folder / "scores.npz")[name][-len(dev.i) :]
        for cut in ["high_cut", "low_cut"]:
            lead = {}
            for c, j in dev.ix.items():
                _, _, v = replay(dev.info[c], s[j], m.at[name, cut])
                lead.update({(c, t): x for t, x in zip(dev.info[c][3], v)})
            data[name + "_" + cut] = pd.Series(lead)
    df = pd.DataFrame(data)
    df.index.names = ["caseid", "onset"]
    df.to_csv(R / "leads.csv")
    classify = lambda x: np.select([x >= 120, x > 0], ["timely", "late"], "miss")

    tab = pd.crosstab(
        classify(df.Adaptive_any_low_cut),
        classify(df.Preop7_any_low_cut),
        rownames=["Adaptive_any"],
        colnames=["Preop7_any"],
    )
    for key in ["Adaptive_any", "Preop7_any"]:
        np.testing.assert_array_equal(
            classify(df[key + "_low_cut"]), classify(df[key + "_high_cut"])
        )
    tab.to_csv(R / "transitions.csv")


if __name__ == "__main__":
    compare()
    transitions()
