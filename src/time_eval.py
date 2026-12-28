from mh_eval import Pool, match, blend, select, SEED, M, D
from mh_fit import R as prior
from survival_fit import S, R as surv
from frailty_fit import F, R as reference
from preop_fit import P, R as old_results
from time_fit import T, R, labels
from elapsed import curves, periods
import numpy as np
import pandas as pd


def compare():
    cal, dev = Pool("threshold"), Pool("tune")
    prev = pd.read_csv(old_results / "metrics.csv", float_precision="round_trip").set_index(
        ["model", "mode"]
    )
    p = np.vstack([np.load(M / (k + ".npy")) for k in ["threshold", "tune"]])
    scores = dict(np.load(D / "scores.npz"))
    for a in pd.read_csv(prior / "policy.csv").itertuples():
        scores[a.model] = blend(p, a.weight)
    scores.update(dict(np.load(S / "scores.npz")))
    scores.update(dict(np.load(F / "scores.npz")))
    scores.update(dict(np.load(P / "scores.npz")))
    new = dict(np.load(T / "scores.npz"))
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

    hours, events = periods(dev)
    bands = []
    contrasts = []
    sample = {}
    point = {}
    for key in ["Adaptive_any", "Preop7_any", "TA_any", "TVC_any"]:
        for k, curve in enumerate(curves(dev, scores[key][-len(dev.i) :], hours.sum(0))):
            h = hours[:, k]
            e = events[:, k]
            a, hi, lo, w = match(curve, 0.5 * h.sum())
            pair = np.array([a[1] / e.sum(), 1 - a[2] / e.sum()])
            bands.append([key, labels[k], e.sum(), h.sum(), *pair, a[1], e.sum() - a[2], hi, lo, w])
            if k == 4:
                np.testing.assert_allclose(
                    pair, frame.loc[(key, "match_0.5"), ["TES", "miss_rate"]].to_numpy(float)
                )
            point[key, k] = pair
            b = wt[:, dev.patient]
            bs = np.array([match(curve, u / 2, v)[0] for u, v in zip(b @ h, wt)])
            sample[key, k] = np.c_[bs[:, 1] / (b @ e), 1 - bs[:, 2] / (b @ e)]
    for x, y in [("TA_any", "Preop7_any"), ("TVC_any", "TA_any"), ("TVC_any", "Preop7_any")]:
        for k, label in enumerate(labels):
            for j, metric in enumerate(["TES", "miss_rate"]):
                ci = np.quantile((sample[x, k] - sample[y, k])[:, j], [0.025, 0.975])
                contrasts.append([x, y, label, metric, (point[x, k] - point[y, k])[j], *ci])
    pd.DataFrame(
        bands,
        columns="model minutes events hours TES miss_rate early miss high_cut low_cut low_fraction".split(),
    ).to_csv(R / "bands.csv", index=False)
    pd.DataFrame(
        contrasts, columns="model reference minutes metric difference low high".split()
    ).to_csv(R / "bands_ci.csv", index=False)


if __name__ == "__main__":
    compare()
