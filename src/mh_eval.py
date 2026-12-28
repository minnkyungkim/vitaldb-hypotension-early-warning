"""First crossing of a common false alarm rate, with randomized interpolation for tied scores."""

import numpy as np
import pandas as pd
from mh_fit import D, O, M, R
from eval_expanded import prepare_info, select, replay, SEED


def blend(p, w):
    # Midpoint projection onto p2 <= p5 in the rare crossing region.
    a, b = p.astype(float).T
    fix = np.maximum(a - b, 0) / 2
    return (b + fix) - w * (a - fix)


class Pool:
    def __init__(self, k):
        self.i = np.load(D / (k + ".npz"))["index"]
        self.info, self.ix, meta = prepare_info(k, self.i)
        self.meta = meta.loc[list(self.ix)]
        self.n = int(self.meta.primary.sum())
        self.h = self.meta.sec.sum() / 3600
        _, self.patient = np.unique(self.meta.subjectid, return_inverse=True)
        self.pid = np.empty(len(self.i), int)
        for j, ii in enumerate(self.ix.values()):
            self.pid[ii] = j

    def split(self, s):
        return {c: s[j] for c, j in self.ix.items()}

    def counts(self, s, th):
        return np.array([replay(self.info[c], s[j], th)[0][:3] for c, j in self.ix.items()])

    def curve(self, s, limit):
        # One case changes per added decision tick. Collapse equal scores before matching.
        assert np.isfinite(s).all()
        scores = list(self.split(s).values())
        info = list(self.info.values())
        totals = np.zeros((len(info), 3), int)
        fp = 0
        changes = []
        last = np.full(len(info), np.inf)
        for pos in np.argsort(-s, kind="stable"):
            j = self.pid[pos]
            th = float(s[pos])
            if fp >= limit and th != changes[-1][0]:
                break
            if th == last[j]:
                continue
            last[j] = th
            cnt = np.array(replay(info[j], scores[j], th)[0][:3])
            delta = cnt - totals[j]
            if delta.any():
                fp += delta[0]
                totals[j] = cnt
                changes.append((th, self.patient[j], *delta))
        z = np.array(changes)
        end = np.flatnonzero(np.r_[z[1:, 0] != z[:-1, 0], True])
        return z, end


def match(curve, budget, weights=None):
    z, end = curve
    d = z[:, 2:]
    if weights is not None:
        d = d * weights[z[:, 1].astype(int), None]
    a = np.vstack(([0, 0, 0], d.cumsum(0)[end]))
    idx = np.flatnonzero(a[:, 0] >= budget)
    if not len(idx):
        raise ValueError("increase curve limit")
    j = idx[0]
    alpha = (budget - a[j - 1, 0]) / (a[j, 0] - a[j - 1, 0])
    th = np.r_[np.inf, z[end, 0]]
    return a[j - 1] + alpha * (a[j] - a[j - 1]), th[j - 1], th[j], alpha


def choose():
    tr = Pool("train")
    raw = np.load(M / "oof.npz")
    p = raw["p"]
    assert (
        pd.DataFrame(dict(id=tr.i[:, 0], fold=raw["fold"])).groupby("id").fold.nunique().max() == 1
    )
    rows = []
    for w in [0.25, 0.5, 0.75]:
        a = match(tr.curve(blend(p, w), 0.51 * tr.h), 0.5 * tr.h)[0]
        rows.append((w, *a, a[1] / tr.n, 1 - a[2] / tr.n))
        print(rows[-1], flush=True)
    tab = pd.DataFrame(rows, columns="weight fp early detected TES miss_rate".split())
    tab.to_csv(R / "weights.csv", index=False)
    return tab.sort_values(["TES", "detected"], ascending=False).iloc[0].weight


def compare():
    table = pd.read_csv(R / "weights.csv")
    w = table.sort_values(["TES", "detected"], ascending=False).iloc[0].weight
    cal, dev = Pool("threshold"), Pool("tune")
    p = np.vstack([np.load(M / (k + ".npy")) for k in ["threshold", "tune"]])
    print("weight", w, "crossings", sum(p[:, 0] > p[:, 1]), flush=True)
    prev = pd.read_csv(O / "metrics.csv", index_col="model")
    scores = dict(np.load(D / "scores.npz"))
    scores["Multi"] = blend(p, w)
    scores["Multi025"] = blend(p, 0.25)
    policies = []
    rng = np.random.default_rng(SEED)
    n = dev.patient.max() + 1
    wt = rng.multinomial(n, np.ones(n) / n, 2000)
    hours = wt @ np.bincount(dev.patient, weights=dev.meta.sec) / 3600
    events = wt @ np.bincount(dev.patient, weights=dev.meta.primary)
    rows = []
    ci = []
    boot = {}
    pred = pd.DataFrame(dev.i, columns=["caseid", "t", "segment", "onset"])
    pred[["P2", "P5"]] = p[len(cal.i) :]
    pred["score"] = scores["Multi"][len(cal.i) :]
    pred.to_csv(R / "predictions.csv.gz", index=False)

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
        if key.startswith("Multi"):
            th, f, h = select(cal.info, cal.split(sc))
            policies.append([key, w if key == "Multi" else 0.25, th, f, h])
        else:
            th = prev.at[key, "threshold"]
        counts = dev.counts(sv, th)
        if key in prev.index:
            np.testing.assert_array_equal(
                counts.sum(0), prev.loc[key, ["fp", "early", "detected"]].values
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
        print(key, rows[-4][2:9], rows[-2][2:9], flush=True)
    pd.DataFrame(
        policies, columns=["model", "weight", "cut", "selection_fph", "selection_hits"]
    ).to_csv(R / "policy.csv", index=False)
    res = pd.DataFrame(
        rows,
        columns="model mode FPH fp early late miss TES miss_rate high_cut low_cut low_fraction".split(),
    )
    res.to_csv(R / "metrics.csv", index=False)
    frame = res.set_index(["model", "mode"])
    for model in ["Multi", "Multi025"]:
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


if __name__ == "__main__":
    choose()
    compare()
