"""Landmark-time, piecewise fixed effects with one shared patient intercept."""

import numpy as np
import pandas as pd
from scipy.stats import chi2
from preop_fit import F, O, D, S, design, Likelihood, posterior, predict, quadrature, times
from elapsed import edges, labels

R = O.parent / "time_effects"
T = F.parent / "time_effects"


def band(i):
    return np.searchsorted(edges[1:-1], i[:, 1], side="right")


def basis(x, mu, vary):
    z = x - mu
    z["intercept"] = 1.0
    blocks = []
    for k in range(4):
        w = z.copy()
        w.index = 4 * w.index + k
        for col in z.columns:
            if col == "intercept" or (vary and col != "asa_unknown"):
                w[col + "_" + str(k)] = w.pop(col)
        blocks.append(w)
    return pd.concat(blocks).fillna(0.0)


def run():
    R.mkdir(exist_ok=True)
    T.mkdir(exist_ok=True)
    a = np.load(F / "oof.npz")
    i, ids, raw = a["i"], a["ids"], a["p"]
    x = design()
    assert np.isfinite(raw).all() and (a["fold"] >= 0).all()
    mu = x.loc[np.unique(i[:, 0])].mean()
    mu.to_csv(R / "centers.csv")
    grouped = i.copy()
    grouped[:, 0] = 4 * i[:, 0] + band(i)
    v = np.load(D / "threshold.npz")["index"]
    z = np.load(D / "tune.npz")["index"]
    idx = np.vstack([v, z])
    dev = slice(len(v), None)
    h = np.load(S / "raw.npy").astype(float)
    pred = pd.DataFrame(z, columns=["caseid", "t", "segment", "next_onset"])
    scores = {}
    params = []
    tests = []
    effects = []
    profile = []
    for key in ["TA", "TVC"]:
        B = basis(x, mu, key == "TVC")
        names = list(B.columns) + ["sigma"]
        for n in [41, 81]:
            ll = Likelihood(raw, grouped, ids, B, n)
            t, inf, nll = ll.fit()
            print(key, n, nll, t[-1], flush=True)
            params.append([key, n, len(t), nll, t[-1], t[-1] ** 2])
        cov = inf.T @ inf
        pd.DataFrame(cov, index=names, columns=names).to_csv(R / (key + "_cov.csv"))
        groups = {}
        for col in x.columns:
            js = (
                [names.index(col)]
                if col in names
                else [names.index(col + "_" + str(k)) for k in range(4)]
            )
            for k, j in enumerate(js):
                se = np.sqrt(cov[j, j])
                effects.append(
                    [
                        key,
                        col,
                        labels[k] if len(js) > 1 else "all",
                        t[j],
                        se,
                        *np.exp(t[j] + se * np.array([0, -1.96, 1.96])),
                    ]
                )
            if len(js) > 1:
                groups[col] = np.eye(len(t))[js[1:]] - np.eye(len(t))[js[0]]
        if key == "TVC":
            groups["ASA"] = np.vstack([groups["asa2"], groups["asa3plus"]])
            groups["joint"] = np.vstack(
                [g for c, g in groups.items() if c not in ["ASA", "intercept"]]
            )
        for name, C in groups.items():
            diff = C @ t
            stat = diff @ np.linalg.solve(C @ cov @ C.T, diff)
            tests.append([key, name, len(C), stat, chi2.sf(stat, len(C))])
        fixed = B.loc[4 * idx[:, 0] + band(idx)].values @ t[:-1]
        adjusted = -np.expm1(np.log1p(-h) * np.exp(fixed[:, None]))
        m, w = quadrature(0, t[-1], 81)
        prob, seen = posterior(adjusted, idx, m, w)
        any5, timely, cdf = predict(adjusted, m, prob)
        for kind, s in [("any", any5), ("timely", timely)]:
            scores[key + "_" + kind] = s
            pred[key + "_" + kind] = s[dev]
        for k, u in enumerate(range(30, 301, 30)):
            pred[key + "_cdf_" + str(u)] = cdf[dev, k]
    for name, s in [
        ("Preop7", np.load(F.parent / "preop/scores.npz")["Preop7_any"]),
        ("TA", scores["TA_any"]),
        ("TVC", scores["TVC_any"]),
    ]:
        for k in range(5):
            keep = band(z) == k if k < 4 else np.ones(len(z), bool)
            p = s[dev][keep]
            y = times(z)[keep] <= 300
            profile.append([name, labels[k], len(y), y.mean(), p.mean(), np.mean((p - y) ** 2)])
    np.savez(T / "scores.npz", **scores)
    for fn, rows, cols in [
        ("parameters", params, "model nodes df nll sigma variance"),
        ("effects", effects, "model term minutes beta se multiplier low high"),
        ("tests", tests, "model term df wald p"),
        ("profile", profile, "model minutes ticks observed predicted brier"),
    ]:
        pd.DataFrame(rows, columns=cols.split()).to_csv(R / (fn + ".csv"), index=False)
    pred.to_csv(R / "predictions.csv.gz", index=False, float_format="%.10g")


if __name__ == "__main__":
    run()
