"""Shared Gaussian random intercept on cloglog hazards. Two-stage offset fit."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax, roots_hermitenorm
from frailty_oof import D, S, F, O, R, cuts, times, landmarks


def quadrature(alpha, sigma, n):
    x, w = roots_hermitenorm(n)
    return np.exp(alpha + sigma * x), np.log(w / w.sum())


def exposure(raw, idx):
    # Sum the integrated hazards in survived bins, and isolate the single failure bin.
    dt = times(idx)[:, None]
    H = -np.log1p(-raw.astype(float))
    prev = np.r_[0, cuts[:-1]]
    return (H * (cuts < dt)).sum(1), (H * ((prev < dt) & (dt <= cuts))).sum(1)


def history_ll(a, b, m):
    ll = -a[:, None] * m
    e = b > 0
    ll[e] += np.log(-np.expm1(-b[e, None] * m))
    return ll


def estimate(raw, idx, ids, n=61, random=True):
    a, b = exposure(raw, idx)
    _, g = np.unique(ids, return_inverse=True)
    total = np.bincount(g, weights=a)
    ev = b > 0

    def objective(param):
        m, w = quadrature(param[0], param[1] if random else 0, n)
        ll = -total[:, None] * m
        np.add.at(ll, g[ev], np.log(-np.expm1(-b[ev, None] * m)))
        return -logsumexp(ll + w, axis=1).sum()

    fit = minimize(
        objective,
        [-0.3, 0.6] if random else [0.0],
        method="L-BFGS-B",
        bounds=[(-5, 5), (0, 2)] if random else [(-5, 5)],
        options=dict(ftol=1e-13, gtol=1e-5),
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(fit.x[0]), float(fit.x[1]) if random else 0.0, float(fit.fun)


def posterior(raw, idx, m, w):
    # Use only labels whose complete verification period has ended in THIS surgery.
    use = landmarks(idx)
    a, b = exposure(raw[use], idx[use])
    inc = history_ll(a, b, m)
    lookup = np.cumsum(use) - 1
    prob = np.empty((len(idx), len(m)))
    seen = np.zeros(len(idx), int)
    for js in pd.Series(idx[:, 0]).groupby(idx[:, 0]).indices.values():
        t = idx[js, 1]
        assert (np.diff(t) > 0).all()
        hist = js[use[js]]
        accum = np.vstack([np.zeros(len(m)), inc[lookup[hist]].cumsum(0)])
        k = np.searchsorted(idx[hist, 1] + 360, t, side="right")
        seen[js] = k
        prob[js] = softmax(w + accum[k], axis=1)
    return prob, seen


def predict(raw, m, p):
    H = np.cumsum(-np.log1p(-raw.astype(float)), axis=1)
    surv = np.empty_like(H)
    for k in range(len(cuts)):
        surv[:, k] = (np.exp(-H[:, k, None] * m) * p).sum(1)
    return 1 - surv[:, -1], surv[:, 3] - surv[:, -1], np.delete(1 - surv, 3, axis=1)


def run():
    a = np.load(F / "oof.npz")
    idx, ids, raw = a["i"], a["ids"], a["p"]
    assert np.isfinite(raw).all() and (a["fold"] >= 0).all()
    assert pd.DataFrame(dict(id=ids, fold=a["fold"])).groupby("id").fold.nunique().max() == 1
    co = pd.concat([pd.read_csv(O / (k + "_cases.csv")) for k in ["train", "threshold", "tune"]])
    assert co.groupby("subjectid").split.nunique().max() == 1
    params = []
    for label, n in [("offset", 1), ("frailty_check", 41), ("frailty", 81)]:
        x = estimate(raw, idx, ids, n, label != "offset")
        params.append([label, n, *x])
        print(params[-1], flush=True)
    pd.DataFrame(params, columns="kind nodes alpha sigma negative_log_likelihood".split()).to_csv(
        R / "parameters.csv", index=False
    )
    _, n, alpha, sigma, _ = params[-1]
    m, w = quadrature(alpha, sigma, n)
    v = np.load(D / "threshold.npz")["index"]
    z = np.load(D / "tune.npz")["index"]
    assert not set(v[:, 0]) & set(z[:, 0])
    i = np.vstack([v, z])
    raw = np.load(S / "raw.npy")
    prob, seen = posterior(raw, i, m, w)
    dev = slice(len(v), None)
    out = pd.DataFrame(z, columns=["caseid", "t", "segment", "next_onset"])
    out["verified_windows"] = seen[dev]
    out["posterior_multiplier"] = prob[dev] @ m
    scores = {}
    profile = []
    for name, q, p in [
        ("Offset", np.exp([params[0][2]]), np.ones(1)),
        ("Marginal", m, np.exp(w)),
        ("Adaptive", m, prob),
    ]:
        any5, timely, cdf = predict(raw, q, p)
        scores[name + "_any"] = any5
        scores[name + "_timely"] = timely
        out[name + "_any"] = any5[dev]
        out[name + "_timely"] = timely[dev]
        for k, t in enumerate(range(30, 301, 30)):
            y = times(z) <= t
            c = cdf[dev, k]
            if name == "Adaptive":
                out[f"cdf_{t}"] = c
                prev = cdf[dev, k - 1] if k else np.zeros_like(c)
                out[f"hazard_{t}"] = (c - prev) / np.maximum(1 - prev, 1e-15)
            profile.append((name, t, y.mean(), c.mean(), np.mean((y - c) ** 2)))
    np.testing.assert_allclose(
        scores["Marginal_any"][seen == 0], scores["Adaptive_any"][seen == 0], atol=1e-12
    )
    np.savez(F / "scores.npz", **scores)
    pd.DataFrame(profile, columns="model seconds observed predicted brier".split()).to_csv(
        R / "profile.csv", index=False
    )
    out.to_csv(R / "predictions.csv.gz", index=False, float_format="%.10g")


if __name__ == "__main__":
    run()
