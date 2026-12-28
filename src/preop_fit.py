"""Add preoperative fixed effects to the shared lognormal frailty model."""

import numpy as np
import pandas as pd
from scipy.special import logsumexp, roots_hermitenorm
from scipy.optimize import minimize
from cohort import RAW
from frailty_fit import F, S, D, O, exposure, quadrature, posterior, predict, times

P = F.parent / "preop"
R = O.parent / "preop"
fields = "age sex bmi asa emop preop_htn preop_dm".split()


def design():
    meta = pd.concat(
        [pd.read_csv(O / (k + "_cases.csv")).query("n>0") for k in ["train", "threshold", "tune"]]
    )
    assert meta.groupby("subjectid").split.nunique().max() == 1
    a = (
        pd.read_csv(RAW / "cases.csv.gz", usecols=["caseid"] + fields)
        .set_index("caseid")
        .loc[meta.caseid]
    )
    assert a.index.is_unique and not a.drop(columns="asa").isna().any().any()
    assert set(a.sex) == {"M", "F"}
    x = pd.DataFrame(
        dict(
            intercept=1.0,
            age10=(a.age - 60) / 10,
            male=a.sex.eq("M"),
            bmi5=(a.bmi - 23) / 5,
            asa2=a.asa.eq(2),
            asa3plus=a.asa.ge(3),
            asa_unknown=a.asa.isna(),
            emop=a.emop,
            htn=a.preop_htn,
            dm=a.preop_dm,
        ),
        index=a.index,
    )
    return x.astype(float)


class Likelihood:
    def __init__(self, raw, i, ids, x, n):
        a, b = exposure(raw, i)
        cases, k = np.unique(i[:, 0], return_inverse=True)
        self.X = x.loc[cases].to_numpy()
        _, g = np.unique(ids, return_inverse=True)
        self.g = g[np.unique(i[:, 0], return_index=True)[1]]
        assert (self.g[k] == g).all()
        self.A = np.bincount(k, weights=a)
        self.e = k[b > 0]
        self.B = b[b > 0, None]
        self.z, w = roots_hermitenorm(n)
        self.lw = np.log(w / w.sum())

    def scores(self, t):
        m = np.exp((self.X @ t[:-1])[:, None] + t[-1] * self.z)
        ll = -self.A[:, None] * m
        grad = ll.copy()
        u = m[self.e] * self.B
        np.add.at(ll, self.e, np.log(-np.expm1(-u)))
        with np.errstate(over="ignore"):
            np.add.at(grad, self.e, u / np.expm1(u))
        group = np.zeros((self.g.max() + 1, len(self.z)))
        np.add.at(group, self.g, ll)
        group += self.lw
        value = logsumexp(group, axis=1)
        d = grad * np.exp(group - value[:, None])[self.g]
        s = np.zeros((len(group), len(t)))
        np.add.at(s, self.g, np.column_stack([self.X * d.sum(1)[:, None], d @ self.z]))
        return value, s

    def objective(self, t):
        v, s = self.scores(t)
        return -v.sum(), -s.sum(0)

    def fit(self):
        t = np.zeros(self.X.shape[1] + 1)
        t[0] = -0.4
        t[-1] = 0.65
        sol = minimize(
            self.objective,
            t,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-5, 5)] * (len(t) - 1) + [(0, 2)],
            options={"ftol": 1e-14, "gtol": 1e-7, "maxiter": 400},
        )
        assert sol.success and np.max(abs(sol.jac)) < 0.01 and np.max(abs(sol.x)) < 4.99, sol
        t = sol.x
        # Patient-cluster sandwich. Retain the shared patient order for paired differences.
        eps = np.eye(len(t)) * 1e-5
        h = np.array([(self.objective(t + e)[1] - self.objective(t - e)[1]) / 2e-5 for e in eps])
        influence = self.scores(t)[1] @ np.linalg.inv((h + h.T) / 2)
        return t, influence, sol.fun


def run():
    R.mkdir(exist_ok=True)
    P.mkdir(exist_ok=True)
    a = np.load(F / "oof.npz")
    i, ids, raw = a["i"], a["ids"], a["p"]
    x = design()
    assert np.isfinite(raw).all() and (a["fold"] >= 0).all()
    rows = []
    results = []
    coef = []
    for subset, n in [("all", 81), ("all", 41), ("known_asa", 81)]:
        mask = (
            np.ones(len(i), bool) if subset == "all" else x.loc[i[:, 0], "asa_unknown"].values == 0
        )
        xx = x if subset == "all" else x.drop(columns="asa_unknown")
        pair = []
        for label, X in [("base", xx[["intercept"]]), ("preop", xx)]:
            t, inf, nll = Likelihood(raw[mask], i[mask], ids[mask], X, n).fit()
            v = t[-1] ** 2
            pair.append((v, 2 * t[-1] * inf[:, -1]))
            rows.append([subset, n, label, mask.sum(), len(inf), t[-1], v, nll])
            print(rows[-1], flush=True)
            if subset == "all" and n == 81:
                for name, b, se in zip([*X.columns, "sigma"], t, np.linalg.norm(inf, axis=0)):
                    coef.append([label, name, b, se])
                if label == "preop":
                    params = t
        (v0, d0), (v1, d1) = pair
        for stat, y, d in [
            ("absolute", v0 - v1, d0 - d1),
            ("fraction", 1 - v1 / v0, v1 * d0 / v0**2 - d1 / v0),
        ]:
            se = np.linalg.norm(d)
            results.append([subset, n, stat, y, y - 1.96 * se, y + 1.96 * se])
    pd.DataFrame(
        rows, columns="subset nodes model windows patients sigma variance nll".split()
    ).to_csv(R / "parameters.csv", index=False)
    pd.DataFrame(results, columns="subset nodes reduction estimate low high".split()).to_csv(
        R / "variance.csv", index=False
    )
    pd.DataFrame(coef, columns="model term estimate se".split()).to_csv(
        R / "coefficients.csv", index=False
    )
    v = np.load(D / "threshold.npz")["index"]
    z = np.load(D / "tune.npz")["index"]
    idx = np.vstack([v, z])
    dev = slice(len(v), None)
    h = np.load(S / "raw.npy").astype(float)
    fixed = x.loc[idx[:, 0]].values @ params[:-1]
    adjusted = -np.expm1(np.log1p(-h) * np.exp(fixed[:, None]))
    m, w = quadrature(0, params[-1], 81)
    prob, seen = posterior(adjusted, idx, m, w)
    scores = {}
    profile = []
    out = pd.DataFrame(z, columns=["caseid", "t", "segment", "next_onset"])
    out["verified_windows"] = seen[dev]
    for name, p in [("Static7", np.exp(w)), ("Preop7", prob)]:
        any5, timely, cdf = predict(adjusted, m, p)
        for kind, s in [("any", any5), ("timely", timely)]:
            scores[name + "_" + kind] = s
            out[name + "_" + kind] = s[dev]
        for k, u in enumerate(range(30, 301, 30)):
            y = times(z) <= u
            c = cdf[dev, k]
            profile.append([name, u, y.mean(), c.mean(), np.mean((y - c) ** 2)])
            if name == "Preop7":
                out["cdf_" + str(u)] = c
    np.savez(P / "scores.npz", **scores)
    out.to_csv(R / "predictions.csv.gz", index=False)
    pd.DataFrame(profile, columns="model seconds observed predicted brier".split()).to_csv(
        R / "profile.csv", index=False
    )


if __name__ == "__main__":
    run()
