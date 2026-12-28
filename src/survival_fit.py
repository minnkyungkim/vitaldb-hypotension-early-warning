"""Landmark discrete hazards. Split the fourth bin internally for an inclusive 120s alarm endpoint."""

from train_expanded import D, O, dataset
from sklearn.base import clone
import joblib
import numpy as np
import pandas as pd

S = D.parent / "survival"
R = O.parent / "survival"
ends = np.arange(30, 301, 30)
# Times are on a 2s grid. 118s represents strictly less than 120s.
cuts = np.insert(ends, 3, 118)


def times(idx):
    dt = np.where(idx[:, 3] > 0, idx[:, 3] - idx[:, 1], 302)
    assert np.all((dt > 0) & (dt % 2 == 0) & (dt <= 302))
    return dt


def risk(dt, l, u):
    at = dt > l
    return at, (dt[at] <= u).astype(int)


def distribute(raw):
    assert raw.shape[1] == 11 and ((raw >= 0) & (raw <= 1)).all()
    h = np.delete(raw.astype(float), 4, axis=1)
    h[:, 3] = 1 - (1 - raw[:, 3].astype(float)) * (1 - raw[:, 4].astype(float))
    surv = np.cumprod(1 - h, axis=1)
    mass = np.column_stack([np.ones(len(h)), surv[:, :-1]]) * h
    timely = np.prod(1 - raw[:, :4].astype(float), axis=1) - surv[:, -1]
    np.testing.assert_allclose(mass.sum(1), 1 - surv[:, -1], atol=1e-12)
    return h, mass, 1 - surv, timely


def fit():
    S.mkdir(exist_ok=True)
    R.mkdir(exist_ok=True)
    X, idx, cols = dataset("train")
    names, est = joblib.load(D / "full_XGB_any.joblib")
    v, vi, vc = dataset("threshold")
    z, zi, zc = dataset("tune")
    assert np.array_equal(cols, names) and np.array_equal(cols, vc) and np.array_equal(cols, zc)
    dt = times(idx)
    forecasts = []
    models = []
    rows = []
    for l, u in zip(np.r_[0, cuts[:-1]], cuts):
        at, y = risk(dt, l, u)
        mod = clone(est).fit(X[at], y)
        forecasts.append(np.r_[mod.predict_proba(v)[:, 1], mod.predict_proba(z)[:, 1]])
        models.append(mod)
        rows.append((l, u, len(y), y.sum()))
        print(rows[-1], flush=True)
    joblib.dump((names, cuts, models), S / "hazard.joblib")
    pd.DataFrame(rows, columns="after through at_risk events".split()).to_csv(
        R / "risk_sets.csv", index=False
    )
    raw = np.column_stack(forecasts)
    np.save(S / "raw.npy", raw)
    h, mass, F, timely = distribute(raw)
    np.savez(S / "scores.npz", DT_timely=timely, DT_any=F[:, -1])
    dev = slice(len(vi), None)
    pred = pd.DataFrame(zi, columns=["caseid", "t", "segment", "next_onset"])
    dt = times(zi)
    profile = []
    for k, u in enumerate(ends):
        y = dt <= u
        p = F[dev, k]
        pred[f"hazard_{u}"] = h[dev, k]
        pred[f"mass_{u}"] = mass[dev, k]
        pred[f"cdf_{u}"] = p
        profile.append(
            (
                u,
                (dt > u - 30).sum(),
                ((dt > u - 30) & y).sum(),
                h[dev, k][dt > u - 30].mean(),
                y.mean(),
                p.mean(),
                np.mean((p - y) ** 2),
            )
        )
    pred["timely"] = timely[dev]
    pd.DataFrame(
        profile, columns="seconds at_risk events mean_hazard observed predicted brier".split()
    ).to_csv(R / "profile.csv", index=False)
    pred.to_csv(R / "predictions.csv.gz", index=False, float_format="%.9g")


if __name__ == "__main__":
    fit()
