"""Inference from frozen artifacts only. Verify against the development cache first."""

import joblib, freeze
from pathlib import Path
import numpy as np
import pandas as pd
from cohort import RAW
from preop_fit import fields
from mh_eval import blend
from time_fit import basis, band, labels
from survival_fit import distribute, cuts
from frailty_fit import predict, posterior, quadrature

D = Path("data")
R = Path("results")


def read(p):
    return pd.read_csv(R / p, float_precision="round_trip")


def clinical(idx):
    a = (
        pd.read_csv(RAW / "cases.csv.gz", usecols=["caseid"] + fields)
        .set_index("caseid")
        .loc[np.unique(idx[:, 0])]
    )
    assert a.index.is_unique and not a.drop(columns="asa").isna().any().any()
    assert set(a.sex) <= set("MF")
    return pd.DataFrame(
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
    ).astype(float)


def infer(split):
    dat = np.load(D / "expanded" / (split + ".npz"))
    X, idx, cols = dat["X"], dat["index"], dat["cols"]

    def probabilities(path):
        names, est = joblib.load(path)
        np.testing.assert_array_equal(names, cols[: len(names)])
        return est.predict_proba(X[:, : len(names)])[:, -1]

    sc = {"MAP": -X[:, 0]}
    for key in read("final/locked.csv").model:
        if key.startswith(("full_", "pilot_")):
            sc[key] = probabilities(D / "expanded" / (key + ".joblib"))
    p = np.c_[probabilities(D / "multi/two.joblib"), sc["full_XGB_any"]]
    for a in read("multi/policy.csv").itertuples():
        sc[a.model] = blend(p, a.weight)
    names, edges, models = joblib.load(D / "survival/hazard.joblib")
    np.testing.assert_array_equal(names, cols)
    np.testing.assert_array_equal(edges, cuts)
    raw = np.column_stack([model.predict_proba(X)[:, 1] for model in models])
    _, _, cdf, sc["DT_timely"] = distribute(raw)
    sc["DT_any"] = cdf[:, -1]

    def add(key, h, m, w):
        sc[key + "_any"], sc[key + "_timely"], _ = predict(h, m, w)

    prm = read("frailty/parameters.csv").set_index("kind")
    add("Offset", raw, np.exp([prm.at["offset", "alpha"]]), np.ones(1))
    m, w = quadrature(prm.at["frailty", "alpha"], prm.at["frailty", "sigma"], 81)
    add("Marginal", raw, m, np.exp(w))
    add("Adaptive", raw, m, posterior(raw, idx, m, w)[0])
    x = clinical(idx)
    mu = read("time_effects/centers.csv").set_index("Unnamed: 0")["0"]
    for key in ["Preop7", "TA", "TVC"]:
        if key == "Preop7":
            t = read("preop/coefficients.csv").query("model=='preop'").set_index("term").estimate
            fixed = x.loc[idx[:, 0]].values @ t.loc[x.columns].values
            sigma = t.sigma
        else:
            t = read("time_effects/effects.csv")
            coef = {
                a.term + ("" if a.minutes == "all" else "_" + str(labels.index(a.minutes))): a.beta
                for a in t[t.model == key].itertuples()
            }
            B = basis(x, mu, key == "TVC")
            fixed = B.loc[4 * idx[:, 0] + band(idx)].values @ pd.Series(coef).loc[B.columns].values
            sigma = (
                read("time_effects/parameters.csv").query("model==@key and nodes==81").sigma.item()
            )
        adj = -np.expm1(np.log1p(-raw.astype(float)) * np.exp(fixed[:, None]))
        m, w = quadrature(0, sigma, 81)
        if key == "Preop7":
            add("Static7", adj, m, np.exp(w))
        add(key, adj, m, posterior(adj, idx, m, w)[0])
    assert set(sc) == set(read("final/locked.csv").model) and all(
        np.isfinite(s).all() for s in sc.values()
    )
    return sc


if __name__ == "__main__":
    freeze.verify()
    dev = infer("tune")
    for folder in ["expanded", "survival", "frailty", "preop", "time_effects"]:
        with np.load(D / folder / "scores.npz") as f:
            for key in f.files:
                np.testing.assert_allclose(
                    dev[key], f[key][-len(dev[key]) :], rtol=1e-6, atol=1e-9, err_msg=key
                )
    from mh_eval import Pool

    val = Pool("tune")
    table = read("time_effects/metrics.csv").query("mode=='fixed'").set_index("model")
    for key, s in dev.items():
        row = table.loc[key]
        np.testing.assert_array_equal(
            val.counts(s, row.low_cut).sum(0), [row.fp, row.early, 579 - row["miss"]]
        )
    print("Development parity OK", flush=True)
    np.savez(D / "final/scores.npz", **infer("test"))
