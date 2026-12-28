"""History-stratified diagnostics on decision ticks, not event-level endpoints."""

from frailty_fit import R, times
import numpy as np
import pandas as pd


def history():
    p = pd.read_csv(R / "predictions.csv.gz")
    rows = []
    for label, g in p.groupby(
        pd.cut(p.verified_windows, [-1, 0, 4, 14, np.inf], labels=["0", "1–4", "5–14", "15+"]),
        observed=True,
    ):
        dt = times(g[["caseid", "t", "segment", "next_onset"]].values)
        q = g.posterior_multiplier.quantile([0.1, 0.5, 0.9]).values
        for kind in ["any", "timely"]:
            y = (dt <= 300) & ((dt >= 120) if kind == "timely" else True)
            for model in ["Marginal", "Adaptive"]:
                s = g[model + "_" + kind].values
                rows.append(
                    (label, len(g), *q, kind, model, y.mean(), s.mean(), np.mean((s - y) ** 2))
                )
    pd.DataFrame(
        rows, columns="history n q10 median q90 target model observed predicted brier".split()
    ).to_csv(R / "history.csv", index=False)


if __name__ == "__main__":
    history()


def transitions():
    from mh_eval import Pool, replay
    from frailty_fit import S, F

    dev = Pool("tune")
    m = pd.read_csv(R / "metrics.csv", float_precision="round_trip")
    m = m[m["mode"] == "match_0.5"].set_index("model")
    data = {}
    for name, folder in [("DT_any", S), ("Adaptive_any", F)]:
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
    for key in ["DT_any", "Adaptive_any"]:
        np.testing.assert_array_equal(
            classify(df[key + "_low_cut"]), classify(df[key + "_high_cut"])
        )
    tab = pd.crosstab(
        classify(df.DT_any_low_cut),
        classify(df.Adaptive_any_low_cut),
        rownames=["DT_any"],
        colnames=["Adaptive_any"],
    )
    tab.to_csv(R / "transitions.csv")


if __name__ == "__main__":
    transitions()
