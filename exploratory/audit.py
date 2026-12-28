"""Exploratory analysis on the previously examined internal test cohort. Run via sh run.sh explore."""

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.special import softmax
from frailty_fit import history_ll
from frailty_fit import posterior, quadrature, exposure, predict, landmarks, cuts
from baseline import replay
from eval_expanded import prepare_info
from survival_fit import distribute

if __name__ == "__main__":
    out = Path("results/exploratory/audit")
    out.mkdir(parents=True, exist_ok=True)

    def read(f):
        return pd.read_csv("results/" + f + ".csv", float_precision="round_trip")

    keys = ["DT_any", "Marginal_any", "Adaptive_any"]
    dt, mg, ad = keys
    th = read("final/locked").set_index("model").threshold
    ref = read("final/leads").set_index(["caseid", "onset"])
    data = np.load("data/expanded/test.npz")
    X, i = data["X"], data["index"]
    scores = np.load("data/final/scores.npz")
    info, ix, meta = prepare_info("test", i)
    names, edges, models = joblib.load("data/survival/hazard.joblib")
    np.testing.assert_array_equal(names, data["cols"])
    np.testing.assert_array_equal(edges, cuts)
    raw = np.column_stack([model.predict_proba(X)[:, 1] for model in models])
    fit = read("frailty/parameters").set_index("kind").loc["frailty"]
    m, w = quadrature(fit.alpha, fit.sigma, 81)
    p, seen = posterior(raw, i, m, w)
    mult = p @ m
    for k, vec in zip(
        keys, [distribute(raw)[2][:, -1], predict(raw, m, np.exp(w))[0], predict(raw, m, p)[0]]
    ):
        np.testing.assert_allclose(vec, scores[k], atol=1e-12, rtol=0)
    use = landmarks(i)
    ex, ev = exposure(raw, i)
    nprior = np.zeros(len(i), int)
    cumhaz = np.zeros(len(i))
    for c, j in ix.items():
        h = j[use[j]]
        nprior[j] = np.r_[0, (ev[h] > 0).cumsum()][seen[j]]
        cumhaz[j] = np.r_[0, ex[h].cumsum()][seen[j]]
    assert len(ref) == 579 and not ref.index.duplicated().any()

    def policy(k, cut):
        leads = {}
        false = 0
        for c, j in ix.items():
            counts, _, ls = replay(info[c], scores[k][j], th[cut])
            false += counts[0]
            leads.update({(c, t): l for t, l in zip(info[c][3], ls)})
        v = np.array([leads[z] for z in ref.index])
        if k == cut:
            np.testing.assert_array_equal(v, ref[k])
            assert false == read("final/metrics").query("model==@k and mode=='fixed'").fp.item()
        return v, false

    assert (ref[dt] == ref[mg]).all()
    idx = pd.DataFrame(i, columns=["case", "t", "seg", "onset"]).groupby(["case", "onset"]).indices
    groups = []
    rows = []
    records = []
    for z, r in ref.iterrows():
        j = idx.get(z, np.array([], int))
        if r[dt] <= 0:
            continue
        assert len(j) and (z[1] - i[j, 1] == r[dt]).sum() == 1
        a = j[np.argmax(scores[dt][j])]
        u = j[np.argmax(scores[ad][j])]
        first = j[z[1] - i[j, 1] == r[dt]][0]

        def peak(k):
            return scores[k][j].max()

        label = "retained" if r[ad] > 0 else ("suppressed" if peak(ad) >= th[ad] else "below")
        if label == "below":
            groups.append(z)
            for b in range(5):
                lead = z[1] - i[j, 1]
                sub = j[(lead > 60 * b) & (lead <= 60 * (b + 1))]
                if len(sub):
                    t = sub[-1]
                    rows.append(
                        [
                            b + 1,
                            X[t, 0],
                            scores[dt][t],
                            scores[mg][t],
                            scores[ad][t],
                            scores[ad][t] - scores[mg][t],
                        ]
                    )
        rec = dict(
            label=label,
            patient=meta.loc[z[0], "subjectid"],
            case=z[0],
            onset=z[1],
            lead=r[dt],
            first_time=i[first, 1] / 60,
            opps=len(j),
            dt_peak=peak(dt),
            prior_peak=peak(mg),
            post_peak=peak(ad),
            peak_delta=peak(ad) - peak(mg),
            gap=th[ad] - peak(ad),
            at_peak=scores[ad][a] - scores[mg][a],
            prior_first=scores[mg][first],
            post_first=scores[ad][first],
            change_first=scores[ad][first] - scores[mg][first],
            n_hist=seen[first],
            hist_events=nprior[first],
            haz=cumhaz[first],
            mult=mult[first],
            map_first=X[first, 0],
            map_last=X[j[-1], 0],
            last_lead=z[1] - i[j[-1], 1],
            peak_lead=z[1] - i[u, 1],
            can_early=int((z[1] - i[j, 1] >= 120).any()),
            any_lower=(scores[ad][j] < scores[mg][j] - 1e-10).any(),
            all_lower=(scores[ad][j] < scores[mg][j] - 1e-10).all(),
        )
        records.append(rec)
    d = pd.DataFrame(records)
    b = d[d.label == "below"].copy()
    assert len(b) == 85 and (d.label == "suppressed").sum() == 5
    b["group"] = np.select(
        [b.prior_peak >= th[ad], b.post_peak >= th[mg]], ["update", "cutoff"], "both"
    )
    b.loc[(b.prior_peak >= th[ad]) & (b.post_peak >= th[mg]), "group"] = "either"
    sel = ref.index.isin(groups)
    print("cases/patients", b.case.nunique(), b.patient.nunique(), "prior mean", np.exp(w) @ m)
    print("count", b.group.value_counts(), "under", sum(b.gap < 0.01), sum(b.gap < 0.02))
    print(
        "timely",
        sum(b.lead >= 120),
        "eligible",
        b.can_early.sum(),
        "no update",
        sum(b.n_hist == 0),
        "zero events with history",
        sum((b.n_hist > 0) & (b.hist_events == 0)),
    )
    print(
        "first decrease/same/increase",
        sum(b.change_first < -1e-10),
        sum(abs(b.change_first) <= 1e-10),
        sum(b.change_first > 1e-10),
    )
    print("lower", b.any_lower.sum(), b.all_lower.sum())
    cols = [
        c
        for c in b.columns
        if c not in {"label", "case", "patient", "onset", "group", "any_lower", "all_lower"}
    ]
    print(b[cols].quantile([0.25, 0.5, 0.75]).T.round(4))
    summary = []
    for k, cut in [(dt, dt), (mg, mg), (mg, ad), (ad, mg), (ad, ad)]:
        v, f = policy(k, cut)
        eligible = np.array([any(scores[k][idx[z]] >= th[cut]) for z in groups])
        summary.append(
            [
                k,
                th[cut],
                eligible.sum(),
                sum(v[sel] >= 120),
                sum(v[sel] > 0),
                sum(v >= 120),
                sum(v == 0),
                f,
                f / (meta.loc[list(ix)].sec.sum() / 3600),
            ]
        )
    pol = pd.DataFrame(
        summary,
        columns="score cutoff crossed85 timely85 detected85 timely579 missed579 false_alerts fph".split(),
    )
    print(pol.round(4).to_string(index=False))
    pol.to_csv(out / "policies.csv", index=False)
    e = pd.DataFrame(rows, columns="minute map dt prior post delta".split())
    tr = e.groupby("minute").median()
    tr["n"] = e.groupby("minute").size()
    print(tr.round(4))
    tr.to_csv(out / "trajectory.csv")
    print(
        pd.crosstab(
            b.group, np.select([b.n_hist == 0, b.hist_events == 0], ["none", "zero"], "some")
        )
    )
    print(pd.crosstab(b.group, b.lead >= 120))
    print(
        b.groupby("group")[["prior_peak", "post_peak", "change_first", "n_hist", "mult"]]
        .median()
        .round(4)
    )
    print(
        "median in retained",
        d[d.label == "retained"][
            ["n_hist", "hist_events", "change_first", "prior_peak", "post_peak"]
        ].median(),
    )
    b[cols].quantile([0.25, 0.5, 0.75]).T.to_csv(out / "quartiles.csv")
    np.testing.assert_allclose(pol.fph.iloc[[0, 4]], [0.5844235618051804, 0.4852646091265237])
    print("seen vs events")
    history = []
    for x, g in b.groupby(np.select([b.n_hist == 0, b.hist_events == 0], ["none", "zero"], "some")):
        history.append(
            [
                x,
                len(g),
                g.n_hist.median(),
                g.mult.median(),
                g.change_first.median(),
                sum(g.change_first < -1e-10),
            ]
        )
    print(history)
    pd.DataFrame(
        history, columns="history n windows multiplier delta_first decreased".split()
    ).to_csv(out / "history.csv", index=False)
    print("delta from last update")

    inc = history_ll(ex, ev, m)
    delta = []
    recent = []
    start = []
    new = []
    opp = []
    for z in groups:
        j = idx[z]
        f = j[z[1] - i[j, 1] == ref.at[z, dt]][0]
        h = ix[z[0]]
        h = h[use[h] & (i[h, 1] + 360 <= i[f, 1])]
        assert len(h) == seen[f]
        H = -np.log1p(-raw[f].astype(float)).sum()
        prev = softmax(w + inc[h[:-1]].sum(0))
        delta.append(scores[ad][f] - (1 - np.exp(-H * m) @ prev))
        recent.append(0 if not len(h) else ev[h[-1]] > 0)
        start.append(scores[ad][j[0]] - scores[mg][j[0]])
        new.append(seen[j[-1]] - seen[j[0]])
        opp.append(sum(z[1] - i[j, 1] >= 120))
    print(
        "last inc median",
        np.median(delta),
        sum(np.array(delta) < -1e-10),
        sum(recent),
        "starting lower",
        sum(np.array(start) < -1e-10),
        "no new",
        sum(np.array(new) == 0),
    )
    print("early opportunity", sum(np.array(opp) > 0))
    print("cum drops", sum(b.change_first <= -0.05), sum(b.change_first <= -0.10))
    assert len(meta.loc[list(ix)]) == 521 and len(d) == 434
    b.groupby("group").agg(
        n=("lead", "size"),
        original_timely=("lead", lambda x: sum(x >= 120)),
        median_prior_max=("prior_peak", "median"),
        median_updated_max=("post_peak", "median"),
        median_change_at_alert=("change_first", "median"),
    ).to_csv(out / "groups.csv")
    pd.Series(
        dict(
            primary_events=len(ref),
            baseline_detected=len(d),
            below=len(b),
            suppressed=(d.label == "suppressed").sum(),
            operations=b.case.nunique(),
            patients=b.patient.nunique(),
            decreased=(b.change_first < -1e-10).sum(),
            unchanged=(b.change_first.abs() <= 1e-10).sum(),
            increased=(b.change_first > 1e-10).sum(),
            original_timely=(b.lead >= 120).sum(),
            latest_step_median=np.median(np.array(delta)[b.n_hist.values > 0]),
            retained_delta=d.loc[d.label == "retained", "change_first"].median(),
        ),
        name="value",
    ).to_csv(out / "summary.csv", index_label="statistic")
