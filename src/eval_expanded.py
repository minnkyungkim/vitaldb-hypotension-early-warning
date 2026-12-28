from train_expanded import *


def prepare_info(k, idx):
    cases = pd.read_csv(O / (k + "_cases.csv")).set_index("caseid")
    events = pd.read_csv(O / (k + "_events.csv"))
    targets = {c: g.onset.values for c, g in events.groupby("caseid")}
    ix = pd.Series(idx[:, 0]).groupby(idx[:, 0]).indices
    info = {}
    for c, ii in ix.items():
        _, t, seg, nxt = idx[ii].T
        info[c] = t, seg, nxt, targets.get(c, []), cases.loc[c, "sec"] / 3600
    assert sum(len(x[3]) for x in info.values()) == len(events)
    return info, ix, cases


def assess():
    vi = np.load(D / "threshold.npz")["index"]
    zi = np.load(D / "tune.npz")["index"]
    dev, di, _ = prepare_info("threshold", vi)
    val, vi2, meta = prepare_info("tune", zi)
    data = np.load(D / "scores.npz")
    target5 = target(zi)
    output = pd.DataFrame(zi, columns=["caseid", "t", "segment", "next_onset"])
    output["class"] = target5
    totals = []
    results = []
    events = []
    alerts = []
    for key in data.files:
        score = data[key]
        d = {c: score[j] for c, j in di.items()}
        th, inner, hits = select(dev, d)
        pv = score[len(vi) :]
        output[key] = pv
        for c, j in vi2.items():
            cnt, alarms, leads = replay(val[c], pv[j], th)
            results.append((key, c, meta.loc[c, "subjectid"], val[c][-1], len(leads), *cnt))
            events.extend((key, c, s, v) for s, v in zip(val[c][3], leads))
            alerts.extend((key, c, t, s) for t, s in alarms)
        totals.append(
            [
                key,
                th,
                inner,
                hits,
                roc_auc_score(target5 == 2, pv),
                average_precision_score(target5 == 2, pv),
                roc_auc_score(target5 > 0, pv),
                average_precision_score(target5 > 0, pv),
            ]
        )
        print(key, th, inner, hits, flush=True)
    output.to_csv(O / "dev_scores.csv.gz", index=False)
    pd.DataFrame(alerts, columns=["model", "caseid", "t", "matched_onset"]).to_csv(
        O / "alarms.csv", index=False
    )
    r = pd.DataFrame(
        results, columns="model caseid subjectid hours n fp early detected alarms".split()
    )
    r.to_csv(O / "cases.csv", index=False)
    e = pd.DataFrame(events, columns="model caseid onset lead".split()).pivot(
        index=["caseid", "onset"], columns="model", values="lead"
    )
    assert e.notna().all().all()
    e.to_csv(O / "event_leads.csv")
    t = pd.DataFrame(
        totals,
        columns="model threshold selection_fph selection_hits auc_early ap_early auc_any ap_any".split(),
    ).set_index("model")
    a = r.groupby("model").sum(numeric_only=True).drop(columns=["subjectid", "caseid"])
    a["late"] = a.detected - a.early
    a["miss"] = a.n - a.detected
    a["TES"] = a.early / a.n
    a["FPH"] = a.fp / a.hours
    a["sensitivity"] = a.detected / a.n
    a["PPV"] = 1 - a.fp / a.alarms
    a["median_lead"] = e.where(e > 0).median()
    p = r.groupby(["model", "subjectid"]).sum(numeric_only=True)
    a["patient_TES"] = (p.early / p.n).groupby(level=0).mean()
    m = t.join(a)
    m.to_csv(O / "metrics.csv")
    print(m.round(4).to_string())
    rng = np.random.default_rng(SEED)
    n = p.loc["MAP"].shape[0]
    boot = rng.integers(n, size=(2000, n))
    bs = {}
    for key in m.index:
        z = p.loc[key]
        assert z.index.equals(p.loc["MAP"].index)
        b = lambda k: z[k].values[boot].sum(1)
        bs[key] = np.array([b("early") / b("n"), b("fp") / b("hours"), b("detected") / b("n")])
    diffs = []
    for alg in ["LR", "XGB", "XGBmap"]:
        new = "full_" + alg + "_early"
        old = "full_" + alg + "_any"
        for x, y in [(new, old), (new, "MAP")] + (
            [(old, "pilot_" + alg + "_any"), (new, "pilot_" + alg + "_any")]
            if alg != "XGBmap"
            else []
        ):
            for j, metric in enumerate(["TES", "FPH", "sensitivity"]):
                l, h = np.quantile(bs[x][j] - bs[y][j], [0.025, 0.975])
                diffs.append((x, y, metric, m.loc[x, metric] - m.loc[y, metric], l, h))
        stat = lambda a: np.select([a >= 120, a > 0], ["timely", "late"], "miss")
        trans = pd.crosstab(
            stat(e[old]), stat(e[new]), rownames=["original"], colnames=["timely_model"]
        )
        trans.to_csv(O / ("transition_" + alg + ".csv"))
    pd.DataFrame(diffs, columns="model reference metric diff low high".split()).to_csv(
        O / "paired_ci.csv", index=False
    )


if __name__ == "__main__":
    assess()
