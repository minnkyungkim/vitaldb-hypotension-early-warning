"""Continuous replay, stratify events by onset and false alerts by alert time."""

from pathlib import Path
import numpy as np
import pandas as pd
from mh_eval import Pool, match, replay, SEED
from cohort import RAW, read
from analyze import align, runs

R = Path("results/elapsed")
edges = np.array([0, 1800, 3600, 7200, 10**8])
labels = ["0–30", "30–60", "60–120", "120+", "All"]
keys = ["Adaptive_any", "Preop7_any"]


def counts(info, s, th):
    total, alerts, leads = replay(info, s, th)
    fp = [t for t, a in alerts if a <= 0]
    onset = np.asarray(info[3])
    v = np.asarray(leads)
    cols = [np.histogram(y, edges)[0] for y in (fp, onset[v >= 120], onset[v > 0])]
    return np.vstack([np.stack(cols, axis=1), total[:3]])


def periods(dev):
    cases = read(RAW / "cases.csv.gz").set_index("caseid")
    sec = []
    events = []
    for c, info in dev.info.items():
        row = cases.loc[c]
        d = read(RAW / "tracks" / f"{c}_ART_MBP.csv.gz")
        x = align(d.Time, d.iloc[:, 1], row.opstart, row.opend, 20, 200)[0]
        seg = runs(np.isfinite(x)) * 2
        a = seg[:, 0, None] + 300
        b = seg[:, 1, None] - 360
        duration = np.maximum(0, np.minimum(b, edges[1:]) - np.maximum(a, edges[:-1])).sum(0)
        assert round(info[-1] * 3600) == duration.sum()
        sec.append(np.r_[duration, duration.sum()])
        events.append(np.r_[np.histogram(info[3], edges)[0], len(info[3])])
    return np.array(sec) / 3600, np.array(events)


def curves(dev, s, hours):
    scores = list(dev.split(s).values())
    info = list(dev.info.values())
    last = np.full(len(info), np.inf)
    prev = np.zeros((len(info), 5, 3), int)
    fp = np.zeros(5)
    changes = []
    for pos in np.argsort(-s, kind="stable"):
        j = dev.pid[pos]
        th = float(s[pos])
        if np.all(fp > 1.3 * hours) and th != changes[-1][0]:
            break
        if last[j] == th:
            continue
        last[j] = th
        new = counts(info[j], scores[j], th)
        delta = new - prev[j]
        if delta.any():
            prev[j] = new
            fp += delta[:, 0]
            changes.append((th, dev.patient[j], *delta.flatten()))
    z = np.asarray(changes)
    for k in range(5):
        sub = z[:, [0, 1, 2 + 3 * k, 3 + 3 * k, 4 + 3 * k]]
        sub = sub[(sub[:, 2:] != 0).any(1)]
        end = np.flatnonzero(np.r_[sub[1:, 0] != sub[:-1, 0], True])
        yield sub, end


def run(common=False, root=R):
    R = root
    if common:
        R = root / "common"
    R.mkdir(parents=True, exist_ok=True)
    dev = Pool("tune")
    hours, ev = periods(dev)
    all_n = len(dev.i)
    keep = np.ones(all_n, dtype=bool)
    if common:
        eligible = (hours[:, :4] > 0).all(1)
        keep = eligible[dev.pid]
        dev.i = dev.i[keep]
        dev.meta = dev.meta.iloc[eligible]
        dev.info = {c: dev.info[c] for c in dev.meta.index}
        dev.ix = pd.Series(dev.i[:, 0]).groupby(dev.i[:, 0]).indices
        assert list(dev.ix) == list(dev.info)
        _, dev.patient = np.unique(dev.meta.subjectid, return_inverse=True)
        dev.pid = np.empty(len(dev.i), int)
        for j, ii in enumerate(dev.ix.values()):
            dev.pid[ii] = j
        hours, ev = hours[eligible], ev[eligible]
    np.savez(R / "exposure.npz", caseid=dev.meta.index.values, hours=hours, events=ev)
    print(hours.sum(0), ev.sum(0), flush=True)
    n = dev.patient.max() + 1
    weights = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, 2000)
    wh = weights[:, dev.patient] @ hours
    we = weights[:, dev.patient] @ ev
    scores = [
        np.load(f"data/{f}/scores.npz")[k][-all_n:][keep]
        for f, k in zip(["frailty", "preop"], keys)
    ]
    prior = pd.read_csv("results/preop/metrics.csv", float_precision="round_trip").set_index(
        ["model", "mode"]
    )
    rows = []
    samples = {}
    point = {}
    diagnostics = []
    for key, s in zip(keys, scores):

        def replay_all(t):
            return sum(counts(dev.info[c], s[j], t) for c, j in dev.ix.items())

        def record(mode, k, a, t1, t2, mix):
            h = hours[:, k].sum()
            e = ev[:, k].sum()
            fp, early, det = a
            rows.append(
                [
                    mode,
                    labels[k],
                    key,
                    h,
                    e,
                    fp,
                    fp / h,
                    early,
                    det - early,
                    e - det,
                    early / e,
                    1 - det / e,
                    t1,
                    t2,
                    mix,
                ]
            )
            point[key, mode, k] = np.array([early / e, 1 - det / e])

        for mode in ["match_0.5", "fixed"]:
            p = prior.loc[key, mode]
            full = (1 - p.low_fraction) * replay_all(p.high_cut) + p.low_fraction * replay_all(
                p.low_cut
            )
            np.testing.assert_allclose(full[:4].sum(0), full[4])
            if not common:
                np.testing.assert_allclose(full[4], [p.fp, p.early, 579 - p["miss"]])
            for k, a in enumerate(full):
                record(
                    "global" if mode == "match_0.5" else mode,
                    k,
                    a,
                    p.high_cut,
                    p.low_cut,
                    p.low_fraction,
                )
        for k, curve in enumerate(curves(dev, s, hours.sum(0))):
            for rate in [0.25, 0.5, 0.75]:
                a, t1, t2, mix = match(curve, rate * hours[:, k].sum())
                check = (1 - mix) * replay_all(t1)[k] + mix * replay_all(t2)[k]
                np.testing.assert_allclose(a, check)
                record(str(rate), k, a, t1, t2, mix)
            sim = np.array([match(curve, 0.5 * h, w)[0] for h, w in zip(wh[:, k], weights)])
            samples[key, k] = np.c_[sim[:, 1] / we[:, k], 1 - sim[:, 2] / we[:, k]]
            if k == 4 and not common:
                np.testing.assert_allclose(point[key, "0.5", k], point[key, "global", k])
    pd.DataFrame(
        rows,
        columns="mode minutes model hours events fp fph early late miss TES miss_rate high_cut low_cut low_fraction".split(),
    ).to_csv(R / "metrics.csv", index=False)
    ci = []

    def interval(label, metric, v, bs):
        ci.append([label, metric, v, *np.quantile(bs, [0.025, 0.975])])

    def diff(k):
        return point[keys[1], "0.5", k] - point[keys[0], "0.5", k], samples[keys[1], k] - samples[
            keys[0], k
        ]

    for k, label in enumerate(labels):
        v, bs = diff(k)
        for j, m in enumerate(["TES", "miss_rate"]):
            interval(label, m, v[j], bs[:, j])
    for j, m in enumerate(["TES", "miss_rate"]):
        interval(
            "first_minus_last",
            m,
            diff(0)[0][j] - diff(3)[0][j],
            diff(0)[1][:, j] - diff(3)[1][:, j],
        )
    seen = pd.read_csv(
        "results/preop/predictions.csv.gz", usecols=["verified_windows"]
    ).verified_windows.to_numpy()[keep]
    y = dev.i[:, 3] > 0
    for label, lo, hi in zip(labels, edges, edges[1:]):
        use = (dev.i[:, 1] >= lo) & (dev.i[:, 1] < hi)
        k = labels.index(label)
        ix = dev.patient[dev.pid[use]]

        def grouped(v):
            return np.bincount(ix, weights=v, minlength=n)

        loss = [(s[use] - y[use]) ** 2 for s in scores]
        d = grouped(loss[1] - loss[0])
        interval(label, "brier", d.sum() / use.sum(), (weights @ d) / (weights @ grouped(None)))
        diagnostics.append(
            [
                label,
                use.sum(),
                (hours[:, k] > 0).sum(),
                len(set(ix)),
                np.median(seen[use]),
                y[use].mean(),
                *[s[use].mean() for s in scores],
                *[v.mean() for v in loss],
            ]
        )
    pd.DataFrame(
        diagnostics,
        columns="minutes ticks cases patients median_prior observed adaptive preop brier_A brier_P".split(),
    ).to_csv(R / "profile.csv", index=False)
    pd.DataFrame(ci, columns="minutes metric change low high".split()).to_csv(
        R / "ci.csv", index=False
    )


if __name__ == "__main__":
    run()
    run(True)
