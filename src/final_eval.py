import numpy as np
import pandas as pd
from mh_eval import Pool, match, replay, SEED
from final_scores import read, R, D
from pathlib import Path

out = R / "final"
A = "Adaptive_any"
B = "DT_any"


def run():
    pool = Pool("test")
    n = pool.patient.max() + 1
    wt = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, 2000)
    weights = wt[:, pool.patient]
    ev = pool.meta.primary.values
    hr = pool.meta.sec.values / 3600
    bh = weights @ hr
    be = weights @ ev
    sc = np.load(D / "final/scores.npz")
    locks = read("final/locked.csv")
    rows = []
    boot = {}
    leads = {}
    interval = []
    case = []
    for key, th in locks.itertuples(index=False):
        s = sc[key]
        cnt = pool.counts(s, th)
        fp, early, det = cnt.sum(0)
        alarms = 0
        tm = {}
        for c, j in pool.ix.items():
            counts, _, lead = replay(pool.info[c], s[j], th)
            alarms += counts[-1]
            tm.update({(c, t): t0 for t, t0 in zip(pool.info[c][3], lead)})
            case.append((key, c, pool.info[c][-1], len(lead), *counts))
        leads[key] = pd.Series(tm)
        g = np.bincount(pool.patient, weights=ev)
        patient = np.mean(np.bincount(pool.patient, weights=cnt[:, 1])[g > 0] / g[g > 0])
        rows.append(
            [
                key,
                "fixed",
                th,
                fp,
                fp / pool.h,
                early,
                det - early,
                pool.n - det,
                early / pool.n,
                1 - det / pool.n,
                alarms,
                1 - fp / alarms if alarms else np.nan,
                patient,
            ]
        )
        b = weights @ cnt
        boot[key, "fixed"] = np.c_[b[:, 1] / be, 1 - b[:, 2] / be, b[:, 0] / bh]
        curve = pool.curve(s, 1.15 * pool.h)
        a, hi, lo, frac = match(curve, 0.5 * pool.h)
        np.testing.assert_allclose(
            a, (1 - frac) * pool.counts(s, hi).sum(0) + frac * pool.counts(s, lo).sum(0)
        )
        sim = np.array([match(curve, 0.5 * h, u)[0] for h, u in zip(bh, wt)])
        boot[key, "matched"] = np.c_[sim[:, 1] / be, 1 - sim[:, 2] / be, sim[:, 0] / bh]
        fp, early, det = a
        rows.append(
            [
                key,
                "matched",
                None,
                fp,
                fp / pool.h,
                early,
                det - early,
                pool.n - det,
                early / pool.n,
                1 - det / pool.n,
                None,
                None,
                None,
            ]
        )
    d = pd.DataFrame(
        rows,
        columns="model mode threshold fp FPH early late miss TES miss_rate alarms PPV patient_TES".split(),
    )
    d.to_csv(out / "metrics.csv", index=False)
    df = d.set_index(["model", "mode"])
    for (key, mode), sample in boot.items():
        for j, metric in enumerate(["TES", "miss_rate", "FPH"]):
            for ref in [None, A] if key != A else [None]:
                delta = sample[:, j] if ref is None else boot[A, mode][:, j] - sample[:, j]
                value = df.loc[(key, mode), metric]
                est = value if ref is None else df.loc[(A, mode), metric] - value
                interval.append(
                    (
                        key if ref is None else A,
                        "" if ref is None else key,
                        mode,
                        metric,
                        est,
                        *np.quantile(delta, [0.025, 0.975]),
                    )
                )
    pd.DataFrame(interval, columns="model reference mode metric estimate low high".split()).to_csv(
        out / "intervals.csv", index=False
    )
    pd.DataFrame(case, columns="model caseid hours n fp early detected alarms".split()).to_csv(
        out / "cases.csv", index=False
    )
    e = pd.DataFrame(leads)
    assert len(e) == pool.n and not e.isna().any().any()
    e.index.names = ["caseid", "onset"]
    e.to_csv(out / "leads.csv")
    stat = lambda x: np.select([x >= 120, x > 0], ["timely", "late"], "miss")
    tab = pd.crosstab(stat(e[B]), stat(e[A]), rownames=[B], colnames=[A])
    tab.to_csv(out / "transition.csv")
    print(tab)


if __name__ == "__main__":
    run()
