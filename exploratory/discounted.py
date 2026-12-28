"""Exploratory analysis on the previously examined internal test cohort. Run via sh run.sh explore."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
import joblib
from mh_eval import Pool, match, select, replay, SEED
from frailty_fit import quadrature, landmarks, exposure, history_ll, cuts
from final_scores import read

OUT = Path("results/exploratory/discounted")
HALVES = [5, 10, 20, 30, 60, 120]
BASE = [
    "MAP",
    "full_LR_any",
    "full_XGB_any",
    "Multi",
    "DT_any",
    "Marginal_any",
    "Adaptive_any",
    "Preop7_any",
    "TA_any",
    "TVC_any",
]
A = "Adaptive_any"
B = "DT_any"


def name(h):
    return f"DAF_{h}"


def update(pool, raw, h, m, w):
    """Exponential power likelihood, prior untouched. Decay starts at verification."""
    if not h > 0:
        raise ValueError("Half-life must be positive")
    mask = landmarks(pool.i)
    a, b = exposure(raw, pool.i)
    inc = history_ll(a, b, m)
    H = -np.log1p(-raw.astype(float)).sum(1)
    result = np.empty(len(raw))
    effective = np.empty(len(raw))
    for js in pool.ix.values():
        t = pool.i[js, 1]
        assert (np.diff(t) > 0).all()
        hist = js[mask[js]]
        # Five minutes for onset plus one minute for event confirmation.
        ver = pool.i[hist, 1] + 360
        acc = np.zeros((len(hist) + 1, len(m)))
        size = np.zeros(len(hist) + 1)
        for r, j in enumerate(hist):
            factor = np.exp2(-(ver[r] - ver[r - 1]) / (60 * h)) if r else 0
            acc[r + 1] = inc[j] + acc[r] * factor
            size[r + 1] = 1 + size[r] * factor
        k = np.searchsorted(ver, t, side="right")
        age = t - np.r_[0, ver][k]
        assert (age >= 0).all()
        decay = np.exp2(-age / (60 * h))
        effective[js] = size[k] * decay
        p = softmax(w + acc[k] * decay[:, None], axis=1)
        result[js] = 1 - (np.exp(-H[js, None] * m) * p).sum(1)
        # Check against direct summation, including the first and last ticks.
        for z in {0, len(js) // 2, len(js) - 1}:
            ok = ver <= t[z]
            weights = np.exp2(-(t[z] - ver[ok]) / (60 * h))
            post = softmax(w + weights @ inc[hist[ok]])
            assert abs(result[js[z]] - (1 - np.exp(-H[js[z]] * m) @ post)) < 1e-11
    return result, effective


def getraw(pool):
    dataset = np.load("data/expanded/test.npz")
    cols, edges, models = joblib.load("data/survival/hazard.joblib")
    np.testing.assert_array_equal(dataset["index"], pool.i)
    np.testing.assert_array_equal(cols, dataset["cols"])
    np.testing.assert_array_equal(edges, cuts)
    X = dataset["X"]
    return np.column_stack([model.predict_proba(X)[:, 1] for model in models])


def scores(pool, raw, original, m, w):
    ans = {}
    base, count = update(pool, raw, np.inf, m, w)
    np.testing.assert_allclose(base, original, atol=1e-11, rtol=0)
    for h in HALVES:
        pred, weight = update(pool, raw, h, m, w)
        assert (weight <= count + 1e-10).all()
        np.testing.assert_allclose(pred[count == 0], base[count == 0], atol=1e-12)
        ans[name(h)] = pred
    return ans


def metric(cnt, pool):
    f, e, d = cnt
    return [f / pool.h, e / pool.n, 1 - d / pool.n]


def evaluate(pool, which, sc, thresholds, bootstrap):
    n = pool.patient.max() + 1
    wt = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, 2000)
    hrs = wt @ np.bincount(pool.patient, weights=pool.meta.sec) / 3600
    nev = wt @ np.bincount(pool.patient, weights=pool.meta.primary)
    assert min(nev) > 0
    rows = []
    boots = {}
    for key, s in sc.items():
        cut = thresholds[key]
        c = pool.counts(s, cut)
        rows.append([which, key, "fixed", cut, *metric(c.sum(0), pool)])
        curve = pool.curve(s, 1.2 * pool.h)
        for target in [0.25, 0.5, 0.75]:
            cnt, hi, lo, frac = match(curve, target * pool.h)
            np.testing.assert_allclose(
                cnt,
                (1 - frac) * pool.counts(s, hi).sum(0) + frac * pool.counts(s, lo).sum(0),
                atol=1e-7,
            )
            rows.append([which, key, str(target), np.nan, *metric(cnt, pool)])
        if key in bootstrap:
            cs = np.array([match(curve, 0.5 * hr, x)[0] for hr, x in zip(hrs, wt)])
            boots[key] = np.c_[cs[:, 1] / nev, 1 - cs[:, 2] / nev]
    df = pd.DataFrame(rows, columns="cohort model mode threshold fph timely miss".split())
    df.to_csv(OUT / (which + ".csv"), index=False)
    tab = df.query("mode=='0.5'").set_index("model")
    print(which, tab[["timely", "miss"]].round(5).to_string(), flush=True)
    return tab, boots


def ci(tab, boot, chosen, split):
    rows = []
    for key in boot:
        if key == chosen:
            continue
        for j, y in enumerate(["timely", "miss"]):
            rows.append(
                [
                    split,
                    chosen,
                    key,
                    y,
                    tab.at[chosen, y] - tab.at[key, y],
                    *np.quantile(boot[chosen][:, j] - boot[key][:, j], [0.025, 0.975]),
                ]
            )
    return rows


def missed(pool, sc, th):
    leads = read("final/leads.csv").set_index(["caseid", "onset"])
    groups = pd.DataFrame(pool.i).groupby([0, 3]).indices
    focus = [
        z for z, r in leads.iterrows() if r[B] > 0 and r[A] == 0 and sc[A][groups[z]].max() < th[A]
    ]
    assert len(focus) == 85
    checks = []
    for key in [A, name(30)]:
        for ck in [A, name(30)]:
            s = sc[key]
            lead = {}
            for c, j in pool.ix.items():
                _, _, ls = replay(pool.info[c], s[j], th[ck])
                lead.update({(c, t): v for t, v in zip(pool.info[c][3], ls)})
            focuslead = np.array([lead[z] for z in focus])
            f, e, d = pool.counts(s, th[ck]).sum(0)
            checks.append(
                [
                    key,
                    th[ck],
                    sum(focuslead >= 120),
                    sum(focuslead > 0),
                    e,
                    pool.n - d,
                    f,
                    f / pool.h,
                ]
            )
    pd.DataFrame(
        checks, columns="score threshold timely85 detected85 timely579 missed579 fp fph".split()
    ).to_csv(OUT / "crosscheck.csv", index=False)
    out = []
    for key in [B, "Marginal_any", A] + [name(h) for h in HALVES]:
        s = sc[key]
        v = {}
        for c, j in pool.ix.items():
            _, _, ls = replay(pool.info[c], s[j], th[key])
            v.update({(c, t): l for t, l in zip(pool.info[c][3], ls)})
        arr = np.array([v[z] for z in leads.index])
        if key in leads:
            np.testing.assert_array_equal(arr, leads[key])
        old = leads[A].values
        peaks = np.array([s[groups[z]].max() for z in focus])
        new = np.array([v[z] for z in focus])
        out.append(
            [
                key,
                th[key],
                np.median(peaks),
                sum(peaks >= th[key]),
                sum(new >= 120),
                sum(new > 0),
                sum((old == 0) & (arr > 0)),
                sum((old > 0) & (arr == 0)),
                sum((old < 120) & (arr >= 120)),
                sum((old >= 120) & (arr < 120)),
            ]
        )
    pd.DataFrame(
        out,
        columns="model threshold median_peak85 crossed85 timely85 detected85 gained579 lost579 newly_timely579 no_longer_timely579".split(),
    ).to_csv(OUT / "switches.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fit = read("frailty/parameters.csv").set_index("kind").loc["frailty"]
    m, w = quadrature(fit.alpha, fit.sigma, 81)
    cal, dev = Pool("threshold"), Pool("tune")
    raw = np.load("data/survival/raw.npy")
    n = len(cal.i)
    orig = np.load("data/frailty/scores.npz")[A]
    sc0 = scores(cal, raw[:n], orig[:n], m, w)
    sc1 = scores(dev, raw[n:], orig[n:], m, w)
    cuts_dev = {}
    pol = []
    for k, s in sc0.items():
        v, f, e = select(cal.info, cal.split(s))
        cuts_dev[k] = v
        pol.append([k, v, f, e])
    pd.DataFrame(pol, columns=["model", "cutoff", "cal_fph", "cal_timely_n"]).to_csv(
        OUT / "thresholds.csv", index=False
    )
    hist = read("time_effects/metrics.csv")
    d0 = hist.query("mode=='match_0.5'").set_index("model")
    sc1[A] = orig[n:]
    cuts_dev[A] = hist.query("mode=='fixed' and model==@A").low_cut.item()
    devtab, _ = evaluate(dev, "development", sc1, cuts_dev, [])
    np.testing.assert_allclose(
        devtab.loc[A, ["timely", "miss"]].to_numpy(float),
        d0.loc[A, ["TES", "miss_rate"]].to_numpy(float),
    )
    candidates = devtab.drop(A)
    ok = candidates[candidates.miss <= devtab.at[A, "miss"]]
    if len(ok):
        chosen = ok.sort_values(["timely", "miss"], ascending=[False, True]).index[0]
        reason = "highest timely rate among discounts with no higher development miss rate"
    else:
        chosen = candidates.sort_values(["miss", "timely"], ascending=[True, False]).index[0]
        reason = "no eligible discount; lowest miss rate shown for exploration only"
    (OUT / "choice.txt").write_text(chosen + " | " + reason + "\n")
    print(chosen, reason, flush=True)
    # The test cohort informed the hypothesis. This replay is exploratory.
    test = Pool("test")
    assert not (set(test.meta.subjectid) & (set(dev.meta.subjectid) | set(cal.meta.subjectid)))
    orig = np.load("data/final/scores.npz")
    sc = {k: orig[k] for k in BASE}
    sc.update(scores(test, getraw(test), orig[A], m, w))
    th = read("final/locked.csv").set_index("model").threshold.to_dict()
    th.update(cuts_dev)
    assert th[A] == read("final/locked.csv").set_index("model").at[A, "threshold"]
    ref, boot = evaluate(
        test, "replay", sc, th, [chosen, A, B, "full_XGB_any", "Preop7_any", "TA_any"]
    )
    prev = read("final/metrics.csv").query("mode=='matched'").set_index("model")
    np.testing.assert_allclose(
        ref.loc[BASE, ["timely", "miss"]], prev.loc[BASE, ["TES", "miss_rate"]], atol=1e-10
    )
    pd.DataFrame(
        ci(ref, boot, chosen, "replay"),
        columns="split model reference metric delta low high".split(),
    ).to_csv(OUT / "paired.csv", index=False)
    missed(test, sc, th)
    print("All checks passed.")
