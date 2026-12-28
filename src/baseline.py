"""Training pilot only. Run via sh run.sh pilot. Times in seconds."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from xgboost import XGBClassifier
from analyze import runs
from cohort import SEED

R = Path("results")
OUT = R / "baseline"
MODELS = ["MAP", "LR_MAP", "XGB_ALL", "LR_ALL", "XGB_MAP"]
BUDGET = 0.5


def features(g, t):
    """Only 2s right-edge bins in (t-h,t]. No clinical or outcome columns."""
    assert np.array_equal(g.t, np.arange(2, len(g) * 2 + 1, 2))
    assert np.all((t % 2 == 0) & (t >= 300) & (t <= g.t.max()))
    j = t // 2 - 1
    signals = dict(MAP=g.ART_MBP, SBP=g.ART_SBP, DBP=g.ART_DBP, HR=g.HR, PP=g.ART_SBP - g.ART_DBP)
    f = {}
    for name, series in signals.items():
        v = series.to_numpy(float)
        f[name + "_now"] = v[j]
        for h in (1, 3, 5):
            k = name + "_" + str(h) + "m_"
            off = np.arange(1 - 30 * h, 1)
            y = v[j[:, None] + off]
            finite = np.isfinite(y)
            n = finite.sum(1)
            mean = np.nansum(y, 1) / np.where(n, n, np.nan)
            dy = y - mean[:, None]
            dt = off / 30 - (finite * (off / 30)).sum(1)[:, None] / np.maximum(n, 1)[:, None]
            den = (finite * dt**2).sum(1)
            f[k + "mean"] = mean
            f[k + "min"] = np.where(n, np.where(finite, y, np.inf).min(1), np.nan)
            f[k + "sd"] = np.sqrt(np.nansum(dy**2, 1) / np.where(n, n, np.nan))
            f[k + "slope"] = np.nansum(dt * dy, 1) / np.where(den > 0, den, np.nan)
            if name == "MAP":
                assert finite.all()
                f[k + "under70"] = (y < 70).mean(1)
            else:
                f[k + "missing"] = 1 - n / len(off)
    return pd.DataFrame(f)


def split(ids, has_event, k):
    for i, j in StratifiedKFold(k, shuffle=True, random_state=SEED).split(
        ids, [has_event[c] for c in ids]
    ):
        yield ids[i], ids[j]


def scores(X, y, tr, va):
    preds = {"MAP": -X.MAP_now.to_numpy()[va]}
    for name in MODELS[1:]:
        z = X if name.endswith("ALL") else X.filter(regex="^MAP_")
        if name.startswith("LR"):
            est = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.1, solver="newton-cholesky", max_iter=2000, tol=1e-7),
            )
        else:
            est = XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                min_child_weight=5,
                n_jobs=1,
                tree_method="hist",
                random_state=SEED,
                eval_metric="logloss",
            )
        est.fit(z.iloc[tr], y[tr])
        preds[name] = est.predict_proba(z.iloc[va])[:, 1]
    return preds


def fire(t, score, seg, threshold):
    eligible = np.flatnonzero(score >= threshold)
    prev = -np.inf
    previous_seg = -1
    for i in eligible:
        if seg[i] != previous_seg or t[i] - prev >= 300:
            yield i
            prev = t[i]
            previous_seg = seg[i]


def replay(info, score, th):
    t, seg, nxt, targets, hours = info
    alarms = []
    lead = {}
    for i in fire(t, score, seg, th):
        a = nxt[i]
        if a > 0:
            assert 0 < a - t[i] <= 300 and a not in lead
            lead[a] = a - t[i]
        alarms.append((t[i], a))
    times = [lead.get(a, 0) for a in targets]
    return (
        (
            len(alarms) - len(lead),
            sum(v >= 120 for v in times),
            sum(v > 0 for v in times),
            len(alarms),
        ),
        alarms,
        times,
    )


def select(info, scores):
    pooled = np.concatenate(list(scores.values()))
    thresholds = np.unique(
        np.r_[np.inf, np.quantile(pooled, np.r_[np.linspace(0, 1, 201), np.linspace(0.99, 1, 21)])]
    )
    if len(np.unique(pooled)) < 201:
        thresholds = np.r_[np.unique(pooled), np.inf]
    hours = sum(info[c][-1] for c in scores)

    def options():
        for th in thresholds[::-1]:
            fp = hit = 0
            for c, score in scores.items():
                counts, _, _ = replay(info[c], score, th)
                fp += counts[0]
                hit += counts[1]
                if fp > hours * BUDGET:
                    break
            else:
                yield hit, -fp, th

    hit, neg, th = max(options())
    return th, -neg / hours, hit


def run():
    OUT.mkdir(exist_ok=True)
    w = pd.read_csv(R / "windows.csv")
    sn = pd.read_csv(R / "signals.csv.gz")
    events = pd.read_csv(R / "events.csv")
    cases = pd.read_csv(R / "cases.csv").set_index("caseid")
    pilot = pd.read_csv("data/pilot.csv").set_index("caseid")
    sp = pd.read_csv("data/splits.csv")
    assert len(pilot) == pilot.subjectid.nunique() == 50
    assert set(w.caseid) == set(pilot.index) == set(sn.caseid) == set(cases.index)
    assert set(pilot.subjectid) <= set(sp.query("split=='train'").subjectid)
    assert sp.groupby("subjectid").split.nunique().max() == 1
    ix = w.groupby("caseid").indices
    ids = np.array(sorted(ix))
    info = {}
    parts = []
    for c, g in sn.groupby("caseid"):
        z = w.iloc[ix[c]]
        t = z.t.to_numpy(int)
        assert np.all(np.diff(t) > 0)
        features_c = features(g, t)
        features_c.index = z.index
        parts.append(features_c)
        seg = np.cumsum(g.ART_MBP.isna().to_numpy())[t // 2 - 1]
        ee = events[events.caseid == c]
        targets = ee[ee.primary].onset.to_numpy(int)
        info[c] = (
            t,
            seg,
            z.next_onset.fillna(-1).to_numpy(int),
            targets,
            cases.at[c, "eval_sec"] / 3600,
        )
    X = pd.concat(parts).sort_index()
    y = w.y.to_numpy()
    assert X.index.equals(w.index) and X.shape == (len(w), 80)
    pd.concat([w[["caseid", "t"]], X], axis=1).to_csv(OUT / "features.csv.gz", index=False)
    pd.DataFrame(
        {
            "missing": X.isna().mean(),
            "median_negative": X[y == 0].median(),
            "median_positive": X[y == 1].median(),
        }
    ).to_csv(OUT / "feature_profile.csv")
    entry = lambda ids: np.concatenate([ix[c] for c in ids])
    has = (cases.primary > 0).to_dict()
    rec = []
    alarm = []
    pairs = []
    folds = []
    oof = w[["caseid", "t", "y"]].copy()
    for f, (dev, test) in enumerate(split(ids, has, 5), 1):
        inner = {name: {} for name in MODELS}
        for train, val in split(dev, has, 4):
            assert not set(train) & set(val) and not set(test) & set(train)
            out = scores(X, y, entry(train), entry(val))
            for name in MODELS:
                inner[name].update(
                    zip(val, np.split(out[name], np.cumsum([len(ix[c]) for c in val])[:-1]))
                )
        held = entry(test)
        oof.loc[held, "fold"] = f
        out = scores(X, y, entry(dev), held)
        for name, pred in out.items():
            oof.loc[held, name] = pred
            assert set(inner[name]) == set(dev)
            th, ir, ih = select(info, inner[name])
            folds.append(
                [
                    f,
                    name,
                    th,
                    ir,
                    ih,
                    roc_auc_score(y[held], pred),
                    average_precision_score(y[held], pred),
                ]
            )
            for c in test:
                counts, al, ts = replay(info[c], oof.loc[ix[c], name].to_numpy(), th)
                rec.append([f, c, name, info[c][-1], len(ts), *counts])
                alarm.extend((c, name, t, s if s > 0 else None) for t, s in al)
                pairs.extend((c, name, s, v) for s, v in zip(info[c][3], ts))
    assert not oof.isna().any().any()
    oof.to_csv(OUT / "predictions.csv.gz", index=False)
    folds = pd.DataFrame(
        folds, columns="fold model threshold inner_fph inner_timely auc ap".split()
    )
    folds.to_csv(OUT / "folds.csv", index=False)
    r = pd.DataFrame(rec, columns="fold caseid model hours n false timely detected alarms".split())
    r.to_csv(OUT / "cases.csv", index=False)
    pd.DataFrame(alarm, columns="caseid model t matched_onset".split()).to_csv(
        OUT / "alarms.csv", index=False
    )
    pairs = pd.DataFrame(pairs, columns="caseid model onset lead_seconds".split()).pivot(
        index=["caseid", "onset"], columns="model", values="lead_seconds"
    )
    assert len(pairs) == events.primary.sum() and not pairs.isna().any().any()
    pairs.to_csv(OUT / "event_lead_seconds.csv")
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(ids), size=(2000, len(ids)))
    bs = {}
    res = []
    for name in MODELS:
        u = r[r.model == name].set_index("caseid").loc[ids]
        b = lambda key: u[key].to_numpy()[sample].sum(1)
        bs[name] = np.stack([b("timely") / b("n"), b("false") / b("hours")])
        v = u.sum(numeric_only=True)
        ps = oof[name]
        res.append(
            dict(
                model=name,
                AUROC=roc_auc_score(y, ps),
                AP=average_precision_score(y, ps),
                Brier=brier_score_loss(y, ps) if name != "MAP" else np.nan,
                alarms=v.alarms,
                false=v.false,
                FPH=v.false / v.hours,
                PPV=1 - v.false / v.alarms if v.alarms else np.nan,
                timely=v.timely,
                late=v.detected - v.timely,
                miss=v.n - v.detected,
                TES=v.timely / v.n,
                sensitivity=v.detected / v.n,
                patient_TES=(u.timely / u.n).mean(),
                median_lead_s=pairs.loc[pairs[name] > 0, name].median(),
            )
        )
    result = pd.DataFrame(res).set_index("model")
    result.to_csv(OUT / "metrics.csv")
    ci = []
    for m, n in [
        ("LR_MAP", "MAP"),
        ("XGB_ALL", "MAP"),
        ("XGB_ALL", "LR_MAP"),
        ("XGB_ALL", "LR_ALL"),
        ("XGB_MAP", "LR_MAP"),
    ]:
        for j, key in enumerate(["TES", "FPH"]):
            lo, hi = np.quantile(bs[m][j] - bs[n][j], [0.025, 0.975])
            ci.append([m, n, key, result.loc[m, key] - result.loc[n, key], lo, hi])
    pd.DataFrame(ci, columns="model reference metric delta lo hi".split()).to_csv(
        OUT / "paired_ci.csv", index=False
    )
    print(result.round(4).to_string())
    print(folds.groupby("model")[["auc", "ap"]].mean())


if __name__ == "__main__":
    run()
