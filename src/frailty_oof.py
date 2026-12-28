"""Cross-fit the conditional hazard offsets by patient."""

from survival_fit import D, S, O, dataset, times, risk, cuts
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
import joblib

F = D.parent / "frailty"
R = O.parent / "frailty"


def landmarks(idx):
    use = np.zeros(len(idx), bool)
    last = {}
    for j, (case, t) in enumerate(idx[:, :2]):
        if t >= last.get(case, -300) + 300:
            use[j] = True
            last[case] = t
    return use


def run():
    F.mkdir(exist_ok=True)
    R.mkdir(exist_ok=True)
    X, i, cols = dataset("train")
    meta = pd.read_csv(O / "train_cases.csv").set_index("caseid")
    ids = meta.loc[i[:, 0], "subjectid"].to_numpy()
    mask = landmarks(i)
    names, est = joblib.load(D / "full_XGB_any.joblib")
    assert np.array_equal(cols, names)
    dt = times(i)
    pred = np.full((len(i), len(cuts)), np.nan)
    folds = np.full(len(i), -1)
    for f, (a, b) in enumerate(GroupKFold(5).split(X, groups=ids)):
        assert not set(ids[a]) & set(ids[b])
        folds[b] = f
        q = b[mask[b]]
        for k, (l, u) in enumerate(zip(np.r_[0, cuts[:-1]], cuts)):
            at, y = risk(dt[a], l, u)
            model = clone(est).fit(X[a[at]], y)
            pred[q, k] = model.predict_proba(X[q])[:, 1]
            print(f, u, flush=True)
        np.savez(F / "oof.npz", p=pred[mask], i=i[mask], ids=ids[mask], fold=folds[mask])
    assert np.isfinite(pred[mask]).all()


if __name__ == "__main__":
    run()
