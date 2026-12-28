"""Two cumulative horizons. Patient OOF scores for weight selection only."""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
from train_expanded import D, O, dataset, target

M = D.parent / "multi"
R = O.parent / "multi"


def outcomes(i):
    dt = i[:, 3] - i[:, 1]
    return np.column_stack(((dt > 0) & (dt <= 120), target(i) > 0)).astype(int)


def fit():
    M.mkdir(exist_ok=True)
    R.mkdir(exist_ok=True)
    X, i, cols = dataset("train")
    meta = pd.read_csv(O / "train_cases.csv").set_index("caseid")
    ids = meta.loc[i[:, 0], "subjectid"].to_numpy()
    names, five = joblib.load(D / "full_XGB_any.joblib")
    assert np.array_equal(names, cols)
    y = outcomes(i)
    print(y.sum(0), flush=True)
    two = clone(five).fit(X, y[:, 0])
    joblib.dump((names, two), M / "two.joblib")
    cache = np.load(D / "scores.npz")["full_XGB_any"]
    offset = 0
    for part in ["threshold", "tune"]:
        v, _, vc = dataset(part)
        assert np.array_equal(vc, cols)
        p = np.column_stack([model.predict_proba(v)[:, 1] for model in [two, five]])
        np.testing.assert_array_equal(p[:, 1], cache[offset : offset + len(v)])
        np.save(M / (part + ".npy"), p)
        offset += len(v)
    oof = np.full(y.shape, np.nan)
    fold = np.full(len(y), -1)
    for f, (a, b) in enumerate(GroupKFold(5).split(X, groups=ids)):
        assert not set(ids[a]) & set(ids[b])
        fold[b] = f
        for k in range(2):
            est = clone(five).fit(X[a], y[a, k])
            oof[b, k] = est.predict_proba(X[b])[:, 1]
        print(f, flush=True)
    assert np.isfinite(oof).all()
    np.savez(M / "oof.npz", p=oof, fold=fold)


if __name__ == "__main__":
    fit()
