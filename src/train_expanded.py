"""Compare allocation sizes and horizons, without touching locked test patients."""

from expand_data import D, O
from baseline import *
from joblib import dump


def target(idx):
    lead = idx[:, 3] - idx[:, 1]
    assert (lead <= 300).all() and ((lead > 0) == (idx[:, 3] > 0)).all()
    return np.where(lead >= 120, 2, (lead > 0).astype(int))


def dataset(name):
    with np.load(D / (name + ".npz")) as f:
        return f["X"], f["index"], f["cols"]


def run_models():
    X, idx, cols = dataset("train")
    v, vi, vc = dataset("threshold")
    z, zi, zc = dataset("tune")
    assert np.array_equal(cols, vc) and np.array_equal(vc, zc)
    pilot = pd.read_csv("data/pilot.csv")
    assert np.isin(idx[:, 0], pilot.caseid).sum() == 12810
    assert np.array_equal(
        np.load(D / "train.npz")["cols"][:16], cols[np.char.startswith(cols, "MAP_")]
    )
    names = ["train", "threshold", "tune"]
    cohort = [pd.read_csv(O / (name + "_cases.csv")) for name in names]
    assert pd.concat(cohort).groupby("subjectid").split.nunique().max() == 1
    print("none imminent timely", flush=True)
    for n, i in zip(names, [idx, vi, zi]):
        print(n, np.bincount(target(i)), flush=True)
    prediction = {"MAP": -np.r_[v[:, 0], z[:, 0]]}
    Y = target(idx)
    for size, mask in [
        ("pilot", np.isin(idx[:, 0], pilot.caseid)),
        ("full", np.ones(len(X), bool)),
    ]:
        for algorithm, k in [("LR", 16), ("XGB", 80), ("XGBmap", 16)]:
            if algorithm == "XGBmap" and size == "pilot":
                continue
            for task in ["any", "early"]:
                if task == "early" and size == "pilot":
                    continue
                key = f"{size}_{algorithm}_{task}"
                labels = Y[mask] if task == "early" else (Y[mask] > 0).astype(int)
                if algorithm == "LR":
                    est = make_pipeline(
                        SimpleImputer(strategy="median"),
                        StandardScaler(),
                        LogisticRegression(
                            C=0.1, solver="newton-cholesky", max_iter=2000, tol=1e-7
                        ),
                    )
                else:
                    est = XGBClassifier(
                        n_estimators=100,
                        max_depth=3,
                        learning_rate=0.05,
                        min_child_weight=5,
                        n_jobs=3,
                        tree_method="hist",
                        random_state=SEED,
                        eval_metric="mlogloss" if task == "early" else "logloss",
                    )
                est.fit(X[mask, :k], labels)
                prediction[key] = np.concatenate(
                    [est.predict_proba(a[:, :k])[:, -1] for a in (v, z)]
                )
                dump((cols[:k], est), D / (key + ".joblib"))
                print(key, flush=True)
    np.savez(D / "scores.npz", **prediction)


if __name__ == "__main__":
    run_models()
