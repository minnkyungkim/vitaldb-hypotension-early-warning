from baseline import features
from analyze import align, detect, labels
from cohort import *
from concurrent.futures import ProcessPoolExecutor

D = Path("data/expanded")
O = Path("results/expanded")


def one(p):
    c, sub, fold, start, stop = p
    vals = {}
    for name in NAMES:
        d = read(RAW / "tracks" / f"{c}_{name}.csv.gz")
        assert list(d.columns) == ["Time", "Solar8000/" + name], c
        lo, hi = {
            "ART_MBP": (20, 200),
            "ART_SBP": (30, 300),
            "ART_DBP": (10, 200),
            "HR": (20, 250),
        }[name]
        vals[name] = align(d.Time, d.iloc[:, 1], start, stop, lo, hi)[0]
    x = vals["ART_MBP"]
    events, segs, blocked = detect(x)
    rows = labels(events, segs, blocked)
    targets = [e["onset"] for e in events if e["primary"]]
    sec = sum(max(0, b - a - 660) for a, b in segs)
    meta = (c, sub, fold, int(np.isfinite(x).sum()), sec, len(rows), len(events), len(targets))
    if not rows:
        return meta, targets, None
    t = np.array([r[0] for r in rows])
    g = pd.DataFrame(dict(t=np.arange(1, len(x) + 1) * 2, **vals))
    F = features(g, t).astype("float32")
    F.insert(0, "next", np.array([r[2] or -1 for r in rows], int))
    F.insert(0, "segment", np.cumsum(np.isnan(x))[t // 2 - 1])
    F.insert(0, "t", t)
    F.insert(0, "caseid", c)
    return meta, targets, F


if __name__ == "__main__":
    O.mkdir(exist_ok=True, parents=True)
    sp = pd.read_csv("data/splits.csv")
    assert sp.groupby("subjectid").split.nunique().max() == 1
    d = sp.query("split != 'test'").merge(
        read(RAW / "cases.csv.gz")[["caseid", "opstart", "opend"]], on="caseid", validate="1:1"
    )
    assert len(d) == 3097
    with ProcessPoolExecutor(4) as pool:
        for name, g in d.groupby("split", sort=False):
            print(name, len(g), flush=True)
            meta = []
            ev = []
            parts = []
            for m, t, f in pool.map(one, g.itertuples(index=False, name=None), chunksize=6):
                meta.append(m)
                ev.extend((m[0], on) for on in t)
                if f is not None:
                    parts.append(f)
            z = pd.DataFrame(
                meta, columns="caseid subjectid split valid_bins sec n all_events primary".split()
            )
            print(z.sum(numeric_only=True), len(parts), flush=True)
            z.to_csv(O / (name + "_cases.csv"), index=False)
            pd.DataFrame(ev, columns=["caseid", "onset"]).to_csv(
                O / (name + "_events.csv"), index=False
            )
            v = pd.concat(parts, ignore_index=True)
            assert (
                (v.t % 30 == 0).all()
                and len(v) == z.n.sum()
                and (z.loc[z.n == 0, "primary"] == 0).all()
            )
            np.savez(
                D / (name + ".npz"),
                X=v.iloc[:, 4:].to_numpy(),
                cols=np.array(v.columns[4:], dtype=str),
                index=v.iloc[:, :4].to_numpy(),
            )
