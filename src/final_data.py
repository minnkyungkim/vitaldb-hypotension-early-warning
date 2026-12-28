from expand_data import *

if __name__ == "__main__":
    O.mkdir(exist_ok=True, parents=True)
    sp = pd.read_csv("data/splits.csv")
    assert sp.groupby("subjectid").split.nunique().max() == 1
    d = sp.query("split == 'test'").merge(
        read(RAW / "cases.csv.gz")[["caseid", "opstart", "opend"]], on="caseid", validate="1:1"
    )
    assert len(d) == 557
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
