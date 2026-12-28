from cohort import *
import sys


def manifest():
    sp = pd.read_csv("data/splits.csv")
    assert sp.groupby("subjectid").split.nunique().max() == 1
    train = sp[sp.split.isin(["test"])]
    assert len(train) == 557
    tr = read(RAW / "trks.csv.gz")
    tr = tr[tr.caseid.isin(train.caseid) & tr.tname.isin(["Solar8000/" + n for n in NAMES])].copy()
    tr["signal"] = tr.tname.str.split("/").str[-1]
    assert not tr.duplicated(["caseid", "signal"]).any()
    return tr


if __name__ == "__main__":
    Path("data/expanded").mkdir(parents=True, exist_ok=True)
    Path("data/final").mkdir(parents=True, exist_ok=True)
    t = manifest()
    print(t.signal.value_counts(), flush=True)
    t.to_csv("data/final/manifest.csv", index=False)
    rows = []
    for r in t.itertuples():
        assert re.fullmatch("[a-f0-9]{40}", r.tid)
        path = RAW / "tracks" / f"{int(r.caseid)}_{r.signal}.csv.gz"
        if not path.exists() or not path.stat().st_size:
            rows.append(f'url = "{BASE + r.tid}"\noutput = "{path}"\n')
    print("remaining", len(rows), flush=True)
    if rows and "--download" in sys.argv:
        subprocess.run(
            [
                "curl",
                "-fsS",
                "--remove-on-error",
                "--max-time",
                "60",
                "--retry",
                "2",
                "--parallel",
                "--parallel-max",
                "10",
                "--config",
                "-",
            ],
            input="".join(rows),
            text=True,
            check=True,
        )
