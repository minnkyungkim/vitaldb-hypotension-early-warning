"""Prepare metadata and a deterministic training-only numeric signal download."""

from pathlib import Path
import subprocess, re
import numpy as np
import pandas as pd

RAW = Path("data/raw")
BASE = "https://api.vitaldb.net/"
SEED = 20261228
NAMES = ["ART_MBP", "ART_SBP", "ART_DBP", "HR"]


def fetch(url, path):
    if path.exists():
        return
    tmp = path.with_suffix(".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "75", url, "-o", str(tmp)], check=True
    )
    tmp.replace(path)


def read(path):
    with path.open("rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    return pd.read_csv(path, compression="gzip" if gz else None)


def prepare(download=False):
    (RAW / "tracks").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    for k in ("cases", "trks"):
        fetch(BASE + k, RAW / (k + ".csv.gz"))
    c = read(RAW / "cases.csv.gz")
    t = read(RAW / "trks.csv.gz")
    t = t[t.tname.isin(["Solar8000/" + n for n in NAMES])].copy()
    t["signal"] = t.tname.str.split("/").str[-1]
    flow = []
    for key, mask in [
        ("all", c.caseid.notna()),
        ("adult", c.age >= 18),
        ("general", c.ane_type == "General"),
        ("op_time", (c.opstart >= 0) & (c.opend > c.opstart) & (c.opend <= c.caseend)),
        ("map_track", c.caseid.isin(t[t.signal == "ART_MBP"].caseid)),
    ]:
        c = c.loc[mask.reindex(c.index)]
        flow.append([key, len(c), c.subjectid.nunique()])
    assert c.caseid.is_unique and c.subjectid.notna().all()
    ids = np.random.default_rng(SEED).permutation(sorted(c.subjectid.unique()))
    splits = dict(
        zip(
            ids,
            np.repeat(
                ["train", "tune", "threshold", "test"],
                np.diff(np.rint(np.array([0, 0.60, 0.75, 0.85, 1]) * len(ids)).astype(int)),
            ),
        )
    )
    c = c.copy()
    c["split"] = c.subjectid.map(splits)
    assert c.groupby("subjectid").split.nunique().max() == 1
    c[["caseid", "subjectid", "split"]].to_csv("data/splits.csv", index=False)
    a = c[c.split == "train"].sort_values("caseid")
    draw = a.sample(frac=1, random_state=SEED)
    draw.head(50)[["caseid", "subjectid"]].to_csv("data/initial_draw.csv", index=False)
    import concurrent.futures

    def run(r):
        assert re.fullmatch("[a-f0-9]{40}", r.tid)
        path = RAW / "tracks" / f"{r.caseid}_{r.signal}.csv.gz"
        if download:
            fetch(BASE + r.tid, path)
        if not path.exists():
            raise FileNotFoundError("Use cohort.py --download")

    screened = []
    chosen = []
    while len(chosen) < 50:
        chunk = draw.iloc[len(screened) : len(screened) + 50 - len(chosen)]
        if chunk.empty:
            raise ValueError("Insufficient records")
        m = t[t.caseid.isin(chunk.caseid)]
        assert not m.duplicated(["caseid", "signal"]).any()
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            list(pool.map(run, m.itertuples()))
        for row in chunk.itertuples():
            x = read(RAW / "tracks" / f"{row.caseid}_ART_MBP.csv.gz")
            intra = x[(x.Time > row.opstart) & (x.Time <= row.opend)]
            valid = intra.iloc[:, 1].between(20, 200).any()
            screened.append([row.caseid, len(intra), bool(valid)])
            if valid:
                chosen.append(row.caseid)
    p = a[a.caseid.isin(chosen)]
    assert len(p) == 50 and p.subjectid.nunique() == 50
    cols = "caseid subjectid opstart opend age sex bmi asa emop preop_htn preop_dm".split()
    p[cols].to_csv("data/pilot.csv", index=False)
    pd.DataFrame(screened, columns=["caseid", "intra_samples", "included"]).to_csv(
        "results/screening.csv", index=False
    )
    flow.extend(
        [
            ["train", len(a), a.subjectid.nunique()],
            ["screened", len(screened), draw.head(len(screened)).subjectid.nunique()],
            ["pilot", len(p), p.subjectid.nunique()],
        ]
    )
    print(flow)
    pd.DataFrame(flow, columns=["step", "cases", "patients"]).to_csv(
        "results/flow.csv", index=False
    )
    t[t.caseid.isin(draw.head(len(screened)).caseid)].to_csv("data/manifest.csv", index=False)


if __name__ == "__main__":
    import sys

    prepare("--download" in sys.argv)
