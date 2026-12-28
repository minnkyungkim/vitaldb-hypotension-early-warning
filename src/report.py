from pathlib import Path
import pandas as pd
import numpy as np
from analyze import detect

r = Path("results")
c = pd.read_csv(r / "cases.csv")
e = pd.read_csv(r / "events.csv")
s = pd.read_csv(r / "signals.csv.gz")
w = pd.read_csv(r / "windows.csv")
q = pd.read_csv(r / "quality.csv")
a = pd.read_csv("data/pilot.csv")
assert len(c) == 50 and c.valid_sec.min() > 0 and c.events.sum() == len(e)
assert (e.low_seconds >= 60).all() and (e.confirmed - e.onset == 58).all()
assert c.primary.sum() == e.primary.sum() and w.y.sum() == c.positive.sum()
for i, x in s.groupby("caseid"):
    z = x.ART_MBP.to_numpy()
    for row in e[e.caseid == i].itertuples():
        j = row.onset // 2 - 1
        assert (z[j : j + 30] < 65).all() and z[j - 1] >= 65
    time = w[w.caseid == i]
    o = e[e.caseid == i].onset.to_numpy()
    for t, y in zip(time.t, time.y):
        assert y == np.any((o > t) & (o <= t + 300))
ac = a.merge(c)
ac["op_min"] = ac.op_sec / 60
ac["event_any"] = ac.events > 0
ac.groupby("event_any")[
    ["age", "bmi", "op_min", "median_map", "preop_htn", "preop_dm", "emop"]
].agg(["count", "median", "mean"]).to_csv(r / "by_event.csv")
a.describe(include="all").T.assign(missing=a.isna().sum()).to_csv(r / "clinical.csv")
summary = q.groupby("signal").sum(numeric_only=True).drop(columns="caseid")
summary["valid_pct"] = summary.valid / summary.bins * 100
summary.to_csv(r / "signal_summary.csv")
print(ac.groupby("event_any")[["op_min", "age", "median_map"]].median(), a.isna().sum())
print(s.ART_MBP.describe(), summary.valid_pct)
print(c.events.value_counts(), e.groupby("primary").censored.sum())
print("cases per horizon", len(e[e.primary]), len(w), w.y.mean())


def tab(df):
    return df.to_html(index=False, border=0, classes="grid", float_format=lambda n: f"{n:,.1f}")


def med(v):
    return f"{v.median():.1f} ({v.quantile(0.25):.1f}–{v.quantile(0.75):.1f})"


by = []
for name, g in [("All", ac), ("No events", ac[~ac.event_any]), ("With events", ac[ac.event_any])]:
    by.append([name, len(g), med(g.age), med(g.op_min), med(g.median_map)])
b = tab(
    pd.DataFrame(
        by, columns=["Group", "Operations", "Age (years)", "Duration (min)", "Median MAP per operation (mmHg)"]
    )
)
v = tab(
    summary.reset_index()[
        ["signal", "observed", "empty", "invalid", "filled", "valid_pct"]
    ].set_axis(["Signal", "Valid raw bins", "Empty bins", "Out of range", "Filled", "Final valid (%)"], axis=1)
)
cases = tab(
    c[
        [
            "caseid",
            "op_sec",
            "map_coverage",
            "events",
            "primary",
            "no_fill_events",
            "windows",
            "positive",
        ]
    ]
    .assign(op_sec=c.op_sec / 60, map_coverage=c.map_coverage * 100)
    .set_axis(
        [
            "Case ID",
            "Time (min)",
            "MAP (%)",
            "All events",
            "Primary",
            "Events without filling",
            "Prediction times",
            "Positive",
        ],
        axis=1,
    )
)
sig = {int(i): g.ART_MBP.tolist() for i, g in s.groupby("caseid")}
import json

data = json.dumps(sig, separators=(",", ":")).replace("NaN", "null")
ev = e.to_json(orient="records")
html = Path(__file__).with_name("template.html").read_text()
for key, value in dict(
    data=data,
    events=ev,
    summary=b,
    quality=v,
    cases=cases,
    all=len(e),
    n=c.events.gt(0).sum(),
    primary=e.primary.sum(),
    np=c.primary.gt(0).sum(),
    hours=round(c.valid_sec.sum() / 3600, 1),
    pct=round(c.valid_sec.sum() / c.op_sec.sum() * 100, 2),
    total=round(c.op_sec.sum() / 3600, 1),
    low=med(e.low_seconds),
    nadir=med(e.nadir),
    censored=e.censored.sum(),
    nofill=c.no_fill_events.sum(),
    pos=w.y.sum(),
    win=f"{len(w):,}",
    rate=round(w.y.mean() * 100, 2),
    top=c.events.nlargest(2).sum(),
    eval=round(c.eval_sec.sum() / 3600, 1),
).items():
    html = html.replace("@@" + key + "@@", str(value))
assert "@@" not in html
(r / "EDA.html").write_text(html)
