"""All times in seconds. Onsets are right-edge timestamps of first low bins."""

from cohort import RAW, NAMES, read
import pandas as pd
import numpy as np
from pathlib import Path


def align(t, v, start, stop, lo, hi, fill=4):
    # Last measurement of each (t-2,t] bin. Keep invalid observations as barriers.
    n = int((stop - start) // 2)
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    ok = (t > start) & (t <= start + n * 2)
    d = pd.DataFrame(dict(t=t[ok], v=v[ok])).sort_values("t", kind="stable")
    d["bin"] = np.ceil((d.t - start) / 2).astype(int) - 1
    raw = d.drop_duplicates("bin", keep="last").set_index("bin").v.reindex(range(n))
    valid = raw.between(lo, hi)
    z = raw.where(valid)
    if fill:
        z = z.groupby((raw.notna() & ~valid).cumsum()).ffill(limit=fill // 2)
    return z.to_numpy(), dict(
        samples=len(d),
        duplicates=int(d.t.duplicated().sum()),
        empty=int(raw.isna().sum()),
        invalid=int((raw.notna() & ~valid).sum()),
        filled=int((~valid & z.notna()).sum()),
        observed=int(valid.sum()),
    )


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def detect(x):
    """Recover after 30 normal bins. Left-censored lows are excluded until recovery."""
    x = np.asarray(x, float)
    events = []
    segments = []
    blocked = np.zeros(len(x), bool)
    for l, r in runs(np.isfinite(x)):
        a = 2 * l
        b = 2 * r
        segments.append((a, b))
        ready = x[l] >= 65
        low = normal = 0
        event = None
        for i in range(l, r):
            low = low + 1 if x[i] < 65 else 0
            normal = normal + 1 if x[i] >= 65 else 0
            if ready and low == 30:
                j = i - 29
                event = dict(
                    onset=2 * (j + 1),
                    confirmed=2 * (i + 1),
                    segment_start=a,
                    segment_end=b,
                    primary=bool(a + 600 <= 2 * (j + 1) <= b - 360),
                )
                events.append(event)
                ready = False
            if not ready and normal == 30:
                if event is not None:
                    event.update(end=2 * (i - 28), censored=False)
                ready = True
                event = None
            blocked[i] = not ready or x[i] < 65
        if event is not None:
            event.update(end=b + 2, censored=True)
    for e in events:
        w = x[e["onset"] // 2 - 1 : e["end"] // 2 - 1]
        e.update(low_seconds=2 * int((w < 65).sum()), nadir=float(w.min()), span_seconds=len(w) * 2)
        if e["censored"]:
            e["end"] = None
    return events, segments, blocked


def labels(events, segments, blocked):
    # Return risk set at 30 s ticks. Future information is used only for labels and observability.
    starts = np.array([e["onset"] for e in events], int)
    rows = []
    for a, b in segments:
        for t in range(((a + 300 + 29) // 30) * 30, b - 360 + 1, 30):
            if blocked[t // 2 - 1]:
                continue
            i = starts.searchsorted(t, side="right")
            target = int(i < len(starts) and starts[i] <= t + 300)
            rows.append((t, target, starts[i] if target else None))
    return rows


def analyze():
    pilot = read(Path("data/pilot.csv"))
    splits = read(Path("data/splits.csv"))
    assert (
        len(pilot) == 50
        and pilot.caseid.is_unique
        and set(pilot.caseid) <= set(splits.query("split=='train'").caseid)
    )
    assert splits.groupby("subjectid").split.nunique().max() == 1
    cases = []
    all_events = []
    windows = []
    quality = []
    series = []
    for p in pilot.itertuples():
        z = {}
        for name in NAMES:
            d = read(RAW / "tracks" / f"{p.caseid}_{name}.csv.gz")
            assert list(d.columns) == ["Time", "Solar8000/" + name]
            hi, lo = {
                "ART_MBP": (200, 20),
                "ART_SBP": (300, 30),
                "ART_DBP": (200, 10),
                "HR": (250, 20),
            }[name]
            z[name], q = align(d.Time, d.iloc[:, 1], p.opstart, p.opend, lo, hi)
            quality.append(
                dict(
                    caseid=p.caseid,
                    signal=name,
                    bins=len(z[name]),
                    valid=np.isfinite(z[name]).sum(),
                    **q,
                )
            )
            if name == "ART_MBP":
                unfilled = align(d.Time, d.iloc[:, 1], p.opstart, p.opend, lo, hi, 0)[0]
        x = z["ART_MBP"]
        ok = np.isfinite(x)
        events, segs, blocked = detect(x)
        rows = labels(events, segs, blocked)
        nprimary = sum(e["primary"] for e in events)
        cases.append(
            dict(
                caseid=p.caseid,
                op_sec=p.opend - p.opstart,
                valid_sec=ok.sum() * 2,
                map_coverage=ok.mean(),
                median_map=np.nanmedian(x) if ok.any() else np.nan,
                low_sec=2 * (x < 65).sum(),
                segments=len(segs),
                events=len(events),
                primary=nprimary,
                no_fill_events=len(detect(unfilled)[0]),
                censored=sum(e["censored"] for e in events),
                eval_sec=sum(max(0, b - a - 660) for a, b in segs),
                windows=len(rows),
                positive=sum(r[1] for r in rows),
            )
        )
        all_events.extend(dict(caseid=p.caseid, **e) for e in events)
        windows.extend((p.caseid, *r) for r in rows)
        series.append(
            pd.DataFrame(
                dict(
                    caseid=p.caseid,
                    t=np.arange(1, len(x) + 1) * 2,
                    observed_map=np.isfinite(unfilled),
                    **z,
                )
            )
        )
    for key, df in dict(
        cases=pd.DataFrame(cases),
        events=pd.DataFrame(all_events),
        quality=pd.DataFrame(quality),
        windows=pd.DataFrame(windows, columns=["caseid", "t", "y", "next_onset"]),
        signals=pd.concat(series),
    ).items():
        df.to_csv("results/" + key + (".csv.gz" if key == "signals" else ".csv"), index=False)


if __name__ == "__main__":
    analyze()
