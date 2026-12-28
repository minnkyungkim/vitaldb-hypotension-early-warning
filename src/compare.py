from pathlib import Path
import pandas as pd
import numpy as np

out = Path("results/baseline")


def table(key):
    return pd.read_csv(out / (key + ".csv"))


m = table("metrics").set_index("model")
fold = table("folds")
pred = pd.read_csv(out / "predictions.csv.gz")
r = table("cases")
e = table("event_lead_seconds")
assert (
    pred.groupby("caseid").fold.nunique().max() == 1 and not pred.duplicated(["caseid", "t"]).any()
)
assert (fold.inner_fph <= 0.5).all()
assert (r.groupby("model").n.sum() == len(e)).all()
by = (
    r.groupby(["model", "fold"])[["hours", "n", "false", "timely", "detected", "alarms"]]
    .sum()
    .reset_index()
)
by["observed_fph"] = by.false / by.hours
by.merge(fold, on=["model", "fold"]).to_csv(out / "fold_results.csv", index=False)


def status(x):
    return np.where(x == 0, "miss", np.where(x >= 120, "timely", "late"))


e["MAP_status"] = status(e.MAP)
for model in m.index:
    assert (e[model] >= 120).sum() == m.loc[model, "timely"]
    pd.crosstab(e.MAP_status, status(e[model])).reindex(
        index=["timely", "late", "miss"], columns=["timely", "late", "miss"], fill_value=0
    ).to_csv(out / ("transition_MAP_vs_" + model + ".csv"))
labels = [
    "MAP threshold",
    "Logistic regression / MAP",
    "XGBoost / all signals",
    "Logistic regression / all signals",
    "XGBoost / MAP",
]


def bar(row):
    colors = ["#007a71", "#e6aa44", "#ccd6dd"]
    vals = [int(row[k]) for k in ("timely", "late", "miss")]
    return (
        '<div class="bar">'
        + "".join(
            f'<span style="background:{col};flex:{v}"></span>' for col, v in zip(colors, vals)
        )
        + "</div>"
    )


html = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>VitalDB hypotension prediction</title>
<style>body{max-width:1000px;margin:36px auto;padding:0 4%;background:#f7f9fa;color:#143046;font:16px/1.7 -apple-system,sans-serif;word-break:keep-all}h1{line-height:1.35;font-size:32px}h2{font-size:21px;margin-top:30px}header,b{color:#007367}section{overflow:auto;background:white;padding:12px 18px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}td,th{padding:9px;border-bottom:1px solid #e2e9ea}th{font-size:14px;color:#526977}td:first-child,th:first-child{text-align:left}tr:nth-child(4) td{border-top:2px solid #7196a0}.bar{display:flex;min-width:170px;height:17px}small{color:#465f70}summary{cursor:pointer;color:#09675f;font-weight:600}details{margin:24px 0}a{color:#0c7468}</style>
<header>VitalDB pilot, five-fold cross-validation by patient</header><h1>The MAP rule flagged the most events 2–5 minutes ahead</h1>
<p>The training pilot included 50 patients and 12,810 prediction times, of which 622 (4.86%) were positive. Across 115.52 eligible hours, 22 patients had 68 primary events. These results are exploratory.</p>
<h2>How early did alerts arrive?</h2>
<small>Green indicates timely alerts (120–300 s), yellow indicates late alerts (under 120 s), and gray indicates missed events. The last two rows assess the effect of the input features.</small>
<section><table><thead><tr><th>Model / inputs</th><th>68 events</th><th>Timely</th><th>Late</th><th>Missed</th><th>Timely rate</th><th>False alerts/h</th></tr></thead><tbody>"""
for lab, (_, u) in zip(labels, m.iterrows()):
    html += f"<tr><td>{lab}</td><td>{bar(u)}</td><td>{u.timely:.0f}</td><td>{u.late:.0f}</td><td>{u.miss:.0f}</td><td>{u.TES:.1%}</td><td>{u.FPH:.3f}</td></tr>"
html += """</tbody></table></section><p>The MAP rule detected 31 events, but 24 alerts came less than two minutes before onset. The full XGBoost model raised no alerts in fold 3. The different false alert rates preclude a comparison at equal burden.</p>
<h2>Five-minute risk estimated every 30 seconds</h2><section><table><thead><tr><th>Model / inputs</th><th>Pooled AUROC</th><th>Pooled AP</th><th>Mean fold AUROC</th><th>Mean fold AP</th><th>Brier</th></tr></thead><tbody>"""
for lab, (key, u) in zip(labels, m.iterrows()):
    d = fold[fold.model == key]
    br = "N/A" if key == "MAP" else f"{u.Brier:.4f}"
    html += f"<tr><td>{lab}</td><td>{u.AUROC:.4f}</td><td>{u.AP:.4f}</td><td>{d.auc.mean():.4f}</td><td>{d.ap.mean():.4f}</td><td>{br}</td></tr>"
html += """</tbody></table></section><small>Pooled metrics combine out-of-fold predictions. Fold means give equal weight to five groups of ten patients. The MAP ranking score is the negative of current MAP.</small>
<h2>Interpretation</h2><p>With equal patient weights, the timely rate was 8.6% for MAP and 10.6% for MAP-history XGBoost. Two operations with frequent events strongly influenced the event-weighted results.</p>
<p>Multivariable XGBoost minus MAP was −7.35 percentage points (95% CI −15.38 to +1.92) for timely detection. The 2,000 paired patient bootstrap samples hold models and thresholds fixed and exclude retraining variability.</p>
<details><summary>Alert burden and detections by fold</summary><section>"""
display = by[by.model.isin(m.index[:3])].copy()
display["model"] = display.model.map(dict(zip(m.index, labels)))
display.columns = [
    "Model",
    "Fold",
    "Hours",
    "Events",
    "False alerts",
    "Timely",
    "Detected",
    "Alerts",
    "False alerts/h",
]
html += display.to_html(index=False, border=0, float_format=lambda x: f"{x:.3f}")
html += """</section></details><small>Seoul National University Hospital <a href="https://physionet.org/content/vitaldb/1.0.0/">VitalDB</a> data from Lee et al., CC BY 4.0. Retrospective research only. Clinical safety has not been established.</small></html>"""
(out / "comparison.html").write_text(html)
