from pathlib import Path
import pandas as pd

out = Path("results/expanded")
m = pd.read_csv(out / "metrics.csv", index_col="model")
labels = {
    "MAP": "MAP ≤65",
    "pilot_LR_any": "LR (50 cases)",
    "pilot_XGB_any": "XGB (50 cases)",
    "full_LR_any": "LR (full)",
    "full_LR_early": "LR (full, timely)",
    "full_XGB_any": "XGB (full)",
    "full_XGB_early": "XGB (full, timely)",
    "full_XGBmap_any": "MAP-only XGB (full)",
    "full_XGBmap_early": "MAP-only XGB (full, timely)",
}
rows = ""
for name, title in labels.items():
    r = m.loc[name]
    rows += f"""<tr class="{"new" if name == "full_XGB_early" else ""}"><th>{title}</th>
    <td style="background:linear-gradient(90deg,#bce6dc {400 * r.TES}%,transparent 0)">{r.TES:.2%}</td>
    <td>{r.early:.0f}</td><td>{r.late:.0f}</td><td>{r.miss:.0f}</td>
    <td class="{"over" if r.FPH > 0.5 else ""}">{r.FPH:.3f}</td><td>{r.sensitivity:.1%}</td>
    <td>{r.auc_early:.3f}</td><td>{r.ap_early:.4f}</td></tr>"""
page = (
    """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>VitalDB timely detection</title>
<style>body{max-width:1040px;margin:4% auto;padding:0 3%;color:#173448;font:16px/1.6 system-ui;word-break:keep-all}small,b{color:#006e60}h1{line-height:1.3}h2{font-size:21px;margin-top:28px}div{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:9px;border-bottom:1px solid #dbe3e6}th:first-child{text-align:left}thead{background:#173448;color:white}.over{color:#ad3d11;font-weight:bold}.new{background:#eef9f8;font-weight:bold}article{padding:16px;background:#eef5f8;border-left:4px solid #13887b}p{font-size:15px}@media print{body{margin:0}td,th{padding:5px}}</style>
<small>VitalDB development validation, 513 operations, 503 patients, 1,163.77 hours</small>
<h1>How many of 579 events were detected 2–5 minutes ahead?</h1>
<article>Among models meeting the limit of 0.5 false alerts/h, <b>timing-aware XGBoost detected 123 events (21.24%)</b>. Standard full-cohort XGBoost detected 131 at 0.522 false alerts/h.</article>
<h2>Alert performance on the same development cohort</h2>
<div><table><thead><tr><th>Model</th><th>Timely / 25%</th><th>Timely</th><th>Late</th><th>Missed</th><th>False alerts/h</th><th>Detected within 5 min</th><th>AUROC</th><th>AP</th></tr></thead><tbody>"""
    + rows
    + """</tbody></table></div>
<p>Bars end at 25%. Orange indicates rates above budget. Late alerts precede onset by less than two minutes. AUROC and average precision (AP) use the 2–5 minute target at each prediction time, with 2.51% positives.</p>
<p>Of 2,191 training candidates, 2,072 were eligible. Timing-aware models distinguish no event, onset under two minutes and onset at 2–5 minutes. Other models predict any event within five minutes. Thresholds were selected on 348 separate cases. Alerts suppress further alerts for five minutes.</p>
<h2>Changing the XGBoost target cost eight timely detections</h2>
<p>The new target brought 23 late and seven missed events into the timely window. Of previously timely events, 13 became late and 25 were missed. Total detections fell from 414 to 329.</p>
<article>The timely rate changed by −1.38 percentage points versus full XGBoost (95% CI −4.18 to +1.45) and +2.59 versus pilot XGBoost (−1.59 to +6.80). Both intervals include zero.</article>
<p>Retrospective analysis with 2,000 paired patient bootstrap samples and fixed models and thresholds. All 557 test cases remained held out.</p></html>"""
)
(out / "comparison.html").write_text(page, encoding="utf-8")
