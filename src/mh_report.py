from pathlib import Path
import pandas as pd

r = Path("results/multi")
d = pd.read_csv(r / "metrics.csv")
labels = [
    "MAP threshold",
    "LR (50 cases)",
    "XGB (50 cases)",
    "LR (5 min)",
    "LR (3 classes)",
    "XGB (5 min)",
    "XGB (3 classes)",
    "MAP-only XGB (5 min)",
    "MAP-only XGB (3 classes)",
    "Multi · 0.75",
    "Multi 0.25 (exploratory)",
]
names = dict(zip(d.model.unique(), labels, strict=True))
body = ""
for mode in ["match_0.5", "match_0.25", "match_0.75", "fixed"]:
    body += f'<tbody id="{mode}"' + ("" if mode == "match_0.5" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        body += f"""<tr class="{"main" if a.model == "Multi" else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    body += "</tbody>"
(r / "comparison.html").write_text(
    """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>VitalDB | Multi-horizon XGBoost</title><style>body{margin:4% auto;max-width:1050px;padding:0 3%;font:16px/1.65 system-ui;color:#162f47;word-break:keep-all}select{padding:8px;font:inherit;color:inherit}article{padding:15px;background:#eff6f6;border-left:4px solid #087969}section{overflow:auto;margin-top:14px}table{width:100%;border-collapse:collapse;white-space:nowrap;font:14px system-ui;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:10px 7px;border-bottom:1px solid #dce5ec}th:first-child{text-align:left}thead{background:#162f47;color:white}div{height:15px;min-width:175px}.main{background:#e6f6f2;font-weight:bold}small,b{color:#087969}h1{line-height:1.3}p{font-size:15px}</style>
<small>VitalDB development validation, 503 patients, 513 operations, 1,163.77 hours</small>
<h1>Timely detection and missed events</h1>
<article>At 0.5 false alerts/h, Multi (0.75) detected four more events on time but missed 96 more than five-minute XGBoost. Its timely rate was lower at 0.25 and 0.75 false alerts/h.</article>
<p><label>False alert target　<select onchange="document.querySelectorAll('tbody').forEach(t=>t.hidden=t.id!==this.value)"><option value="match_0.5">0.50/h (primary)</option><option value="match_0.25">0.25/h</option><option value="match_0.75">0.75/h</option><option value="fixed">Fixed selection-set thresholds</option></select></label></p>
<b>■ Timely (120–300 s)</b>　<span style="color:#657c98">■ Late (under 120 s)</span>　<span style="color:#b95b2d">■ Missed (no alert in 5 min)</span>
<section><table><thead><tr><th>Model</th><th>False alerts/h</th><th>Timely rate ↑</th><th>Outcomes for 579 events</th><th>Miss rate ↓</th><th>Timely</th><th>Late</th><th>Missed</th></tr></thead>"""
    + body
    + """</table></section>
<p>Matched rates use linear interpolation between adjacent thresholds on the development curve. The fixed view shows observed results at thresholds selected on 348 separate cases.</p>
<h2>How much weight should two-minute risk receive?</h2>
<p>Subtracting 75% of two-minute risk from five-minute risk deprioritizes imminent events. In training cross-validation, this yielded one more timely detection but 332 fewer detections overall than subtracting 25%. The 25% setting was added after reviewing development results.</p>
<p>At 0.5 false alerts/h, differences versus five-minute XGBoost were +0.69 points for timely detection (95% CI −3.33 to +3.82) and +16.58 for misses (+11.37 to +22.05). These estimates use 2,000 patient bootstrap samples without test data.</p></html>""",
    encoding="utf-8",
)
