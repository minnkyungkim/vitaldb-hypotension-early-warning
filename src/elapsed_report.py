from pathlib import Path
import pandas as pd

r = Path("results/elapsed")
page = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>VitalDB performance by elapsed time</title><style>
body{font:16px/1.65 system-ui;color:#193449;max-width:1070px;margin:4% auto;padding:0 3%;word-break:keep-all}h1,h2{line-height:1.3}h2{margin-top:32px;font-size:21px}article{background:#ecf5f6;border-left:4px solid #097967;padding:16px}b,small{color:#087967}select{font:inherit;color:inherit;padding:6px}section{overflow:auto}table{border-collapse:collapse;width:100%;font:14px system-ui;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:10px;text-align:right;border-bottom:1px solid #d9e3ea}th:first-child{text-align:left}thead{color:white;background:#193449}p{font-size:15px}.plot{min-width:210px;position:relative;height:18px;background:linear-gradient(90deg,transparent 49.7%,#8c9aa8 49.7% 50.3%,transparent 50.3%)}i,em{position:absolute;top:8px;height:2px}em{top:4px;width:10px;height:10px;border-radius:50%;transform:translateX(-50%)}.t{color:#087967}.m{color:#ad502c}tbody tr:last-child{background:#eff4f6}</style>
<small>VitalDB development validation, 513 operations and 579 primary events</small>
<h1>Were preoperative data more useful early in surgery?</h1>
<article>At 0.5 false alerts/h, the largest gain occurred at 30–60 min (+2.63 percentage points). The difference in gain between the first 30 min and 120 min onward was +2.12 points (95% CI −6.55 to +6.67). Evidence for a greater early benefit was inconclusive.</article>
<h2>Performance with and without preoperative data</h2>
<p>A denotes adaptive frailty. P adds seven preoperative variables. Both use five-minute cumulative risk.</p>
<label>Cohort <select id="cohort" onchange="update()"><option value="all">All 513 operations</option><option value="common">301 operations covering all periods</option></select></label>
<label>Alert policy <select id="mode" onchange="update()"><option>0.5</option><option>0.25</option><option>0.75</option><option value="global">0.5/h across all periods</option><option value="fixed">Fixed selection-set threshold</option></select> /h</label>
<p>Numeric settings match false alert rates within each period. The final row matches once over the full duration. Global and fixed thresholds allow rates to differ by period.</p>
<section><table><thead><tr><th>Elapsed min</th><th>Primary events</th><th>False alerts/h A → P</th><th>Timely A → P</th><th>Change (pp)</th><th>Missed A → P</th><th>Change (pp)</th></tr></thead>"""
plots = ""
for group, root in [("all", r), ("common", r / "common")]:
    m = pd.read_csv(root / "metrics.csv")
    for mode, g in m.groupby("mode"):
        page += (
            f'<tbody data-view="{group}{mode}"'
            + ("" if group + mode == "all0.5" else " hidden")
            + ">"
        )
        for k, rows in g.groupby("minutes", sort=False):
            a, p = rows.iloc[0], rows.iloc[1]
            page += f"""<tr><th>{"All" if k == "All" else k}</th><td>{a.events}</td><td>{a.fph:.3f} → {p.fph:.3f}</td><td>{a.TES:.2%} → {p.TES:.2%}</td><td class=t>{100 * (p.TES - a.TES):+.2f}</td><td>{a.miss_rate:.2%} → {p.miss_rate:.2%}</td><td class=m>{100 * (p.miss_rate - a.miss_rate):+.2f}</td></tr>"""
        page += "</tbody>"
    ci = pd.read_csv(root / "ci.csv")
    plots += f'<tbody data-group="{group}"' + ("" if group == "all" else " hidden") + ">"
    for k, g in ci[ci.minutes != "first_minus_last"].groupby("minutes", sort=False):
        plots += f"<tr><th>{'All' if k == 'All' else k}</th>"
        for x, color in zip(g.itertuples(), ["#087967", "#ad502c"]):
            plots += f'<td><div class=plot><i style="left:{50 + x.low * 250}%;width:{(x.high - x.low) * 250}%;background:{color}"></i><em style="left:{50 + x.change * 250}%;background:{color}"></em></div></td><td>{100 * x.change:+.2f} ({100 * x.low:+.2f}, {100 * x.high:+.2f})</td>'
        plots += "</tr>"
    plots += "</tbody>"
page += (
    """</table></section><h2>Differences and 95% CIs at 0.5 false alerts/h</h2><p>Results reflect the selected cohort. The axis spans −20 to +20 percentage points with zero at the center. Preoperative data help when timely detection shifts right or missed events shift left.</p><section><table><thead><tr><th> min</th><th colspan=2>Timely rate P−A</th><th colspan=2>Miss rate P−A</th></tr></thead>"""
    + plots
    + """</table></section>
<p>Events are grouped by onset and false alerts by alert time. Replaying each operation in full preserves earlier alerts and five-minute suppression across boundaries. Estimates interpolate adjacent thresholds using 2,000 patient bootstrap samples. A single policy may yield different rates.</p>
<script>function update(){const c=document.querySelector('#cohort').value,m=document.querySelector('#mode').value;document.querySelectorAll('[data-view]').forEach(x=>x.hidden=x.dataset.view!==c+m);document.querySelectorAll('[data-group]').forEach(x=>x.hidden=x.dataset.group!==c)}</script></html>"""
)
(r / "comparison.html").write_text(page, encoding="utf-8")
