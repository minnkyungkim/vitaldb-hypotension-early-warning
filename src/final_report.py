from pathlib import Path
import pandas as pd

r = Path("results/final")
d = pd.read_csv(r / "metrics.csv")

ci = pd.read_csv(r / "intervals.csv")
base = Path("results/survival/comparison.html").read_text()
names = dict(
    MAP="MAP threshold",
    pilot_LR_any="LR (50 cases)",
    pilot_XGB_any="XGB (50 cases)",
    full_LR_any="LR (5 min)",
    full_LR_early="LR (3 classes)",
    full_XGB_any="XGB (5 min)",
    full_XGB_early="XGB (3 classes)",
    full_XGBmap_any="MAP-only XGB",
    full_XGBmap_early="MAP-only XGB (3 classes)",
    Multi="Multi · 0.75",
    Multi025="Multi · 0.25",
    DT_timely="Survival (2–5 min)",
    DT_any="Survival (5 min)",
)
for key, name in [
    ("TA", "Time-adjusted TA"),
    ("TVC", "Time-varying TVC"),
    ("Preop7", "Preoperative + adaptive"),
    ("Static7", "Preoperative + marginal"),
    ("Adaptive", "Adaptive frailty"),
    ("Marginal", "Marginal frailty"),
    ("Offset", "Intercept adjustment"),
]:
    names[key + "_any"] = name + "  (5 min)"
    names[key + "_timely"] = name + "  (2–5 min)"
page = base[: base.index("<small>")].replace("Discrete-time survival analysis", "Final test results")
page += """<small>VitalDB internal test, 492 patients, 521 operations, 1,139.58 hours</small>
<h1>Did updating frailty lead to earlier alerts?</h1>
<article><b>The primary hypothesis lacked support.</b> At fixed thresholds, adaptive frailty produced 113 fewer false alerts, seven fewer timely detections and 60 more misses than standard survival analysis. Timely detections numbered 117 and 124 respectively among 579 primary events.</article>
<h2>Primary and secondary analyses</h2>
<p>Differences are adaptive frailty minus discrete-time survival. The 95% CIs use 2,000 patient bootstrap samples.</p>
<section><table><thead><tr><th>Evaluation</th><th>Timely difference (pp)</th><th>Miss difference (pp)</th><th>False alert difference/h</th></tr></thead><tbody>"""
for mode, label in [("fixed", "Fixed thresholds"), ("matched", "Interpolated at 0.5/h")]:
    page += f"<tr><th>{label}</th>"
    for a in ci[
        (ci.model == "Adaptive_any") & (ci.reference == "DT_any") & (ci["mode"] == mode)
    ].itertuples():
        k = 1 if a.metric == "FPH" else 100
        page += f"<td>{k * a.estimate:+.3f} ({k * a.low:+.3f}, {k * a.high:+.3f})</td>"
    page += "</tr>"
page += """</tbody></table></section><h2>All 27 settings</h2>
<label>Evaluation mode　<select onchange="document.querySelectorAll('tbody[id]').forEach(t=>t.hidden=t.id!==this.value)"><option value="fixed">Primary, fixed thresholds</option><option value="matched">Secondary, interpolated at 0.5/h</option></select></label>
<p><b>■ Timely 120–300 s</b>　■ Late under 120 s　<span style="color:#ae552f">■ Missed</span>　Highlighted rows identify the primary comparison.</p>
<section><table><thead><tr><th>Model</th><th>False alerts/h</th><th>Timely rate</th><th>Outcomes for 579 events</th><th>Miss rate</th><th>Timely</th><th>Late</th><th>Missed</th></tr></thead>"""
for mode in ["fixed", "matched"]:
    page += f'<tbody id="{mode}"' + ("" if mode == "fixed" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        page += f"""<tr class="{"main" if a.model in ("Adaptive_any", "DT_any") else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    page += "</tbody>"
page += """</table></section><p>Thresholds were selected on 348 separate operations. Matching the false alert rate interpolates two test-set operating points and can yield fractional counts. The primary model was retained after testing.</p>
<h2>Changes in event classification at fixed thresholds</h2><p>Of previously late or missed events, 23 and 11 respectively became timely. Of 124 previously timely events, 11 became late and 30 were missed.</p>
<p>Of 557 cases, 35 lacked usable MAP and one lacked eligible prediction times. This retrospective single-center study used patient-level splits. External validation and clinical evaluation are still needed.</p></html>"""
(r / "comparison.html").write_text(page, encoding="utf-8")
