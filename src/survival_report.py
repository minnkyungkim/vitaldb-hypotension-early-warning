from pathlib import Path
import pandas as pd

r = Path("results/survival")
d = pd.read_csv(r / "metrics.csv")
p = pd.read_csv(r / "profile.csv")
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
body = ""
for mode in ["match_0.5", "match_0.25", "match_0.75", "fixed"]:
    body += f'<tbody id="{mode}"' + ("" if mode == "match_0.5" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        body += f"""<tr class="{"main" if a.model.startswith("DT") else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    body += "</tbody>"
template = Path("results/multi/comparison.html").read_text()
page = (
    template[: template.index("<article>")]
    .replace("Multi-horizon XGBoost", "Discrete-time survival analysis")
    .replace("Timely detection and missed events", "Hypotension alerts from a 30-second survival model")
)
page += "<article>At 0.5 false alerts/h, cumulative five-minute risk yielded four fewer timely detections and eight fewer misses than five-minute XGBoost. Both patient-level 95% CIs included zero.</article>"
page += (
    template[template.index("<p><label>") : template.index("<tbody")].replace(
        "querySelectorAll('tbody')", "querySelectorAll('tbody[id]')"
    )
    + body
)
page += template[template.index("</table></section>") : template.index("<h2>")]
page += "<h2>How does event risk accumulate over time?</h2><p>Averages cover 128,722 development prediction times. Interval hazards condition on remaining event-free. These time-level denominators differ from the event-level counts above.</p><section><table><thead><tr><th>Horizon</th><th>At risk</th><th>New events</th><th>Observed hazard</th><th>Mean predicted hazard</th><th>Observed cumulative risk</th><th>Mean predicted risk</th><th>Brier score</th></tr></thead><tbody>"
for a in p.itertuples():
    page += f"<tr><th>{a.seconds} s</th><td>{a.at_risk:,}</td><td>{a.events}</td><td>{a.events / a.at_risk:.3%}</td><td>{a.mean_hazard:.3%}</td><td>{a.observed:.3%}</td><td>{a.predicted:.3%}</td><td>{a.brier:.5f}</td></tr>"
page += "</tbody></table></section><p>The 2–5 minute target includes 120 and 300 seconds. Five-minute risk also includes imminent events. The model updates every 30 seconds and suppresses repeat alerts for five minutes. No test data were used.</p></html>"
(r / "comparison.html").write_text(page, encoding="utf-8")
