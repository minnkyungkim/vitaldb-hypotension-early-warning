from pathlib import Path
import pandas as pd

r = Path("results/frailty")
d = pd.read_csv(r / "metrics.csv")
m = pd.read_csv(r / "parameters.csv").iloc[-1]
ci = pd.read_csv(r / "paired_ci.csv")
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
    ("Adaptive", "Adaptive frailty"),
    ("Marginal", "Marginal frailty"),
    ("Offset", "Intercept adjustment"),
]:
    names[key + "_any"] = name + "  (5 min)"
    names[key + "_timely"] = name + "  (2–5 min)"
page = (
    base[: base.index("<article>")]
    .replace("Discrete-time survival analysis", "Patient frailty")
    .replace(
        "Hypotension alerts from a 30-second survival model", "Does updating individual risk improve alerts?"
    )
)
page += f"<article>The patient random effect had a log-hazard SD of {m.sigma:.3f}. At surgery start, the model used the population distribution. It updated the distribution after five minutes of observation and one minute of confirmation. Highlighted rows use updates.</article>"
page += base[base.index("<p><label>") : base.index("<tbody")]
for mode in ["match_0.5", "match_0.25", "match_0.75", "fixed"]:
    page += f'<tbody id="{mode}"' + ("" if mode == "match_0.5" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        page += f"""<tr class="{"main" if a.model.startswith("Adaptive") else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    page += "</tbody>"
page += base[base.index("</table></section>") : base.index("<h2>")]
page += "<h2>Effect of updating at 0.5 false alerts/h</h2><p>Values show the updated model minus the comparator in percentage points with 95% CIs from 2,000 patient bootstrap samples. Positive timely differences and negative miss differences favor updating.</p><section><table><thead><tr><th>Updated model</th><th>Comparator</th><th>Timely difference</th><th>Miss difference</th></tr></thead><tbody>"
for kind in ["any", "timely"]:
    model = "Adaptive_" + kind
    for ref in ["DT_" + kind, "Marginal_" + kind, "full_XGB_any", "Multi"]:
        sub = ci[(ci.model == model) & (ci.reference == ref) & (ci["mode"] == "match_0.5")]
        page += f"<tr><th>{names[model]}</th><td>{names[ref]}</td>"
        for a in sub.itertuples():
            page += f"<td>{a.difference * 100:+.2f} ({a.low * 100:+.2f} ~ {a.high * 100:+.2f})</td>"
        page += "</tr>"
page += "</tbody></table></section><h2>Five-minute risk as history accumulates</h2><p>Averages are over prediction times. One event can label multiple times. Lower Brier scores are better.</p><section><table><thead><tr><th>Verified windows</th><th>Prediction times</th><th>Observed</th><th>Marginal</th><th>Adaptive</th><th>Marginal Brier</th><th>Adaptive Brier</th></tr></thead><tbody>"
hist = pd.read_csv(r / "history.csv")
for k, g in hist[hist.target == "any"].groupby("history", sort=False):
    a, b = g.iloc[0], g.iloc[1]
    page += f"<tr><th>{k}</th><td>{a.n:,}</td><td>{a.observed:.2%}</td><td>{a.predicted:.2%}</td><td>{b.predicted:.2%}</td><td>{a.brier:.6f}</td><td>{b.brier:.6f}</td></tr>"
page += "</tbody></table></section><p>The marginal model keeps the population distribution. The intercept-only control omits random effects. Only 57 of 2,004 training patients had multiple operations, so the variance may include operation-specific effects. Development analysis excluded test data.</p></html>"
(r / "comparison.html").write_text(page, encoding="utf-8")
