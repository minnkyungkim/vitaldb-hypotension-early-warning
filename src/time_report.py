from pathlib import Path
import pandas as pd

r = Path("results/time_effects")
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
page = (
    base[: base.index("<article>")]
    .replace("Discrete-time survival analysis", "Preoperative data and frailty")
    .replace("Hypotension alerts from a 30-second survival model", "Does elapsed time improve alerts?")
)
page += "<article>In the first 30 minutes, mean predictions moved closer to the observed 5.90% risk. At 0.5 false alerts/h, the preoperative and time-adjusted models each detected 147 events on time. The time-varying model detected 144.</article>"
page += base[base.index("<p><label>") : base.index("<tbody")]
for mode in ["match_0.5", "match_0.25", "match_0.75", "fixed"]:
    page += f'<tbody id="{mode}"' + ("" if mode == "match_0.5" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        page += f"""<tr class="{"main" if a.model.startswith(("TA_", "TVC_")) else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    page += "</tbody>"
page += base[base.index("</table></section>") : base.index("<h2>")]
page += "<h2>Five-minute risk and alert performance by period</h2><p>This table matches 0.5 false alerts/h separately within each period. The table above matches across the entire operation. Risk uses prediction times. Timely and missed rates use primary events.</p><section><table><thead><tr><th>Elapsed min</th><th>Model</th><th>Observed</th><th>Predicted</th><th>Timely rate</th><th>Miss rate</th></tr></thead><tbody>"
prof = pd.read_csv(r / "profile.csv")
bs = pd.read_csv(r / "bands.csv").set_index(["model", "minutes"])
for k, g in prof.groupby("minutes", sort=False):
    if k == "All":
        continue
    for a in g.itertuples():
        b = bs.loc[a.model + "_any", k]
        page += f"<tr><th>{k}</th><td>{names[a.model + '_any']}</td><td>{a.observed:.2%}</td><td>{a.predicted:.2%}</td><td>{b.TES:.2%}</td><td>{b.miss_rate:.2%}</td></tr>"
page += "</tbody></table></section><h2>Hazard multipliers by period</h2><p>The time-adjusted (TA) baseline multiplier calibrates signal risk at average covariates. Time-varying coefficients (TVC) compare hazards within each period holding other variables constant. Hover over estimates for 95% CIs.</p><section><table><thead><tr><th>Variable</th><th>0–30 min</th><th>30–60 min</th><th>60–120 min</th><th>120+ min</th></tr></thead><tbody>"
ef = pd.read_csv(r / "effects.csv")
for term, name in dict(
    intercept="TA baseline multiplier",
    age10="Per 10 years",
    male="Male vs female",
    bmi5="Per 5 BMI units",
    asa2="ASA 2 vs 1",
    asa3plus="ASA ≥3 vs 1",
    emop="Emergency surgery",
    htn="Hypertension",
    dm="Diabetes",
).items():
    group = ef[(ef.term == term) & (ef.model == ("TA" if term == "intercept" else "TVC"))]
    page += (
        f"<tr><th>{name}</th>"
        + "".join(
            f'<td title="{a.low:.2f} ~ {a.high:.2f}">{a.multiplier:.2f}</td>'
            for a in group.itertuples()
        )
        + "</tr>"
    )
page += "</tbody></table></section><p>Intercepts varied across periods (p &lt; 0.001). The joint test of time interactions for seven preoperative variables gave p = 0.308. The ASA result was inconclusive after adjusting for seven comparisons. No test data were used.</p></html>"
(r / "comparison.html").write_text(page, encoding="utf-8")
