from pathlib import Path
import pandas as pd

r = Path("results/preop")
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
    .replace(
        "Hypotension alerts from a 30-second survival model", "Do preoperative variables improve alerts?"
    )
)
page += "<article><b>Residual variance fell by 6.80%</b>　Seven preoperative variables reduced random-effect variance from 0.4167 to 0.3884. At 0.5 false alerts/h, the model gained two timely detections but missed 11 more events than adaptive frailty alone. Both difference intervals included zero.</article>"
page += base[base.index("<p><label>") : base.index("<tbody")]
for mode in ["match_0.5", "match_0.25", "match_0.75", "fixed"]:
    page += f'<tbody id="{mode}"' + ("" if mode == "match_0.5" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        page += f"""<tr class="{"main" if a.model.startswith("Preop7") else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    page += "</tbody>"
page += base[base.index("</table></section>") : base.index("<h2>")]
page += "<h2>Adding preoperative variables to adaptive frailty at 0.5 false alerts/h</h2><p>Differences are the preoperative adaptive model minus each comparator in percentage points, with 95% CIs from 2,000 patient bootstrap samples. Higher timely rates and lower miss rates are preferable.</p><section><table><thead><tr><th>Updated model</th><th>Comparator</th><th>Timely difference</th><th>Miss difference</th></tr></thead><tbody>"
for kind in ["any", "timely"]:
    model = "Preop7_" + kind
    for ref in ["Adaptive_" + kind, "Static7_" + kind, "DT_" + kind, "full_XGB_any", "Multi"]:
        sub = ci[(ci.model == model) & (ci.reference == ref) & (ci["mode"] == "match_0.5")]
        page += f"<tr><th>{names[model]}</th><td>{names[ref]}</td>"
        for a in sub.itertuples():
            page += f"<td>{a.difference * 100:+.2f} ({a.low * 100:+.2f} ~ {a.high * 100:+.2f})</td>"
        page += "</tr>"
page += "</tbody></table></section><h2>Which variables reduced variance?</h2><p>Each refit omitted one variable group. Reductions use 0.4167 as the reference variance. Contributions overlap because the groups are correlated.</p><section><table><thead><tr><th>Omitted group</th><th>Residual variance</th><th>Reduction</th></tr></thead><tbody><tr class=main><th>None</th><td>0.3884</td><td>6.80%</td></tr>"
labels = dict(
    ASA="ASA class", history="Hypertension and diabetes", emergency="Emergency surgery", demographics="Age, sex and BMI"
)
for a in pd.read_csv(r / "groups.csv").itertuples():
    page += f"<tr><th>{labels[a.removed]}</th><td>{a.variance:.4f}</td><td>{a.fraction_reduction_vs_base:.2%}</td></tr>"
page += "</tbody></table></section><p>Of 2,004 training patients, 57 had repeat operations. Variance may include operation-level differences. Development validation excluded training and test patients.</p></html>"
(r / "comparison.html").write_text(page, encoding="utf-8")
