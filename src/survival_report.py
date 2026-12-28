from pathlib import Path
import pandas as pd

r = Path("results/survival")
d = pd.read_csv(r / "metrics.csv")
p = pd.read_csv(r / "profile.csv")
names = dict(
    MAP="MAP 임계값",
    pilot_LR_any="회귀 · 50건",
    pilot_XGB_any="XGB · 50건",
    full_LR_any="회귀 · 5분",
    full_LR_early="회귀 · 3분류",
    full_XGB_any="XGB · 5분",
    full_XGB_early="XGB · 3분류",
    full_XGBmap_any="XGB · MAP 단독",
    full_XGBmap_early="XGB · MAP 3분류",
    Multi="Multi · 0.75",
    Multi025="Multi · 0.25",
    DT_timely="생존 · 2~5분",
    DT_any="생존 · 5분 누적",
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
    .replace("Multi-horizon XGBoost", "이산시간 생존분석")
    .replace("적시 감지와 미탐지를 함께 비교한 결과", "30초 간격 생존모형의 저혈압 경보 성능")
)
page += "<article>시간당 오경보 0.5건에서 5분 누적위험으로 경보하면 기존 5분 XGBoost보다 적시 감지는 4건 적고 미탐지는 8건 적었다. 환자 단위 95% 신뢰구간은 두 차이 모두 0을 포함했다.</article>"
page += (
    template[template.index("<p><label>") : template.index("<tbody")].replace(
        "querySelectorAll('tbody')", "querySelectorAll('tbody[id]')"
    )
    + body
)
page += template[template.index("</table></section>") : template.index("<h2>")]
page += "<h2>발생 확률이 시간에 따라 어떻게 누적되는가?</h2><p>개발 검증군 128,722개 예측 시점의 평균이다. 구간 관측 위험은 직전까지 사건이 없었던 시점만 분모로 삼는다. 아래 표는 시점별 평가로, 위 사건별 경보 평가와 분모가 다르다.</p><section><table><thead><tr><th>경과 시간</th><th>위험집합</th><th>구간 발생</th><th>구간 관측 위험</th><th>평균 예측 위험</th><th>누적 관측</th><th>평균 누적 예측</th><th>Brier 점수</th></tr></thead><tbody>"
for a in p.itertuples():
    page += f"<tr><th>{a.seconds}초</th><td>{a.at_risk:,}</td><td>{a.events}</td><td>{a.events / a.at_risk:.3%}</td><td>{a.mean_hazard:.3%}</td><td>{a.observed:.3%}</td><td>{a.predicted:.3%}</td><td>{a.brier:.5f}</td></tr>"
page += "</tbody></table></section><p>생존 · 2~5분은 120초와 300초를 포함하는 발생 확률이다. 생존 · 5분 누적은 임박 사건도 포함한다. 30초마다 최근 생체신호로 위험을 다시 추정하며, 경보 후 5분간 재경보를 억제했다. 최종 시험군은 사용하지 않았다.</p></html>"
(r / "comparison.html").write_text(page, encoding="utf-8")
