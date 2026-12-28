from pathlib import Path
import pandas as pd

r = Path("results/preop")
d = pd.read_csv(r / "metrics.csv")
m = pd.read_csv(r / "parameters.csv").iloc[-1]
ci = pd.read_csv(r / "paired_ci.csv")
base = Path("results/survival/comparison.html").read_text()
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
for key, name in [
    ("Preop7", "수술 전 + 갱신"),
    ("Static7", "수술 전 + 주변화"),
    ("Adaptive", "프레일티 갱신"),
    ("Marginal", "프레일티 주변화"),
    ("Offset", "절편 보정"),
]:
    names[key + "_any"] = name + " · 5분"
    names[key + "_timely"] = name + " · 2~5분"
page = (
    base[: base.index("<article>")]
    .replace("이산시간 생존분석", "수술 전 정보와 프레일티")
    .replace(
        "30초 간격 생존모형의 저혈압 경보 성능", "수술 전 환자 정보를 추가하면 경보가 개선될까?"
    )
)
page += "<article><b>잔여 분산 6.80% 감소</b>　수술 전 정보 7개를 추가한 뒤 환자별 임의효과 분산은 0.4167에서 0.3884로 낮아졌다. 오경보 0.5건/h에서 기존 갱신 모형보다 적시 감지는 2건, 미탐지는 11건 늘었다. 두 차이의 신뢰구간은 모두 0을 포함했다.</article>"
page += base[base.index("<p><label>") : base.index("<tbody")]
for mode in ["match_0.5", "match_0.25", "match_0.75", "fixed"]:
    page += f'<tbody id="{mode}"' + ("" if mode == "match_0.5" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        page += f"""<tr class="{"main" if a.model.startswith("Preop7") else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    page += "</tbody>"
page += base[base.index("</table></section>") : base.index("<h2>")]
page += "<h2>시간당 0.5건에서 수술 전 정보와 갱신을 결합한 모형의 성능 차이</h2><p>수술 전 정보와 갱신을 결합한 모형에서 비교 모형을 뺀 값과 환자별 재표집 2,000회의 95% 신뢰구간이다. 단위는 %p다. 적시율은 양수, 미탐지율은 음수일 때 개선이다.</p><section><table><thead><tr><th>갱신 모형</th><th>비교 모형</th><th>적시율 차이</th><th>미탐지율 차이</th></tr></thead><tbody>"
for kind in ["any", "timely"]:
    model = "Preop7_" + kind
    for ref in ["Adaptive_" + kind, "Static7_" + kind, "DT_" + kind, "full_XGB_any", "Multi"]:
        sub = ci[(ci.model == model) & (ci.reference == ref) & (ci["mode"] == "match_0.5")]
        page += f"<tr><th>{names[model]}</th><td>{names[ref]}</td>"
        for a in sub.itertuples():
            page += f"<td>{a.difference * 100:+.2f} ({a.low * 100:+.2f} ~ {a.high * 100:+.2f})</td>"
        page += "</tr>"
page += "</tbody></table></section><h2>어떤 변수가 분산 감소에 기여했나?</h2><p>한 번에 한 변수군을 제외하고 모형을 다시 적합했다. 감소율은 기존 모형의 분산 0.4167을 기준으로 했다. 변수군 사이에 연관성이 있어 기여도를 합산할 수 없다.</p><section><table><thead><tr><th>제외한 변수</th><th>잔여 분산</th><th>감소율</th></tr></thead><tbody><tr class=main><th>없음</th><td>0.3884</td><td>6.80%</td></tr>"
labels = dict(
    ASA="ASA 등급", history="고혈압·당뇨병", emergency="응급수술 여부", demographics="나이·성별·BMI"
)
for a in pd.read_csv(r / "groups.csv").itertuples():
    page += f"<tr><th>{labels[a.removed]}</th><td>{a.variance:.4f}</td><td>{a.fraction_reduction_vs_base:.2%}</td></tr>"
page += "</tbody></table></section><p>학습 환자 2,004명 중 57명에게 반복 수술이 있었다. 추정된 분산에 수술별 차이도 포함될 수 있다. 학습과 분리된 개발 검증 결과이며 최종 시험군은 사용하지 않았다.</p></html>"
(r / "comparison.html").write_text(page, encoding="utf-8")
