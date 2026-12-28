from pathlib import Path
import pandas as pd

r = Path("results/time_effects")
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
    ("TA", "시간 보정 TA"),
    ("TVC", "시간가변 TVC"),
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
    .replace("30초 간격 생존모형의 저혈압 경보 성능", "수술 경과 시간을 반영하면 경보가 개선될까?")
)
page += "<article>첫 30분의 평균 예측은 실제 발생률 5.90%에 더 가까워졌다. 시간당 오경보 0.5건에서 기존 수술 전 정보 모형과 시간 보정 모형은 각각 147건을 적시에 감지했고, 시간가변 모형은 144건을 감지했다.</article>"
page += base[base.index("<p><label>") : base.index("<tbody")]
for mode in ["match_0.5", "match_0.25", "match_0.75", "fixed"]:
    page += f'<tbody id="{mode}"' + ("" if mode == "match_0.5" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        page += f"""<tr class="{"main" if a.model.startswith(("TA_", "TVC_")) else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    page += "</tbody>"
page += base[base.index("</table></section>") : base.index("<h2>")]
page += "<h2>시간대별 5분 발생 확률과 경보 성능</h2><p>아래 표는 각 시간대에서 오경보를 따로 0.5건/h로 맞춘 결과다. 위 표의 전체 기간 기준과 별도로 해석해야 한다. 확률은 예측 시점 기준, 적시율과 미탐지율은 주 사건 기준이다.</p><section><table><thead><tr><th>수술 경과 분</th><th>모형</th><th>관측</th><th>예측</th><th>적시율</th><th>미탐지율</th></tr></thead><tbody>"
prof = pd.read_csv(r / "profile.csv")
bs = pd.read_csv(r / "bands.csv").set_index(["model", "minutes"])
for k, g in prof.groupby("minutes", sort=False):
    if k == "All":
        continue
    for a in g.itertuples():
        b = bs.loc[a.model + "_any", k]
        page += f"<tr><th>{k}</th><td>{names[a.model + '_any']}</td><td>{a.observed:.2%}</td><td>{a.predicted:.2%}</td><td>{b.TES:.2%}</td><td>{b.miss_rate:.2%}</td></tr>"
page += "</tbody></table></section><h2>시간대별 위험 배수</h2><p>시간 보정(TA)의 기저 배수는 평균 특성에서 생체신호 위험을 보정하는 값이다. 시간가변(TVC) 모형은 같은 시점에서 다른 요인이 같을 때의 위험 배수를 추정했다. 숫자에 커서를 올리면 95% 신뢰구간을 볼 수 있다.</p><section><table><thead><tr><th>항목</th><th>0~30분</th><th>30~60분</th><th>60~120분</th><th>120분 이상</th></tr></thead><tbody>"
ef = pd.read_csv(r / "effects.csv")
for term, name in dict(
    intercept="TA 기저 배수",
    age10="10세 증가",
    male="남성 vs 여성",
    bmi5="BMI 5 증가",
    asa2="ASA 2 vs 1",
    asa3plus="ASA 3 이상 vs 1",
    emop="응급수술",
    htn="고혈압",
    dm="당뇨병",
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
page += "</tbody></table></section><p>시간대별 절편 차이는 뚜렷했다(p &lt; 0.001). 수술 전 7개 변수의 시간 상호작용 전체 검정은 p = 0.308이었다. ASA만 따로 본 결과도 7개 변수군에 대한 다중 비교 보정 후에는 명확하지 않았다. 최종 시험군은 사용하지 않았다.</p></html>"
(r / "comparison.html").write_text(page, encoding="utf-8")
