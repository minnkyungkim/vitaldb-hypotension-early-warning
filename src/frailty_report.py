from pathlib import Path
import pandas as pd

r = Path("results/frailty")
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
    ("Adaptive", "프레일티 갱신"),
    ("Marginal", "프레일티 주변화"),
    ("Offset", "절편 보정"),
]:
    names[key + "_any"] = name + " · 5분"
    names[key + "_timely"] = name + " · 2~5분"
page = (
    base[: base.index("<article>")]
    .replace("이산시간 생존분석", "환자별 프레일티")
    .replace(
        "30초 간격 생존모형의 저혈압 경보 성능", "환자별 위험을 갱신하면 저혈압 경보가 개선될까?"
    )
)
page += f"<article>환자 임의효과의 표준편차는 로그 위험 척도에서 {m.sigma:.3f}였다. 수술 시작 시 환자별 차이를 분포로 반영한 뒤, 5분 관찰과 1분 확인이 끝난 기록으로 분포를 갱신했다. 강조 행은 갱신한 모형이다.</article>"
page += base[base.index("<p><label>") : base.index("<tbody")]
for mode in ["match_0.5", "match_0.25", "match_0.75", "fixed"]:
    page += f'<tbody id="{mode}"' + ("" if mode == "match_0.5" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        page += f"""<tr class="{"main" if a.model.startswith("Adaptive") else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    page += "</tbody>"
page += base[base.index("</table></section>") : base.index("<h2>")]
page += "<h2>시간당 0.5건에서 갱신에 따른 차이</h2><p>갱신 모형에서 비교 모형을 뺀 값과 환자별 재표집 2,000회의 95% 신뢰구간이다. 단위는 %p다. 적시율은 양수, 미탐지율은 음수일 때 개선이다.</p><section><table><thead><tr><th>갱신 모형</th><th>비교 모형</th><th>적시율 차이</th><th>미탐지율 차이</th></tr></thead><tbody>"
for kind in ["any", "timely"]:
    model = "Adaptive_" + kind
    for ref in ["DT_" + kind, "Marginal_" + kind, "full_XGB_any", "Multi"]:
        sub = ci[(ci.model == model) & (ci.reference == ref) & (ci["mode"] == "match_0.5")]
        page += f"<tr><th>{names[model]}</th><td>{names[ref]}</td>"
        for a in sub.itertuples():
            page += f"<td>{a.difference * 100:+.2f} ({a.low * 100:+.2f} ~ {a.high * 100:+.2f})</td>"
        page += "</tr>"
page += "</tbody></table></section><h2>수술 중 기록이 쌓일 때의 5분 위험 예측</h2><p>예측 시점별 평균이다. 같은 사건이 여러 시점의 정답이 될 수 있다. Brier 점수는 낮을수록 좋다.</p><section><table><thead><tr><th>확인된 구간</th><th>예측 시점</th><th>관측</th><th>주변화</th><th>갱신</th><th>Brier 주변화</th><th>Brier 갱신</th></tr></thead><tbody>"
hist = pd.read_csv(r / "history.csv")
for k, g in hist[hist.target == "any"].groupby("history", sort=False):
    a, b = g.iloc[0], g.iloc[1]
    page += f"<tr><th>{k}</th><td>{a.n:,}</td><td>{a.observed:.2%}</td><td>{a.predicted:.2%}</td><td>{b.predicted:.2%}</td><td>{a.brier:.6f}</td><td>{b.brier:.6f}</td></tr>"
page += "</tbody></table></section><p>주변화는 개인 기록을 반영하기 전의 분포를 유지한다. 절편 보정은 환자 임의효과가 없는 대조군이다. 학습 환자 2,004명 중 반복 수술 환자는 57명으로 추정된 차이에 수술별 요인이 섞일 수 있다. 개발 검증 연구용이며 최종 시험군은 사용하지 않았다.</p></html>"
(r / "comparison.html").write_text(page, encoding="utf-8")
