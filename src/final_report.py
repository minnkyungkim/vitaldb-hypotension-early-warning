from pathlib import Path
import pandas as pd

r = Path("results/final")
d = pd.read_csv(r / "metrics.csv")

ci = pd.read_csv(r / "intervals.csv")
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
page = base[: base.index("<small>")].replace("이산시간 생존분석", "최종 시험 결과")
page += """<small>VITALDB　/　최종 내부 시험　·　492명　·　521건　·　1,139.58시간</small>
<h1>프레일티 갱신이 저혈압 경보를 앞당겼을까?</h1>
<article><b>주 가설을 지지하는 근거가 부족했다.</b> 고정 임계값에서 프레일티 갱신 모형이 기존 생존모형보다 오경보를 113건 줄였지만, 7건을 덜 적시에 감지했고 60건을 더 놓쳤다. 주 사건 579건 중 적시 감지는 각각 117건과 124건이었다.</article>
<h2>주 분석과 보조 분석</h2>
<p>차이는 Adaptive Frailty에서 기존 이산시간 생존모형을 뺀 값이다. 환자별로 2,000회 재표집한 95% 신뢰구간을 함께 표시했다.</p>
<section><table><thead><tr><th>평가 기준</th><th>적시율 차이 %p</th><th>미탐지율 차이 %p</th><th>오경보 차이 건/h</th></tr></thead><tbody>"""
for mode, label in [("fixed", "고정 임계값"), ("matched", "시간당 0.5건 보간")]:
    page += f"<tr><th>{label}</th>"
    for a in ci[
        (ci.model == "Adaptive_any") & (ci.reference == "DT_any") & (ci["mode"] == mode)
    ].itertuples():
        k = 1 if a.metric == "FPH" else 100
        page += f"<td>{k * a.estimate:+.3f} ({k * a.low:+.3f}, {k * a.high:+.3f})</td>"
    page += "</tr>"
page += """</tbody></table></section><h2>전체 27개 설정</h2>
<label>평가 방식　<select onchange="document.querySelectorAll('tbody[id]').forEach(t=>t.hidden=t.id!==this.value)"><option value="fixed">주 분석 · 사전 고정 임계값</option><option value="matched">보조 분석 · 시간당 0.5건 보간</option></select></label>
<p><b>■ 적시 120~300초</b>　■ 지연 120초 미만　<span style="color:#ae552f">■ 미탐지</span>　강조 행은 주 비교 두 모형이다.</p>
<section><table><thead><tr><th>모형</th><th>오경보/h</th><th>적시율</th><th>주 사건 579건의 구성</th><th>미탐지율</th><th>적시</th><th>지연</th><th>미탐지</th></tr></thead>"""
for mode in ["fixed", "matched"]:
    page += f'<tbody id="{mode}"' + ("" if mode == "fixed" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        page += f"""<tr class="{"main" if a.model in ("Adaptive_any", "DT_any") else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    page += "</tbody>"
page += """</table></section><p>고정 기준은 별도 348건에서 선택했다. 동일 오경보 비교는 시험군에서 인접한 두 기준의 결과를 보간한 추정치라 소수 사건 수가 나올 수 있다. 시험 결과를 보고 주 모형을 바꾸지 않았다.</p>
<h2>고정 기준에서 사건 분류가 바뀐 방향</h2><p>기존에 늦게 감지한 23건과 놓친 11건을 새로 적시에 감지했다. 기존 적시 감지 124건 중 11건은 지연됐고 30건은 놓쳤다.</p>
<p>557건 중 MAP을 사용할 수 없는 35건과 판단 시점이 없는 1건을 제외했다. 같은 기관의 환자 분리 후향 평가이며 외부 검증 및 임상 효과 확인은 별도로 필요하다.</p></html>"""
(r / "comparison.html").write_text(page, encoding="utf-8")
