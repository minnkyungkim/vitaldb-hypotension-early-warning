from pathlib import Path
import pandas as pd

r = Path("results/multi")
d = pd.read_csv(r / "metrics.csv")
labels = [
    "MAP 임계값",
    "회귀 · 50건",
    "XGB · 50건",
    "회귀 · 5분",
    "회귀 · 3분류",
    "XGB · 5분",
    "XGB · 3분류",
    "XGB · MAP만 · 5분",
    "XGB · MAP만 · 3분류",
    "Multi · 0.75",
    "Multi · 0.25 (탐색)",
]
names = dict(zip(d.model.unique(), labels, strict=True))
body = ""
for mode in ["match_0.5", "match_0.25", "match_0.75", "fixed"]:
    body += f'<tbody id="{mode}"' + ("" if mode == "match_0.5" else " hidden") + ">"
    for a in d[d["mode"] == mode].sort_values("TES", ascending=False).itertuples():
        body += f"""<tr class="{"main" if a.model == "Multi" else ""}"><th>{names[a.model]}</th><td>{a.FPH:.3f}</td><td>{a.TES:.2%}</td><td><div style="background:linear-gradient(to right,#087969 {a.TES:.4%},#d6e0ea {a.TES:.4%} {1 - a.miss_rate:.4%},#da8156 {1 - a.miss_rate:.4%})"></div></td><td>{a.miss_rate:.2%}</td><td>{a.early:.1f}</td><td>{a.late:.1f}</td><td>{a.miss:.1f}</td></tr>"""
    body += "</tbody>"
(r / "comparison.html").write_text(
    """<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>VitalDB | Multi-horizon XGBoost</title><style>body{margin:4% auto;max-width:1050px;padding:0 3%;font:16px/1.65 system-ui;color:#162f47;word-break:keep-all}select{padding:8px;font:inherit;color:inherit}article{padding:15px;background:#eff6f6;border-left:4px solid #087969}section{overflow:auto;margin-top:14px}table{width:100%;border-collapse:collapse;white-space:nowrap;font:14px system-ui;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:10px 7px;border-bottom:1px solid #dce5ec}th:first-child{text-align:left}thead{background:#162f47;color:white}div{height:15px;min-width:175px}.main{background:#e6f6f2;font-weight:bold}small,b{color:#087969}h1{line-height:1.3}p{font-size:15px}</style>
<small>VITALDB　/　개발 검증　·　503명　·　513건　·　1,163.77시간</small>
<h1>적시 감지와 미탐지를 함께 비교한 결과</h1>
<article>시간당 오경보 0.5건에서 Multi(0.75)는 5분 XGBoost보다 4건 더 적시에 감지하고 96건 더 놓쳤다. 0.25건과 0.75건에서는 적시 감지율도 5분 모델보다 낮았다.</article>
<p><label>오경보 기준　<select onchange="document.querySelectorAll('tbody').forEach(t=>t.hidden=t.id!==this.value)"><option value="match_0.5">0.50건/h · 주 비교</option><option value="match_0.25">0.25건/h</option><option value="match_0.75">0.75건/h</option><option value="fixed">선택군에서 고정한 임계값</option></select></label></p>
<b>■ 적시 (120~300초)</b>　<span style="color:#657c98">■ 지연 (120초 미만)</span>　<span style="color:#b95b2d">■ 미탐지 (5분 내 경보 없음)</span>
<section><table><thead><tr><th>모델</th><th>오경보/h</th><th>적시율 ↑</th><th>주 사건 579건의 구성</th><th>미탐지율 ↓</th><th>적시</th><th>지연</th><th>미탐지</th></tr></thead>"""
    + body
    + """</table></section>
<p>동일 오경보 비교는 개발 검증군의 두 인접 임계값에서 얻은 결과를 선형 보간한 추정값이다. 고정 임계값 탭은 별도 348건에서 선택한 경보 기준을 그대로 적용한 관측값이다.</p>
<h2>2분 위험을 얼마나 낮춰 반영할까?</h2>
<p>5분 위험에서 2분 위험의 75%를 차감하면 임박한 사건의 우선순위가 낮아진다. 학습군 교차검증에서 이 설정은 25% 차감보다 적시 감지가 1건 많았지만 전체 감지는 332건 적었다. 25% 차감은 개발 결과를 본 뒤 추가한 탐색 비교다.</p>
<p>시간당 0.5건에서 5분 XGBoost 대비 적시율 차이는 +0.69%p(95% 신뢰구간 −3.33~+3.82), 미탐지율 차이는 +16.58%p(+11.37~+22.05)였다. 환자 단위 2,000회 재표집 결과다. 최종 시험군은 사용하지 않았다.</p></html>""",
    encoding="utf-8",
)
