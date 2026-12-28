from pathlib import Path
import pandas as pd

r = Path("results/elapsed")
page = """<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>VitalDB · 수술 경과 시간별 비교</title><style>
body{font:16px/1.65 system-ui;color:#193449;max-width:1070px;margin:4% auto;padding:0 3%;word-break:keep-all}h1,h2{line-height:1.3}h2{margin-top:32px;font-size:21px}article{background:#ecf5f6;border-left:4px solid #097967;padding:16px}b,small{color:#087967}select{font:inherit;color:inherit;padding:6px}section{overflow:auto}table{border-collapse:collapse;width:100%;font:14px system-ui;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:10px;text-align:right;border-bottom:1px solid #d9e3ea}th:first-child{text-align:left}thead{color:white;background:#193449}p{font-size:15px}.plot{min-width:210px;position:relative;height:18px;background:linear-gradient(90deg,transparent 49.7%,#8c9aa8 49.7% 50.3%,transparent 50.3%)}i,em{position:absolute;top:8px;height:2px}em{top:4px;width:10px;height:10px;border-radius:50%;transform:translateX(-50%)}.t{color:#087967}.m{color:#ad502c}tbody tr:last-child{background:#eff4f6}</style>
<small>VITALDB　/　수술 중 저혈압　·　개발 검증 513건　·　주 사건 579건</small>
<h1>수술 전 정보는 수술 초기에 더 유용했을까?</h1>
<article>시간당 오경보 0.5건에서 적시 감지율 차이는 30~60분에 가장 컸다(+2.63%p). 첫 30분과 120분 이후의 차이를 직접 비교하면 +2.12%p였고 95% 신뢰구간은 −6.55~+6.67%p였다. 초기에 더 유용하다고 결론 내리기에는 불확실성이 크다.</article>
<h2>수술 전 정보 추가 전후의 경보 성능</h2>
<p>A는 Adaptive Frailty, P는 수술 전 변수 7개를 추가한 Preoperative Adaptive Frailty다. 두 모형의 5분 누적확률을 사용했다.</p>
<label>대상 <select id="cohort" onchange="update()"><option value="all">전체 수술 513건</option><option value="common">네 구간 공통 301건</option></select></label>
<label>경보 기준 <select id="mode" onchange="update()"><option>0.5</option><option>0.25</option><option>0.75</option><option value="global">전체 수술 기준 0.5건/h</option><option value="fixed">선택군 고정 임계값</option></select> 건/h</label>
<p>숫자 선택 시 각 시간대에서 따로 오경보율을 맞춘다. 마지막 행은 전체 기간에 한 번 맞춘 별도 결과다. 전체 기준과 고정 임계값에서는 시간대별 오경보율이 달라진다.</p>
<section><table><thead><tr><th>경과 분</th><th>주 사건</th><th>오경보/h A → P</th><th>적시율 A → P</th><th>차이 %p</th><th>미탐지율 A → P</th><th>차이 %p</th></tr></thead>"""
plots = ""
for group, root in [("all", r), ("common", r / "common")]:
    m = pd.read_csv(root / "metrics.csv")
    for mode, g in m.groupby("mode"):
        page += (
            f'<tbody data-view="{group}{mode}"'
            + ("" if group + mode == "all0.5" else " hidden")
            + ">"
        )
        for k, rows in g.groupby("minutes", sort=False):
            a, p = rows.iloc[0], rows.iloc[1]
            page += f"""<tr><th>{"전체" if k == "All" else k}</th><td>{a.events}</td><td>{a.fph:.3f} → {p.fph:.3f}</td><td>{a.TES:.2%} → {p.TES:.2%}</td><td class=t>{100 * (p.TES - a.TES):+.2f}</td><td>{a.miss_rate:.2%} → {p.miss_rate:.2%}</td><td class=m>{100 * (p.miss_rate - a.miss_rate):+.2f}</td></tr>"""
        page += "</tbody>"
    ci = pd.read_csv(root / "ci.csv")
    plots += f'<tbody data-group="{group}"' + ("" if group == "all" else " hidden") + ">"
    for k, g in ci[ci.minutes != "first_minus_last"].groupby("minutes", sort=False):
        plots += f"<tr><th>{'전체' if k == 'All' else k}</th>"
        for x, color in zip(g.itertuples(), ["#087967", "#ad502c"]):
            plots += f'<td><div class=plot><i style="left:{50 + x.low * 250}%;width:{(x.high - x.low) * 250}%;background:{color}"></i><em style="left:{50 + x.change * 250}%;background:{color}"></em></div></td><td>{100 * x.change:+.2f} ({100 * x.low:+.2f}, {100 * x.high:+.2f})</td>'
        plots += "</tr>"
    plots += "</tbody>"
page += (
    """</table></section><h2>시간당 0.5건에서의 차이와 95% 신뢰구간</h2><p>대상 선택을 반영한다. 가로축은 −20~+20%p, 중앙선은 차이 0이다. 적시율은 오른쪽, 미탐지율은 왼쪽일 때 수술 전 정보 추가가 유리하다.</p><section><table><thead><tr><th>분</th><th colspan=2>적시율 차이 P−A</th><th colspan=2>미탐지율 차이 P−A</th></tr></thead>"""
    + plots
    + """</table></section>
<p>사건은 발생 시각, 오경보는 경보 시각으로 나눴다. 모든 임계값에서 수술 전체를 재생해 시간대 경계 전의 경보와 5분 재경보 제한을 유지했다. 인접 임계값을 보간한 후향적 분석이며 단일 경보 정책의 실측값과 구분해야 한다. 환자 단위 2,000회 재표집을 사용했다.</p>
<script>function update(){const c=document.querySelector('#cohort').value,m=document.querySelector('#mode').value;document.querySelectorAll('[data-view]').forEach(x=>x.hidden=x.dataset.view!==c+m);document.querySelectorAll('[data-group]').forEach(x=>x.hidden=x.dataset.group!==c)}</script></html>"""
)
(r / "comparison.html").write_text(page, encoding="utf-8")
