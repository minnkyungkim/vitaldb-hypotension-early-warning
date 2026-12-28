from pathlib import Path
import pandas as pd

out = Path("results/expanded")
m = pd.read_csv(out / "metrics.csv", index_col="model")
labels = {
    "MAP": "MAP ≤65",
    "pilot_LR_any": "회귀 · 50건",
    "pilot_XGB_any": "XGB · 50건",
    "full_LR_any": "회귀 · 확대",
    "full_LR_early": "회귀 · 확대 · 적시",
    "full_XGB_any": "XGB · 확대",
    "full_XGB_early": "XGB · 확대 · 적시",
    "full_XGBmap_any": "XGB MAP만 · 확대",
    "full_XGBmap_early": "XGB MAP만 · 확대 · 적시",
}
rows = ""
for name, title in labels.items():
    r = m.loc[name]
    rows += f"""<tr class="{"new" if name == "full_XGB_early" else ""}"><th>{title}</th>
    <td style="background:linear-gradient(90deg,#bce6dc {400 * r.TES}%,transparent 0)">{r.TES:.2%}</td>
    <td>{r.early:.0f}</td><td>{r.late:.0f}</td><td>{r.miss:.0f}</td>
    <td class="{"over" if r.FPH > 0.5 else ""}">{r.FPH:.3f}</td><td>{r.sensitivity:.1%}</td>
    <td>{r.auc_early:.3f}</td><td>{r.ap_early:.4f}</td></tr>"""
page = (
    """<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>VitalDB | 저혈압 적시 감지</title>
<style>body{max-width:1040px;margin:4% auto;padding:0 3%;color:#173448;font:16px/1.6 system-ui;word-break:keep-all}small,b{color:#006e60}h1{line-height:1.3}h2{font-size:21px;margin-top:28px}div{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:9px;border-bottom:1px solid #dbe3e6}th:first-child{text-align:left}thead{background:#173448;color:white}.over{color:#ad3d11;font-weight:bold}.new{background:#eef9f8;font-weight:bold}article{padding:16px;background:#eef5f8;border-left:4px solid #13887b}p{font-size:15px}@media print{body{margin:0}td,th{padding:5px}}</style>
<small>VITALDB　/　개발 검증　·　513건　·　503명　·　1,163.77시간</small>
<h1>저혈압 579건 중 몇 건을 2~5분 전에 감지했나?</h1>
<article>시간당 오경보 0.5건 이하를 충족한 모델 중 <b>적시 학습 XGBoost가 123건(21.24%)</b>을 포착했다. 기존 확대 XGBoost는 131건을 포착했으나 시간당 오경보가 0.522건이었다.</article>
<h2>동일한 개발 검증군에서 비교한 경보 성능</h2>
<div><table><thead><tr><th>모델</th><th>적시율 / 25%</th><th>적시</th><th>지연</th><th>미탐지</th><th>오경보/h</th><th>5분 감지율</th><th>AUROC</th><th>AP</th></tr></thead><tbody>"""
    + rows
    + """</tbody></table></div>
<p>막대의 오른쪽 끝은 25%다. 주황색은 오경보 목표 초과다. 지연은 2분 미만의 선행시간을 뜻한다. AUROC와 평균 정밀도(AP)는 2~5분 전 시점 분류 기준이다. 양성 비율은 2.51%다.</p>
<p>학습 후보 2,191건 중 2,072건을 사용했다. ‘적시’는 미발생·2분 미만·2~5분의 세 범주를 학습했다. 나머지 학습 모델은 5분 내 발생 여부를 예측했다. 별도 348건에서 임계값을 선택하고 경보 후 5분간 재경보를 제한했다.</p>
<h2>확대 XGBoost의 목표를 바꾸자 적시 감지가 8건 줄었다</h2>
<p>기존에 늦게 감지한 23건과 놓친 7건을 적시에 잡았다. 반대로 적시 감지했던 13건이 늦어졌고 25건을 놓쳤다. 5분 내 감지한 전체 사건도 414건에서 329건으로 줄었다.</p>
<article>적시율 차이는 기존 확대 모델 대비 −1.38%p(95% 신뢰구간 −4.18~+1.45), 50건 모델 대비 +2.59%p(−1.59~+6.80)였다. 두 구간 모두 0을 포함한다.</article>
<p>환자 단위 짝지은 부트스트랩 2,000회 · 모델과 임계값 고정 · 최종 시험군 557건 미사용 · 후향적 연구용</p></html>"""
)
(out / "comparison.html").write_text(page, encoding="utf-8")
