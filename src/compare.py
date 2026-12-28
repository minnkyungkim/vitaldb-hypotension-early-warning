from pathlib import Path
import pandas as pd
import numpy as np

out = Path("results/baseline")


def table(key):
    return pd.read_csv(out / (key + ".csv"))


m = table("metrics").set_index("model")
fold = table("folds")
pred = pd.read_csv(out / "predictions.csv.gz")
r = table("cases")
e = table("event_lead_seconds")
assert (
    pred.groupby("caseid").fold.nunique().max() == 1 and not pred.duplicated(["caseid", "t"]).any()
)
assert (fold.inner_fph <= 0.5).all()
assert (r.groupby("model").n.sum() == len(e)).all()
by = (
    r.groupby(["model", "fold"])[["hours", "n", "false", "timely", "detected", "alarms"]]
    .sum()
    .reset_index()
)
by["observed_fph"] = by.false / by.hours
by.merge(fold, on=["model", "fold"]).to_csv(out / "fold_results.csv", index=False)


def status(x):
    return np.where(x == 0, "miss", np.where(x >= 120, "timely", "late"))


e["MAP_status"] = status(e.MAP)
for model in m.index:
    assert (e[model] >= 120).sum() == m.loc[model, "timely"]
    pd.crosstab(e.MAP_status, status(e[model])).reindex(
        index=["timely", "late", "miss"], columns=["timely", "late", "miss"], fill_value=0
    ).to_csv(out / ("transition_MAP_vs_" + model + ".csv"))
labels = [
    "MAP 임계값",
    "로지스틱 회귀 / MAP",
    "XGBoost / 전체 신호",
    "로지스틱 회귀 / 전체 신호",
    "XGBoost / MAP",
]


def bar(row):
    colors = ["#007a71", "#e6aa44", "#ccd6dd"]
    vals = [int(row[k]) for k in ("timely", "late", "miss")]
    return (
        '<div class="bar">'
        + "".join(
            f'<span style="background:{col};flex:{v}"></span>' for col, v in zip(colors, vals)
        )
        + "</div>"
    )


html = """<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>VitalDB 저혈압 예측 비교</title>
<style>body{max-width:1000px;margin:36px auto;padding:0 4%;background:#f7f9fa;color:#143046;font:16px/1.7 -apple-system,sans-serif;word-break:keep-all}h1{line-height:1.35;font-size:32px}h2{font-size:21px;margin-top:30px}header,b{color:#007367}section{overflow:auto;background:white;padding:12px 18px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}td,th{padding:9px;border-bottom:1px solid #e2e9ea}th{font-size:14px;color:#526977}td:first-child,th:first-child{text-align:left}tr:nth-child(4) td{border-top:2px solid #7196a0}.bar{display:flex;min-width:170px;height:17px}small{color:#465f70}summary{cursor:pointer;color:#09675f;font-weight:600}details{margin:24px 0}a{color:#0c7468}</style>
<header>VITALDB　 /　 환자 단위 5겹 교차검증</header><h1>2~5분 전에 감지한 사건은 MAP 규칙이 가장 많았습니다</h1>
<p>환자 50명, 예측 시점 12,810개, 양성 622개(4.86%). 평가 가능한 115.52시간에서 주 분석 사건은 22명의 68건입니다. 학습군 내부의 탐색적 결과입니다.</p>
<h2>경보가 실제 사건보다 얼마나 빨랐나?</h2>
<small>초록은 적시(120~300초), 노랑은 늦은 감지(120초 미만), 회색은 미탐지입니다. 아래 두 행은 입력 변수의 영향을 확인한 보조 실험입니다.</small>
<section><table><thead><tr><th>모델 / 입력</th><th>사건 68건</th><th>적시</th><th>늦음</th><th>미탐지</th><th>적시율</th><th>오경보/시간</th></tr></thead><tbody>"""
for lab, (_, u) in zip(labels, m.iterrows()):
    html += f"<tr><td>{lab}</td><td>{bar(u)}</td><td>{u.timely:.0f}</td><td>{u.late:.0f}</td><td>{u.miss:.0f}</td><td>{u.TES:.1%}</td><td>{u.FPH:.3f}</td></tr>"
html += """</tbody></table></section><p>MAP 규칙은 31건을 감지했지만 24건은 사건 발생까지 2분이 남지 않았습니다. XGBoost 전체 신호 모델은 3번째 분할에서 경보를 내지 않았습니다. 실제 오경보 부담이 달라 같은 비용에서의 우열은 확정할 수 없습니다.</p>
<h2>30초마다 산출한 5분 이내 사건 위험</h2><section><table><thead><tr><th>모델 / 입력</th><th>통합 AUROC</th><th>통합 AP</th><th>분할 평균 AUROC</th><th>분할 평균 AP</th><th>Brier</th></tr></thead><tbody>"""
for lab, (key, u) in zip(labels, m.iterrows()):
    d = fold[fold.model == key]
    br = "해당 없음" if key == "MAP" else f"{u.Brier:.4f}"
    html += f"<tr><td>{lab}</td><td>{u.AUROC:.4f}</td><td>{u.AP:.4f}</td><td>{d.auc.mean():.4f}</td><td>{d.ap.mean():.4f}</td><td>{br}</td></tr>"
html += """</tbody></table></section><small>통합 지표는 각 환자가 평가 대상이었을 때의 예측값을 모아 계산합니다. 분할 평균은 10명씩의 다섯 지표를 같은 가중치로 평균합니다. MAP 점수는 현재 혈압에 음의 부호를 붙인 순위 점수입니다.</small>
<h2>해석할 때 주의할 점</h2><p>환자별로 같은 가중치를 주면 MAP 규칙의 적시율은 8.6%, MAP 이력만 사용한 XGBoost는 10.6%입니다. 사건이 많은 두 수술의 영향을 받으므로 전체 사건 기준과 구분해야 합니다.</p>
<p>다변량 XGBoost와 MAP 규칙의 적시율 차이는 −7.35%p입니다. 환자 단위 2,000회 짝지은 재표집의 95% 구간은 −15.38~+1.92%p입니다. 학습한 모델과 임계값에 조건부인 결과로 재학습에 따른 변동은 포함하지 않습니다.</p>
<details><summary>분할별 실제 경보 부담과 감지 수</summary><section>"""
display = by[by.model.isin(m.index[:3])].copy()
display["model"] = display.model.map(dict(zip(m.index, labels)))
display.columns = [
    "모델",
    "분할",
    "시간",
    "사건",
    "오경보",
    "적시",
    "전체 감지",
    "경보",
    "오경보/시간",
]
html += display.to_html(index=False, border=0, float_format=lambda x: f"{x:.3f}")
html += """</section></details><small>서울대학교병원 <a href="https://physionet.org/content/vitaldb/1.0.0/">VitalDB</a> 활용, Lee et al., CC BY 4.0. 연구용 후향 분석이며 경보의 임상적 안전성을 검증하지 않았습니다.</small></html>"""
(out / "comparison.html").write_text(html)
