"""Exploratory block removal with the same fixed hazard offsets."""

from preop_fit import *

a = np.load(F / "oof.npz")
x = design()
rows = []
for key, drop in [
    ("demographics", ["age10", "male", "bmi5"]),
    ("ASA", ["asa2", "asa3plus", "asa_unknown"]),
    ("emergency", ["emop"]),
    ("history", ["htn", "dm"]),
]:
    t, inf, nll = Likelihood(a["p"], a["i"], a["ids"], x.drop(columns=drop), 81).fit()
    rows.append([key, t[-1] ** 2, nll])
m = pd.read_csv(R / "parameters.csv")
d = pd.DataFrame(rows, columns=["removed", "variance", "nll"])
d["fraction_reduction_vs_base"] = 1 - d.variance / m.iloc[0].variance
d["variance_increase_vs_full"] = d.variance - m.iloc[1].variance
d.to_csv(R / "groups.csv", index=False)
