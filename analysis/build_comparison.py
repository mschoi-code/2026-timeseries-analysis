"""Rebuild team metrics and rebound paths from the checked-in data and team results."""

from pathlib import Path
import os, sys
import numpy as np, pandas as pd

root = Path(__file__).resolve().parents[1]
os.chdir(root / "ols_ar2")
sys.path.extend([str(Path.cwd()), str(root / "sarimax_etc/src")])
import ols_ar2_regression as ols
import common
from matplotlib import pyplot as plt

out = root / "analysis"
rows = []


def score(name, period, a, f):
    a, f = np.asarray(a), np.asarray(f)
    assert a.shape == f.shape == (8 if period == "normal" else 20, 12)
    rows.append(
        [
            name,
            period,
            np.mean(abs(f / a - 1)) * 100,
            np.sqrt(np.mean((f - a) ** 2, axis=1)).mean(),
        ]
    )


for period, models in ols.run(2).items():
    for name, (a, f, *_) in models.items():
        score(name, period, np.reshape(a, (-1, 12)), np.reshape(f, (-1, 12)))
paths = []
for name, var in [("SARIMA", "A"), ("SARIMAX 12-35", "B"), ("SARIMAX 9-32", "C")]:
    for period, origins in [
        ("normal", pd.date_range("2015-12-01", periods=8, freq="12MS")),
        ("rebound", pd.date_range("2023-12-01", periods=20, freq="MS")),
    ]:
        actual = []
        pred = []
        fixed = None
        for o in origins:
            t = o - pd.DateOffset(months=2)
            y = ols.y.loc["2005":t]
            x = None if var == "A" else ols.design(t, var)[["nw"]] - np.log(2)
            ex = None if x is None else x.loc[y.index]
            r = (
                common.fit(y, ex, common.PROPOSAL)
                if fixed is None
                else fixed.apply(y, exog=ex)
            )
            if period == "rebound" and fixed is None:
                fixed = r
            fut = pd.date_range(t + pd.offsets.MonthBegin(), periods=14, freq="MS")
            f = np.exp(r.forecast(14, exog=None if x is None else x.loc[fut])).iloc[2:]
            a = ols.births[f.index]
            pred.append(f)
            actual.append(a)
            if period == "rebound":
                for h, (date, v) in enumerate(f.items(), 1):
                    paths.append(
                        [
                            name,
                            o,
                            date,
                            h,
                            v,
                            a[date],
                            ols.births[date - pd.DateOffset(years=1)],
                        ]
                    )
        score(name, period, actual, pred)
hw = pd.read_csv(root / "holt_winter/metrics_summary_lag2.csv").iloc[0]
v = pd.read_csv(root / "var/results_delay2/summary.csv")
for period, k in [("normal", "평시"), ("rebound", "반등기")]:
    rows.append(["HW multiplicative", period, hw[k + " MAPE(%)"], hw[k + " RMSE(명)"]])
    for _, s in v.query("mode=='dummy' and config in ['VAR-1','VARX-2']").iterrows():
        rows.append(
            [s["config"] + " dummy", period, s[period + " MAPE"], s[period + " RMSE"]]
        )
table = pd.DataFrame(
    rows, columns=["model", "period", "MAPE_pct", "mean_origin_RMSE_births"]
)
table.round(3).to_csv(out / "common_metrics.csv", index=False)
print(table.round(2).to_string(index=False))
p = pd.DataFrame(
    paths,
    columns=["model", "origin", "target", "h", "forecast", "actual", "prior_year"],
)
p.to_csv(out / "rebound_paths.csv", index=False)
plt.rcParams["font.family"] = "DejaVu Sans"
fig, axes = plt.subplots(2, 1, figsize=(9, 6.3), sharex=False, layout="constrained")
for ax, h in zip(axes, [1, 12]):
    sub = p[p.h.eq(h)]
    for name, color in [
        ("Actual", "#191919"),
        ("SARIMA", "#446d9a"),
        ("SARIMAX 9-32", "#ba4c24"),
    ]:
        s = sub[sub.model.eq("SARIMA" if name == "Actual" else name)]
        growth = 100 * (
            s["actual" if name == "Actual" else "forecast"] / s.prior_year - 1
        )
        ax.plot(s.target, growth, label=name, color=color)

    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("Year-on-year change (%)")
    ax.set_title(f"{h} month" + ("s" if h > 1 else "") + " ahead", loc="left")
axes[0].legend(ncol=3)
axes[-1].set_xlabel("Target month")
fig.savefig(out / "rebound_timing.png")
