"""E32: reproduce the deck, extend scoring by one origin, isolate input effects and project to 2031.

Requires the E1/2 order files, the fixed-rate population path and the E22 KOSIS snapshot.
Run with the school Python environment from any directory.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.extend(str(ROOT / path) for path in ["var", "ols_ar2", "sarimax_etc/scripts"])
import var_model as var
from extend_rebound import R
from common import DATA, REP

# The teammate's loader resolves its input relative to the working directory.
previous = Path.cwd()
try:
    os.chdir(ROOT / "ols_ar2")
    import ols_ar2_regression as ols
finally:
    os.chdir(previous)

REBOUND = pd.date_range("2023-12", periods=21, freq="MS")
SPECS = [
    dict(name="SARIMA weekdays", spec=R.D1),
    dict(name="SARIMAX full d0", spec=R.D0, kind="win", lo=9, hi=32, women="safe"),
    dict(name="SARIMAX full d1", spec=R.D1, kind="win", lo=9, hi=32, women="safe"),
]
for d, spec in [(0, R.D0), (1, R.D1)]:
    SPECS.append(dict(name=f"SARIMA only d{d}", spec=spec, calendar=False))
    for lo in (9, 12):
        SPECS.append(
            dict(
                name=f"SARIMAX {lo}-{lo + 23} d{d}",
                spec=spec,
                calendar=False,
                kind="win",
                lo=lo,
                hi=lo + 23,
            )
        )


def evaluate():
    levels = np.log(
        R.m.loc["2005":, ["marr", "births"]].rename(columns={"marr": "marriages"})
    )
    xt = var.exog_for(pd.DataFrame(index=levels.index), "dummy")
    x = ols.design(REBOUND[0], "A")
    rows = []
    for period, origins in [("normal", R.NORMAL), ("rebound", REBOUND)]:
        frozen = {}
        for o in origins:
            t = o - R.mo(2)
            y = R.y[:t]
            future = pd.date_range(t + R.mo(1), periods=14, freq="MS")
            target = future[2:]
            forecasts = {"Seasonal naive": R.naive_path(o)}
            arma = SARIMAX(y, exog=x.loc[y.index], order=(2, 0, 0))
            ar = arma.filter(frozen["ar"]) if "ar" in frozen else arma.fit(disp=False)
            forecasts["Regression AR2"] = np.exp(
                ar.forecast(14, exog=x.loc[future])
            ).iloc[2:]
            hw = ETSModel(
                y, error="add", trend="add", seasonal="add", seasonal_periods=12
            )
            ets = hw.smooth(frozen["hw"]) if "hw" in frozen else hw.fit(disp=False)
            forecasts["HW log additive"] = np.exp(ets.forecast(14)).iloc[2:]
            v = frozen.get("var") or var.Model("dummy", levels[:t], xt, 11)
            forecasts["VAR11"] = np.exp(v.forecast(levels[:t], xt, 14).births.iloc[2:])
            for model in SPECS:
                name = model["name"]
                r, forecasts[name] = R.path(None, model, o, res0=frozen.get(name))
                if period == "rebound" and o == origins[0]:
                    frozen[name] = r
            if period == "rebound" and o == origins[0]:
                frozen.update(ar=ar.params, hw=ets.params, var=v)
            for name, f in forecasts.items():
                assert f.index.equals(target) and np.isfinite(f).all()
                for date, value in f.items():
                    rows.append((period, o, date, name, value, R.m.at[date, "births"]))
    return pd.DataFrame(
        rows, columns=["period", "origin", "target", "model", "forecast", "actual"]
    )


def summarize(paths):
    rows = []
    for (name, period), s in paths.groupby(["model", "period"]):
        sets = (
            [("normal", s)]
            if period == "normal"
            else [("July", s[s.origin < REBOUND[-1]]), ("August", s)]
        )
        for label, v in sets:
            e = v.forecast - v.actual
            pct = e / v.actual * 100
            assert len(v) == 12 * {"normal": 8, "July": 20, "August": 21}[label]
            rows.append(
                (
                    name,
                    label,
                    pct.abs().mean(),
                    pct.mean(),
                    (e**2).groupby(v.origin).mean().pow(0.5).mean(),
                )
            )
    return pd.DataFrame(rows, columns=["model", "evaluation", "MAPE", "bias", "RMSE"])


def scenario_rates():
    pop = pd.read_csv(
        DATA / "성_및_연령별_추계인구_1세별_5세별_전국.csv", header=None, dtype=str
    )
    years = pop.iloc[2, 1:].astype(int)
    groups = pop.iloc[3:].set_index(0)
    population = groups.loc[["25 - 29세", "30 - 34세"]].astype(float).sum()
    population.index = pd.to_datetime(years.astype(str) + "-07-01")
    pop_month = population.asfreq("MS").interpolate()
    annual_pop = pop_month.groupby(pop_month.index.year).mean()
    marriage = R.m.marr.loc["2005":"2025"]
    annual = marriage.groupby(marriage.index.year).sum() / annual_pop
    growth = (annual / annual.shift(5)) ** 0.2 - 1
    sample = growth.dropna()
    assert list(sample.index) == list(range(2010, 2026))
    return sample, (
        ("low", sample.quantile(0.1)),
        ("hold", 0.0),
        ("high", sample.quantile(0.9)),
    )


if __name__ == "__main__":
    paths = evaluate()
    summary = summarize(paths)
    ref = {
        "Seasonal naive": (9.92, 8.29),
        "Regression AR2": (6.77, 8.11),
        "HW log additive": (4.40, 8.94),
        "VAR11": (5.88, 8.20),
        "SARIMA weekdays": (4.24, 9.26),
        "SARIMAX full d0": (4.95, 4.42),
    }
    check = summary.pivot(index="model", columns="evaluation", values="MAPE")
    for name, expected in ref.items():
        assert np.allclose(check.loc[name, ["normal", "July"]], expected, atol=0.006), (
            name,
            check.loc[name],
            expected,
        )
    paths.to_csv(OUT / "e32_forecasts.csv", index=False)
    summary.to_csv(OUT / "e32_metrics.csv", index=False)
    sample, rates = scenario_rates()
    sample.rename("five_year_CAGR").to_csv(
        OUT / "e32_marriage_rates.csv", index_label="end_year"
    )
    fr = pd.read_csv(REP / "10_fixed_rate_path.csv", index_col=0).iloc[:, 0]
    rows = []
    for lo in (9, 12):
        s, _ = R.scenarios(lo, lo + 23, women=False, calendar=False, rates=rates)
        for row in s.query("year==2031 and population=='frozen'").itertuples():
            rows.append(
                (
                    row.order,
                    row.window,
                    row.rate,
                    dict(rates)[row.rate],
                    row.births * fr.loc[2031] / fr.loc[2026],
                )
            )
    pd.DataFrame(
        rows, columns=["order", "window", "path", "annual_growth", "births_2031"]
    ).to_csv(OUT / "e32_outlook.csv", index=False)
