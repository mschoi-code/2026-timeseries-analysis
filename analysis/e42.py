"""E42: uncertainty band around the E32 2031 annual births outlook.

Method 1 scales the outlook by the E36 backtest's 5-years-ahead annual error (hold filling).
Method 2 simulates 2026-09..2031-12 with fixed parameters, conditional on each marriage-rate path.
Run with the school Python environment from the repo root.
"""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
from e32_final import OUT, REP, R, scenario_rates  # noqa: E402

REPS, SEED = 1000, 42
start = time.time()
_, rates = scenario_rates()
structure = pd.read_csv(REP / "10_fixed_rate_path.csv", index_col=0).iloc[:, 0]
ratio = structure[2031] / structure[2026]  # E32's population-structure adjustment
outlook = pd.read_csv(OUT / "e32_outlook.csv").set_index(["order", "window", "path"])
backtest = pd.read_csv(OUT / "e35_e36_backtest.csv").set_index(["name", "ahead"])

# Minimal copy of realtime.scenarios() (frozen population only) that keeps the results object and future exog.
p = pd.read_csv(R.DATA / "성_및_연령별_추계인구_1세별_5세별_전국.csv", header=None, dtype=str)
years = p.iloc[2, 1:].astype(int).values
P = p.iloc[3:].set_index(0)
grp = lambda g: pd.Series(P.loc[g].astype(float).values, index=pd.to_datetime([f"{yr}-07-01" for yr in years]))
raw = grp("25 - 29세") + grp("30 - 34세")
pop = raw.reindex(pd.date_range(raw.index[0], raw.index[-1], freq="MS")).interpolate("linear")
last = R.m.index[-1]
assert last == R.y.index[-1] == pd.Timestamp("2026-08-01"), last
end = pd.Timestamp("2031-12-01")
fut_m = pd.date_range(last + R.mo(1), end, freq="MS")
rate = (R.m.marr / pop)[last - R.mo(11) : last]
in_2031 = fut_m.year == 2031

rows, checks = [], []
for lo in (9, 12):
    hi = lo + 23
    for d, spec in (("d=1", R.D1), ("d=0", R.D0)):
        base = None
        for rname, g in rates:
            ext = R.m.marr.copy()
            for i, t in enumerate(fut_m):
                ext[t] = rate[rate.index.month == t.month].iloc[0] * (1 + g) ** (i // 12 + 1) * pop[last]
            X = pd.DataFrame({"marr": R.window(lo, hi, ext)}).reindex(pd.date_range(R.y.index[0], end, freq="MS"))
            if base is None:
                base = R.fit(R.y, X, spec)
                assert base.mle_retvals["converged"], (d, lo)
            r = base.apply(R.y, exog=X.loc[R.y.index])
            fc = r.get_forecast(len(fut_m), exog=X.loc[fut_m])
            point = np.exp(fc.predicted_mean)[in_2031].sum() * ratio
            key = (d, f"{lo}~{hi}", rname)
            saved = outlook.loc[key, "births_2031"]
            assert abs(point / saved - 1) < 1e-3, (key, point, saved)

            sim = r.simulate(len(fut_m), anchor="end", repetitions=REPS, exog=X.loc[fut_m], rng=SEED)
            logs = np.asarray(sim).reshape(len(fut_m), REPS)  # log births: same scale as R.y
            mean = fc.predicted_mean.values
            se = logs.std(axis=1) / np.sqrt(REPS)
            assert (np.abs(logs.mean(axis=1) - mean) < 5 * se).all(), key
            ci = fc.conf_int(alpha=0.2).iloc[-1]
            analytic = ci.iloc[1] - ci.iloc[0]
            simulated = np.subtract(*np.percentile(logs[-1], [90, 10]))
            assert abs(simulated / analytic - 1) < 0.15, (key, simulated, analytic)
            checks.append((*key, mean[-1], logs[-1].mean(), analytic, simulated))

            total = np.exp(logs[in_2031]).sum(axis=0) * ratio
            q10, q50, q90 = np.percentile(total, [10, 50, 90])
            e = backtest.loc[(f"{d} | newlywed {lo}~{hi}", 5), "hold"]
            rows.append((*key, saved, e, saved * (1 - e / 100), saved * (1 + e / 100), q10, q50, q90))

bands = pd.DataFrame(rows, columns=["order", "window", "path", "births_2031", "e5_pct", "m1_low", "m1_high", "m2_p10", "m2_p50", "m2_p90"])
bands["m1_width"] = bands.m1_high - bands.m1_low
bands["m2_width"] = bands.m2_p90 - bands.m2_p10
pts = bands.set_index(["order", "window", "path"]).births_2031.unstack()
bands["path_gap"] = [pts.loc[(o, w), "high"] - pts.loc[(o, w), "low"] for o, w in zip(bands.order, bands.window)]
bands["m1_width_to_gap"] = bands.m1_width / bands.path_gap
bands["m2_width_to_gap"] = bands.m2_width / bands.path_gap
bands["m2_median_vs_point_pct"] = (bands.m2_p50 / bands.births_2031 - 1) * 100

hold = bands[bands.path == "hold"].set_index(["order", "window"])
summary = pd.DataFrame({
    "path_gap": hold.path_gap,
    "m1_width_hold": hold.m1_width,
    "m2_width_hold": hold.m2_width,
    "wider_method": np.where(hold.m1_width >= hold.m2_width, "method 1", "method 2"),
    "wider_width": hold[["m1_width", "m2_width"]].max(axis=1),
})
summary["verdict"] = np.where(summary.wider_width > summary.path_gap, "paths not distinguishable by the forecast", "meaningful range")
off = bands.assign(off=bands.m2_median_vs_point_pct.abs() > 2).groupby(["order", "window"]).off
summary["hold_median_vs_point_pct"] = hold.m2_median_vs_point_pct
summary["any_median_off_2pct"] = off.any()
summary["paths_median_off_2pct"] = bands[bands.m2_median_vs_point_pct.abs() > 2].groupby(["order", "window"]).path.agg(",".join).reindex(summary.index).fillna("")

bands.to_csv(OUT / "e42_bands.csv", index=False)
summary.to_csv(OUT / "e42_summary.csv")
pd.set_option("display.width", 220)
print("checks (log scale, last month 2031-12): forecast mean, simulated mean, analytic 80% width, simulated 80% width")
print(pd.DataFrame(checks, columns=["order", "window", "path", "fc_mean", "sim_mean", "ci80_analytic", "ci80_sim"]).round(4).to_string(index=False))
counts = ["births_2031", "m1_low", "m1_high", "m2_p10", "m2_p50", "m2_p90", "m1_width", "m2_width", "path_gap"]
print("births in 10,000s\n", bands.assign(**{c: bands[c] / 1e4 for c in counts}).round(2).to_string(index=False))
print(summary.round(1).to_string())
print(f"run time {time.time() - start:.0f}s")
