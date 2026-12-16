"""E78: where E74's "birth flow" comes from — check the forecast function of the main model with the window frozen.

Design in sarimax_etc/notes/decisions.md (E78). Same fit and paths as E74 decomposition().
Run from the repo root: python -I analysis/e78.py
Writes analysis/e78_slope.csv, analysis/e78_flow.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e74  # noqa: E402  (window_X, E70 objects)

R, e70, fut, last = e74.R, e74.e70, e74.fut, e74.last
YEARS = list(e70.YEARS)

if __name__ == "__main__":
    hold = e74.window_X(dict(e70.rates)["hold"])
    frz = hold.copy()
    frz.loc[fut, "marr"] = frz.at[last, "marr"]
    base = R.fit(R.y, e74.window_X(e70.rates[0][1]), R.D1)  # as E74/E70: one fit on the first path
    assert base.mle_retvals["converged"]

    def logf(X):
        r = base.apply(R.y, exog=X.loc[R.y.index])
        return r.get_forecast(len(fut), exog=X.loc[fut]).predicted_mean

    lf0, lfh = logf(frz), logf(hold)
    f0, fh = np.exp(lf0), np.exp(lfh)

    # 1) year-over-year log change of the frozen-window forecast, same calendar month
    yoy = (lf0 - lf0.shift(12)).dropna()
    yoy = yoy[yoy.index.year >= 2028]
    c = yoy.mean()
    slope = pd.DataFrame({"target": yoy.index, "yoy_log": yoy.values, "dev_from_c": (yoy - c).values})
    const = bool(slope.dev_from_c.abs().max() < 1e-8)

    # 2) flow = (2026 level already reached) + (slope extension 2026 -> year)
    A = e70.ACTUAL[2025]
    F0 = f0.groupby(fut.year).sum()
    Fh = fh.groupby(fut.year).sum()
    jan_aug = R.level["2026-01":"2026-08"].sum()
    F0_2026 = jan_aug + F0[2026]
    rows = [dict(year=yr, flow=F0[yr] - A, level_2026=F0_2026 - A, slope_ext=F0[yr] - F0_2026,
                 observed_marr=Fh[yr] - F0[yr]) for yr in YEARS]
    flow = pd.DataFrame(rows)
    ref = pd.read_csv(OUT / "e74_decomp.csv").query("path == 'hold'").set_index("year")
    assert np.allclose(flow.flow, ref.loc[YEARS, "flow"], rtol=1e-6), "E74 flow not reproduced"
    assert np.allclose(flow.observed_marr, ref.loc[YEARS, "observed_marr"], rtol=1e-6), "E74 observed_marr not reproduced"
    assert np.allclose(flow.level_2026 + flow.slope_ext, flow.flow)

    # 3) recent observed growth, for comparison with c
    lv = R.level
    g25 = lv["2025"].sum() / lv["2024"].sum() - 1
    g26 = lv["2026-01":"2026-08"].sum() / lv["2025-01":"2025-08"].sum() - 1
    slope["c"], slope["c_pct"] = c, (np.exp(c) - 1) * 100
    slope["constant_1e-8"] = const

    slope.to_csv(OUT / "e78_slope.csv", index=False)
    flow.assign(c_pct=(np.exp(c) - 1) * 100, growth_2025_pct=g25 * 100, growth_2026_jan_aug_pct=g26 * 100).to_csv(
        OUT / "e78_flow.csv", index=False)
    pd.set_option("display.width", 200)
    print("reproduced E74 flow and observed-marriage carryover (hold path)\n")
    print(f"1) yoy log change 2028-2031, {len(yoy)} months: constant within 1e-8: {const}, "
          f"max |dev| {slope.dev_from_c.abs().max():.2e}; c = {c:.5f} ({(np.exp(c) - 1) * 100:.2f}%/yr)")
    print(f"   yoy log change 2027-09..12 (earlier months have no forecast a year before): {(lf0 - lf0.shift(12))['2027-09':'2027'].round(4).tolist()}")
    print(f"\n2) flow split, 10,000s (2025 actual {A / 1e4:.2f}, 2026 frozen-window annual {F0_2026 / 1e4:.2f})")
    print((flow.set_index("year") / 1e4).round(2).to_string())
    print(f"\n3) recent growth: 2025 vs 2024 {g25 * 100:.2f}%, 2026 Jan-Aug vs 2025 Jan-Aug {g26 * 100:.2f}%")
