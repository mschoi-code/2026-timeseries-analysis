"""E70: 2031 outlook, uncertainty bands and model-vs-path shares with the 0~47 main model (E32/E36/E42/E51 redone).

Same paths, population freeze, structure adjustment and simulation as E42; only the window list grows.
Run from the repo root: python -I analysis/e70.py   (BIRTHS_WORKERS sets the process count, default 7)
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
from e32_final import OUT, REP, R, scenario_rates  # noqa: E402  (API data through 2026-08)

REPS, SEED = 1000, 42
YEARS = range(2027, 2032)
start = time.time()
_, rates = scenario_rates()
structure = pd.read_csv(REP / "10_fixed_rate_path.csv", index_col=0).iloc[:, 0]

MODELS = [(d, spec, lo, hi, False) for d, spec in (("d=1", R.D1), ("d=0", R.D0)) for lo, hi in ((0, 47), (9, 32), (12, 35))]
MODELS.append(("d=1", R.D1, 0, 47, True))  # sensitivity: + women 30~34, held at the last observed month
label = lambda lo, hi, women: f"{lo}~{hi}" + (" + women" if women else "")

# E42's copy of realtime.scenarios() with the frozen population only, keeping the results object for simulation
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
rate = (R.m.marr / pop)[last - R.mo(11): last]
in_2031 = fut_m.year == 2031
ACTUAL = R.level.groupby(R.level.index.year).sum()


def run(job):
    d, spec, lo, hi, women = job
    w = label(lo, hi, women)
    out, sims, base = [], [], None
    for rname, g in rates:
        ext = R.m.marr.copy()
        for i, t in enumerate(fut_m):
            ext[t] = rate[rate.index.month == t.month].iloc[0] * (1 + g) ** (i // 12 + 1) * pop[last]
        cols = {"marr": R.window(lo, hi, ext)}
        if women:
            wom = R.log_w.copy()
            wom[wom.index > last] = R.log_w[last]
            cols["women"] = wom
        X = pd.DataFrame(cols).reindex(pd.date_range(R.y.index[0], end, freq="MS"))
        assert X.notna().all().all(), (d, w)
        if base is None:
            base = R.fit(R.y, X, spec)
            assert base.mle_retvals["converged"], (d, w)
            coef = dict(order=d, window=w, b_marr=base.params["marr"], se_marr=base.bse["marr"],
                        b_women=base.params.get("women"), se_women=base.bse.get("women"))
        r = base.apply(R.y, exog=X.loc[R.y.index])
        fc = r.get_forecast(len(fut_m), exog=X.loc[fut_m])
        ann = np.exp(fc.predicted_mean).groupby(fut_m.year).sum()
        out += [dict(order=d, window=w, path=rname, year=yr, births=ann[yr] * structure[yr] / structure[2026]) for yr in YEARS]
        sim = r.simulate(len(fut_m), anchor="end", repetitions=REPS, exog=X.loc[fut_m], rng=SEED)
        logs = np.asarray(sim).reshape(len(fut_m), REPS)
        total = np.exp(logs[in_2031]).sum(axis=0) * structure[2031] / structure[2026]
        sims.append(dict(order=d, window=w, path=rname, **dict(zip(["m2_p10", "m2_p50", "m2_p90"], np.percentile(total, [10, 50, 90])))))
    # E36 backtest: 60-month forecasts from six December origins, unpublished marriages = same month a year earlier
    bt = []
    model = dict(name=f"{d} | {w}", spec=spec, calendar=False, kind="win", lo=lo, hi=hi) | ({"women": "safe"} if women else {})
    for o in pd.to_datetime([f"{yr}-12-01" for yr in range(2015, 2021)]):
        res, f = R.path(None, model, o, months=60)
        assert res.mle_retvals["converged"], (d, w, o)
        for yr, v in f.groupby(f.index.year).sum().items():
            bt.append(dict(order=d, window=w, origin=o.year, ahead=yr - o.year, ape=abs(v / ACTUAL[yr] - 1) * 100))
    return out, sims, bt, coef


def shares(L):
    """E51's two-way decomposition (no replication) of the model x path table, year by year."""
    rows = []
    for yr, g in L.groupby("year"):
        t = g.pivot(index="model", columns="path", values="births")
        grand = t.values.mean()
        ss_total = ((t - grand) ** 2).values.sum()
        ss_model = t.shape[1] * ((t.mean(axis=1) - grand) ** 2).sum()
        ss_path = t.shape[0] * ((t.mean(axis=0) - grand) ** 2).sum()
        rows.append(dict(year=yr, model_pct=ss_model / ss_total * 100, path_pct=ss_path / ss_total * 100,
                         interaction_pct=(ss_total - ss_model - ss_path) / ss_total * 100,
                         model_range_hold=t["hold"].max() - t["hold"].min(),
                         path_range_min=(t["high"] - t["low"]).min(), path_range_max=(t["high"] - t["low"]).max()))
    S = pd.DataFrame(rows)
    S["verdict"] = ""
    lst = S.iloc[-1]
    S.loc[S.index[-1], "verdict"] = "주로 시나리오에 좌우" if lst.path_pct >= 50 else "주로 모델에 좌우" if lst.model_pct >= 50 else "섞여 있다"
    return S


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("BIRTHS_WORKERS", 7))) as ex:
        res = list(ex.map(run, MODELS))
    L = pd.DataFrame([r for o, _, _, _ in res for r in o])
    M2 = pd.DataFrame([r for _, s, _, _ in res for r in s])
    BT = pd.DataFrame([r for _, _, b, _ in res for r in b])
    C = pd.DataFrame([c for _, _, _, c in res])
    e5 = BT[BT.ahead == 5].groupby(["order", "window"]).ape.mean()

    # reproduction of E36 / E36 backtest / E42 / E51 for the four earlier models
    old = ["9~32", "12~35"]
    W = pd.read_csv(OUT / "e35_e36_width.csv").melt(id_vars=["order", "window", "year"], value_vars=["low", "hold", "high"], var_name="path", value_name="births")
    chk = W.merge(L, on=["order", "window", "path", "year"], suffixes=("_e36", ""))
    assert len(chk) == 60 and ((chk.births / chk.births_e36 - 1).abs() < 1e-3).all(), "E36 outlook not reproduced"
    Bo = pd.read_csv(OUT / "e35_e36_backtest.csv").set_index(["name", "ahead"]).hold
    mine = BT.groupby(["order", "window", "ahead"]).ape.mean()
    for d in ("d=1", "d=0"):
        for w in old:
            for a in range(1, 6):
                assert abs(mine[(d, w, a)] - Bo[(f"{d} | newlywed {w}", a)]) < 1e-3, ("backtest", d, w, a)
    E42 = pd.read_csv(OUT / "e42_bands.csv").merge(M2, on=["order", "window", "path"], suffixes=("_e42", ""))
    assert len(E42) == 12 and all(((E42[c] / E42[f"{c}_e42"] - 1).abs() < 1e-3).all() for c in ["m2_p10", "m2_p50", "m2_p90"]), "E42 simulation not reproduced"
    L["model"] = L.order + " " + L.window
    S4 = shares(L[L.window.isin(old)])
    E51 = pd.read_csv(OUT / "e51_shares.csv")
    assert np.allclose(S4[["model_pct", "path_pct"]], E51[["model_pct", "path_pct"]], atol=0.1), "E51 shares not reproduced"
    print("reproduced E36 outlook, E36 backtest (hold), E42 simulation percentiles, E51 shares")

    # E42 bands for every model
    B = L[L.year == 2031].rename(columns={"births": "births_2031"}).drop(columns=["year", "model"]).merge(M2, on=["order", "window", "path"])
    B["e5_pct"] = [e5[(o, w)] for o, w in zip(B.order, B.window)]
    B["m1_low"], B["m1_high"] = B.births_2031 * (1 - B.e5_pct / 100), B.births_2031 * (1 + B.e5_pct / 100)
    B["m1_width"], B["m2_width"] = B.m1_high - B.m1_low, B.m2_p90 - B.m2_p10
    pts = B.set_index(["order", "window", "path"]).births_2031.unstack()
    B["path_gap"] = [pts.loc[(o, w), "high"] - pts.loc[(o, w), "low"] for o, w in zip(B.order, B.window)]
    B["m2_median_vs_point_pct"] = (B.m2_p50 / B.births_2031 - 1) * 100
    hold = B[B.path == "hold"].set_index(["order", "window"])
    S = pd.DataFrame({"low_2031": pts["low"], "hold_2031": pts["hold"], "high_2031": pts["high"], "path_gap": hold.path_gap,
                      "e5_pct": hold.e5_pct, "m1_width_hold": hold.m1_width, "m2_width_hold": hold.m2_width})
    S["wider_width"] = S[["m1_width_hold", "m2_width_hold"]].max(axis=1)
    S["wider_to_gap"] = S.wider_width / S.path_gap
    S["verdict"] = np.where(S.wider_width > S.path_gap, "paths not distinguishable by the forecast", "meaningful range")
    S["hold_median_vs_point_pct"] = hold.m2_median_vs_point_pct
    S6 = shares(L[~L.window.str.contains("women")])
    SH = pd.concat([S4.assign(models="E51 four (9~32, 12~35)"), S6.assign(models="six (0~47, 9~32, 12~35)")], ignore_index=True)

    L.drop(columns="model").to_csv(OUT / "e70_outlook.csv", index=False)
    B.to_csv(OUT / "e70_bands.csv", index=False)
    S.to_csv(OUT / "e70_summary.csv")
    SH.to_csv(OUT / "e70_shares.csv", index=False)
    BT.to_csv(OUT / "e70_backtest.csv", index=False)
    C.to_csv(OUT / "e70_coefs.csv", index=False)

    pd.set_option("display.width", 230)
    k = lambda df, cols: df.assign(**{c: df[c] / 1e4 for c in cols})
    print("\n2031 births (10,000s) by path, bands for the hold path\n",
          k(S, ["low_2031", "hold_2031", "high_2031", "path_gap", "m1_width_hold", "m2_width_hold", "wider_width"]).round(2).to_string())
    print("\nhold path 2031, 80% simulation band (10,000s)\n", k(B[B.path == "hold"], ["m2_p10", "m2_p50", "m2_p90"])[["order", "window", "m2_p10", "m2_p50", "m2_p90"]].round(2).to_string(index=False))
    print("\n5-year-ahead backtest APE by ahead (hold fill)\n", BT.groupby(["order", "window", "ahead"]).ape.mean().unstack().round(2).to_string())
    print("\nshares\n", SH.round(1).to_string(index=False))
    print("\ncoefficients through 2026-08\n", C.round(3).to_string(index=False))
    print(f"run time {time.time() - start:.0f}s")
