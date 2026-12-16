"""E44 marriage gain when the economic regressors of E14 enter the same SARIMAX.

Design is in sarimax_etc/notes/decisions.md. Run: python -I analysis/e44.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / "sarimax_etc/scripts"))
import econ_var as ev
import realtime as rt

ORDERS = {"d=1": rt.D1, "d=0": rt.D0}
INPUTS = {"none": {}, "9~32": dict(kind="win", lo=9, hi=32), "econ": dict(econ=True), "9~32 + econ": dict(kind="win", lo=9, hi=32, econ=True)}
PERIODS = ["official normal", *rt.BLOCKS]
REBOUND = "rebound 2023-12"
COEFS = ["marr", *ev.ECON]

# levels() cuts at 2008-01, so build the same three series from the raw readers
ECON = pd.DataFrame({
    "mortgage_rate": ev.ecos("loan_rate_mortgage_new"),
    "real_house_price": np.log(ev.ecos("house_price_kb_national")) - np.log(ev.ecos("cpi")),
    "emp_25_29": ev.employment(),
})[ev.ECON].dropna()
assert ECON.index.equals(pd.date_range(ECON.index[0], ECON.index[-1], freq="MS")), "gaps in the economic series"
START = max(pd.Timestamp("2005-01-01"), ECON.index[0] + rt.mo(1))  # first month whose 1-month-lagged values all exist
rt.y = rt.y[START:]  # rt.level keeps every target month

_frames = rt.frames


def frames(model, o, months=12):
    """rt.frames plus the three economic levels lagged one month; known through o - PUB_LAG, then held flat."""
    ex, known_to = _frames(model, o, months)
    if model.get("econ"):
        held = ECON[:known_to].reindex(pd.date_range(ECON.index[0], ex.index[-1], freq="MS")).ffill()
        ex = ex.join(held.shift(1).reindex(ex.index))
        assert ex.notna().all().all(), (model["name"], o)
    return ex, known_to


rt.frames = frames  # rt.path looks frames up as a module global


def models():
    return [dict(name=f"{d} | {k}", spec=spec, calendar=False, **v) for d, spec in ORDERS.items() for k, v in INPUTS.items()]


def paths(model):
    """Every 1~12-month forecast: 8 re-estimated December origins, then five blocks of 20 frozen origins."""
    rows, fits = [], []

    def add(period, o, f):
        rows.append(pd.DataFrame(dict(name=model["name"], period=period, origin=o, target=f.index, h=range(1, 13),
                                      forecast=f.values, actual=rt.level[f.index].values)))

    def info(period, o, r):
        fits.append(dict(name=model["name"], period=period, origin=o, n_train=int(r.nobs), converged=r.mle_retvals["converged"],
                         **{f"b_{c}": r.params[c] for c in COEFS if c in r.params}, **{f"se_{c}": r.bse[c] for c in COEFS if c in r.bse}))

    for o in rt.NORMAL:
        r, f = rt.path(None, model, o)
        info("official normal", o, r)
        add("official normal", o, f)
    for label, start in rt.BLOCKS.items():
        res0 = None
        for o in pd.date_range(start, periods=20, freq="MS"):
            r, f = rt.path(None, model, o, res0=res0)
            if res0 is None:
                res0 = r
                info(label, o, r)
            add(label, o, f)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(fits)


def check_real_time():
    """Lag and hold are as declared, and economic values after known_to cannot move a forecast."""
    global ECON
    model = dict(name="check", spec=rt.D1, calendar=False, kind="win", lo=9, hi=32, econ=True)
    o = pd.Timestamp("2023-12-01")
    known_to = o - rt.mo(rt.PUB_LAG)
    ex, _ = rt.frames(model, o)
    assert np.allclose(ex.loc[:known_to, ev.ECON], ECON.shift(1).loc[ex.index[0]:known_to])  # training: actual t - 1
    assert np.allclose(ex.loc[known_to + rt.mo(1):, ev.ECON], ECON.loc[known_to].values)  # forecast: last known value
    f0 = rt.path(None, model, o)[1]
    keep = ECON
    ECON = keep.copy()
    ECON[ECON.index > known_to] *= 2
    f1 = rt.path(None, model, o)[1]
    ECON = keep
    assert np.allclose(f0, f1), "economic values after known_to leak into forecasts"


def summarize(P, F):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    M = P.groupby(["period", "name", "origin"], sort=False).ape.mean().groupby(["period", "name"], sort=False).mean().unstack("period")[PERIODS]
    M.round(3).to_csv(OUT / "e44_mape.csv")

    ref = [M.loc["d=1 | none", REBOUND], M.loc["d=1 | 9~32", REBOUND]]
    if START == pd.Timestamp("2005-01-01"):
        for got, want in zip(ref, [9.52, 6.00]):
            assert abs(got - want) < 0.015, f"E10 headline not reproduced: {got:.3f} vs {want}"
    else:
        old = pd.read_csv(OUT / "e38_e41_mape.csv", index_col=0)
        print(f"training starts {START:%Y-%m}; d=1 rebound none / 9~32: {ref[0]:.2f} / {ref[1]:.2f}, 2005 start {old.loc['d=1 | none', REBOUND]:.2f} / {old.loc['d=1 | 9~32', REBOUND]:.2f}")

    rows = []
    for d in ORDERS:
        for period in PERIODS:
            mp = {k: M.loc[f"{d} | {k}", period] for k in INPUTS}
            g_marr, g_given = mp["none"] - mp["9~32"], mp["econ"] - mp["9~32 + econ"]
            share = g_given / g_marr if g_marr > 0 else np.nan
            verdict = "" if period != REBOUND else ("not read" if g_marr <= 0 else "separate" if share >= 0.8 else "economy explains" if share < 0.5 else "partly shared")
            rows.append(dict(order=d, period=period, **{f"mape {k}": v for k, v in mp.items()}, gain_marr=g_marr, gain_econ=mp["none"] - mp["econ"],
                             gain_marr_given_econ=g_given, retained_share=share, verdict=verdict))
    S = pd.DataFrame(rows)
    S.round(4).to_csv(OUT / "e44_summary.csv", index=False)
    C = F[(F.period == REBOUND) & F.name.str.contains("econ|9~32")].drop(columns="period")
    for c in COEFS:
        C[f"t_{c}"] = C[f"b_{c}"] / C[f"se_{c}"]
    C.round(5).to_csv(OUT / "e44_coefs.csv", index=False)
    return M, S, C


if __name__ == "__main__":
    data, fits = OUT / "e44_paths.csv", OUT / "e44_fits.csv"
    if "--summary-only" not in sys.argv:
        check_real_time()
        with ProcessPoolExecutor(16) as ex:
            res = list(ex.map(paths, models()))
        pd.concat([p for p, _ in res], ignore_index=True).to_csv(data, index=False)
        pd.concat([f for _, f in res], ignore_index=True).to_csv(fits, index=False)
    F = pd.read_csv(fits, parse_dates=["origin"])
    print(f"training start {START:%Y-%m}; {len(F)} estimated fits, not converged:\n", F.loc[~F.converged, ["name", "period", "origin"]].to_string(index=False))
    M, S, C = summarize(pd.read_csv(data, parse_dates=["origin", "target"]), F)
    print("MAPE by origin (%)\n", M.round(2).to_string())
    print("Gains in points; retained share = (econ - 9~32 + econ) / (none - 9~32)\n", S.drop(columns=[c for c in S if c.startswith("mape")]).round(3).to_string(index=False))
    print("Coefficients at the rebound block's first origin (2023-12)\n", C.round(4).to_string(index=False))
