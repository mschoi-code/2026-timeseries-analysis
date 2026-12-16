"""E40 province-level replication: own-province vs rest-of-country marriages in the d=1 model.

Design is in sarimax_etc/notes/decisions.md (E40). Run: python -I analysis/e40.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / "sarimax_etc/scripts"))
import realtime as rt
from common import RAW

UNITS = ["11", "21", "22", "23", "24", "25", "26", "31", "32", "33", "34", "35", "36", "37", "38", "39"]
DROPPED = {"00", "12", "29"}  # national; merged Gwangju-Jeonnam (duplicates 24 + 36 from 2025-01); Sejong (data from 2012)
INPUTS = ["none", "own", "rest"]
LO, HI = 9, 32
TRAIN_START = "2005-01"
FIRST = pd.Timestamp(TRAIN_START) - rt.mo(HI)  # 2002-05: the window needs 32 months before the first fitted month
REBOUND = "rebound 2023-12"
PERIODS = ["official normal", REBOUND]
ITEMS = {"births": "출생아수(명)", "marr": "혼인건수(건)"}


def load():
    """Monthly births and marriages by province (KOSIS DT_1B8000G), FIRST through REBOUND_END, validated."""
    d = pd.read_csv(RAW / "kosis_api_20261110" / "vital_events_monthly_by_province.csv", dtype=str)
    assert set(d.C1) - set(UNITS) == DROPPED and len(UNITS) == 16, sorted(set(d.C1))
    names = d.drop_duplicates("C1").set_index("C1")[["C1_NM", "C1_NM_ENG"]]
    d = d[d.C2_NM.isin(ITEMS.values()) & d.C1.isin(UNITS + ["00"])]
    d = d.assign(t=pd.to_datetime(d.PRD_DE, format="%Y%m"), v=pd.to_numeric(d.DT))
    W = d.pivot(index="t", columns=["C2_NM", "C1"], values="v")[FIRST:rt.REBOUND_END]
    assert W.index.equals(pd.date_range(FIRST, rt.REBOUND_END, freq="MS")), "gaps in months"
    out = {k: W[v][UNITS + ["00"]] for k, v in ITEMS.items()}
    for k, v in out.items():
        assert v.notna().all().all() and (v > 0).all().all(), f"missing or non-positive {k}"
    return out["births"], out["marr"], names


BIRTHS, MARR, NAMES = load()


def run(task):
    """8 re-estimated December origins, then 20 frozen origins from 2023-12; one unit and one marriage input."""
    unit, inp = task
    rt.y = np.log(BIRTHS[unit][TRAIN_START:rt.REBOUND_END]).rename("y")  # worker processes own their module globals
    rt.level = np.exp(rt.y)
    model = dict(name=inp, spec=rt.D1, calendar=False)
    if inp != "none":
        src = MARR[unit] if inp == "own" else MARR[UNITS].sum(axis=1) - MARR[unit]
        rt.m = pd.DataFrame({"marr": src})  # extend_marr reads rt.m.marr
        model |= dict(kind="win", lo=LO, hi=HI)
    rows = []

    def add(period, o, f, r):
        b = r.params.get("marr", np.nan)
        rows.append(pd.DataFrame(dict(unit=unit, input=inp, period=period, origin=o, target=f.index, h=range(1, 13),
                                      forecast=f.values, actual=rt.level[f.index].values, converged=r.mle_retvals["converged"],
                                      b_marr=b, t_marr=b / r.bse.get("marr", np.nan))))

    for o in rt.NORMAL:
        r, f = rt.path(None, model, o)
        add("official normal", o, f, r)
    res0 = None
    for o in pd.date_range(rt.BLOCKS[REBOUND], periods=20, freq="MS"):
        r, f = rt.path(None, model, o, res0=res0)
        res0 = r if res0 is None else res0
        add(REBOUND, o, f, res0)  # frozen origins carry the first origin's estimates and convergence flag
    return pd.concat(rows, ignore_index=True)


def mape_table(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    return P.groupby(["unit", "period", "input", "origin"]).ape.mean().groupby(["unit", "period", "input"]).mean().unstack("input")


def self_check(P):
    """The national series through the same code path must give the E10 d=1 rebound numbers."""
    m = rt.m  # untouched in the parent process: the team CSV
    diff = max((BIRTHS["00"] - m.births[FIRST:rt.REBOUND_END]).abs().max(), (MARR["00"] - m.marr[FIRST:rt.REBOUND_END]).abs().max())
    M = mape_table(P[P.unit == "00"]).loc[("00", REBOUND)]
    print(f"National self-check: rebound MAPE none {M['none']:.3f} (9.52), own {M['own']:.3f} (6.00); "
          f"max |province file national - team CSV| = {diff:g}")
    if diff == 0:
        for got, want in [(M["none"], 9.52), (M["own"], 6.00)]:
            assert abs(got - want) < 0.02, f"E10 headline not reproduced: {got:.3f} vs {want}"


def verdict(comp, lo, hi):
    if comp == "none - own":
        return "replicated" if lo > 0 else "not replicated"
    return "regional link" if lo > 0 else "national signal stronger" if hi < 0 else "not distinguished"


def summarize(P):
    P = P[P.unit != "00"]
    M = mape_table(P)
    T = M[INPUTS].rename(columns=lambda c: f"mape_{c}")
    T["gain_none_own"] = M["none"] - M["own"]
    T["gain_rest_own"] = M["rest"] - M["own"]
    T["all_converged"] = P.groupby(["unit", "period"]).converged.all()
    first = P[(P.period == REBOUND) & (P.input != "none") & (P.origin == rt.BLOCKS[REBOUND])]
    coef = first.groupby(["unit", "input"])[["b_marr", "t_marr"]].first().unstack("input")
    coef.columns = [f"{v}_{i}_2023_12" for v, i in coef.columns]
    T = T.reset_index().merge(coef, left_on="unit", right_index=True).merge(NAMES, left_on="unit", right_index=True)
    T = T[["unit", "C1_NM", "C1_NM_ENG", *T.columns[1:-2]]].rename(columns={"C1_NM": "province", "C1_NM_ENG": "province_eng"})
    assert T.groupby("period").size().eq(16).all()
    T.round(4).to_csv(OUT / "e40_provinces.csv", index=False)

    idx = np.random.default_rng(40).integers(16, size=(5000, 16))  # same draws for every cell: paired comparisons
    rows = []
    for period in PERIODS:
        g = T[T.period == period]
        for comp, col in (("none - own", "gain_none_own"), ("rest - own", "gain_rest_own")):
            x = g[col].values
            lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
            rows.append(dict(period=period, comparison=comp, n=len(x), mean_gain=x.mean(), ci_lo=lo, ci_hi=hi,
                             n_gain_pos=int((x > 0).sum()), verdict=verdict(comp, lo, hi) if period == REBOUND else ""))
    S = pd.DataFrame(rows)
    S.round(4).to_csv(OUT / "e40_summary.csv", index=False)
    return T, S


if __name__ == "__main__":
    tasks = [(u, i) for u in UNITS for i in INPUTS] + [("00", "none"), ("00", "own")]
    print(f"{len(tasks)} tasks, {len(tasks) * 9} fits")
    data = OUT / "e40_paths.csv"
    if "--summary-only" not in sys.argv:
        with ProcessPoolExecutor(16) as ex:
            pd.concat(ex.map(run, tasks), ignore_index=True).to_csv(data, index=False)
    P = pd.read_csv(data, dtype={"unit": str}, parse_dates=["origin", "target"])
    assert len(P) == len(tasks) * 28 * 12 and P.actual.notna().all()
    self_check(P)
    T, S = summarize(P)
    pd.set_option("display.width", 220)
    print("Not converged (unit, input, period: forecasts):\n",
          P[~P.converged].groupby(["unit", "input", "period"]).size().to_string() if (~P.converged).any() else " none")
    print("By province (MAPE %, gains in points)\n", T.drop(columns=["province"]).round(2).to_string(index=False))
    print("Summary\n", S.round(3).to_string(index=False))
