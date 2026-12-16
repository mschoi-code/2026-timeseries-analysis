"""E49 which part of marriages carries the birth signal: wife first marriages (all ages, 25~29, 30~34, 35~39) and wife
remarriages in place of total marriages, 9~32 window, both orders, normal period and the five E33 blocks.

Design is in sarimax_etc/notes/decisions.md (E49). Run: python -I analysis/e49.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
from e37_e38_e41 import ORDERS, PERIODS, stationary_idx  # noqa: E402
import realtime as rt  # noqa: E402  (put on sys.path by e37_e38_e41)
from common import RAW  # noqa: E402

REBOUND = "rebound 2023-12"
LO, HI = 9, 32
GROUPS = {"first": ("first", "계"), "first 25~29": ("first", "25 - 29세"), "first 30~34": ("first", "30 - 34세"),
          "first 35~39": ("first", "35 - 39세"), "remarriage": ("re", "계")}
INPUTS = ["none", "total", *GROUPS]
EXTEND = rt.extend_marr  # the published-by-known_to monthly total, before any override


def annual(name):
    """Wife counts by age group and year, whole country (KOSIS DT_1B83A06 / DT_1B83A07)."""
    d = pd.read_csv(RAW / "kosis_api_20261113" / name, dtype=str)
    d = d[(d.C1_NM == "전국") & (d.ITM_NM == "아내")]
    assert not d.duplicated(["C2_NM", "PRD_DE"]).any()
    T = d.assign(v=pd.to_numeric(d.DT), year=d.PRD_DE.astype(int)).pivot(index="year", columns="C2_NM", values="v")
    assert T.notna().all().all() and (T["계"] == T.drop(columns="계").sum(axis=1)).all(), f"{name}: 계 is not the sum of ages"
    return T


def shares():
    tabs = {"first": annual("first_marriages_by_age.csv"), "re": annual("remarriages_by_age.csv")}
    denom = tabs["first"]["계"] + tabs["re"]["계"]
    S = pd.DataFrame({g: tabs[t][c] / denom for g, (t, c) in GROUPS.items()})
    year_total = rt.m.marr.groupby(rt.m.index.year).sum()
    S["gap_pct"] = (year_total.reindex(S.index) / denom - 1) * 100  # monthly-file annual total vs first + remarriage
    assert S.index.equals(pd.RangeIndex(1990, 2026)) and S["gap_pct"].abs().max() < 2
    return S


SHARES = shares()


def composed(share):
    """extend_marr for one group: monthly total x annual share; years unpublished at known_to (annual figures for
    year Y come out in March of Y+1) take the share of the latest published year."""
    def extend(known_to, end):
        base = EXTEND(known_to, end)[str(share.index[0]):]  # shares start in 1990; the window needs only 2002-05 on
        last_pub = known_to.year - (1 if known_to.month >= 3 else 2)
        s = share.reindex(np.minimum(base.index.year, last_pub)).values
        assert not np.isnan(s).any(), known_to
        return base * s
    return extend


def run(task):
    """8 re-estimated December origins, then five blocks of 20 frozen origins; one order and one composition input."""
    d, inp, periods = task
    rt.extend_marr = composed(pd.Series(1.0, SHARES.index) if inp == "total" else SHARES[inp])  # frames() reads it
    model = dict(name=f"{d} | {inp}", spec=ORDERS[d], calendar=False, kind="win", lo=LO, hi=HI)
    rows = []

    def add(period, o, f, r):
        b = r.params["marr"]
        rows.append(pd.DataFrame(dict(name=model["name"], period=period, origin=o, target=f.index, h=range(1, 13),
                                      forecast=f.values, actual=rt.level[f.index].values,
                                      converged=r.mle_retvals["converged"], b_marr=b, t_marr=b / r.bse["marr"])))

    if "official normal" in periods:
        for o in rt.NORMAL:
            r, f = rt.path(None, model, o)
            add("official normal", o, f, r)
    for label, start in rt.BLOCKS.items():
        if label not in periods:
            continue
        res0 = None
        for o in pd.date_range(start, periods=20, freq="MS"):
            r, f = rt.path(None, model, o, res0=res0)
            res0 = r if res0 is None else res0
            add(label, o, f, res0)  # frozen origins carry the first origin's estimates and convergence flag
    return pd.concat(rows, ignore_index=True)


def check_unpublished():
    """Changing shares of years not yet published at known_to must leave the forecast unchanged."""
    o = pd.Timestamp("2024-02-01")  # known_to 2023-12: 2022 is the latest published year
    model = dict(name="check", spec=rt.D1, calendar=False, kind="win", lo=LO, hi=HI)
    s = SHARES["first 30~34"]
    out = []
    for bump in (s, s.where(s.index <= 2022, s * 1.3), s.where(s.index != 2022, s * 1.3)):
        rt.extend_marr = composed(bump)
        out.append(rt.path(None, model, o)[1].values)
    rt.extend_marr = EXTEND
    assert np.array_equal(out[0], out[1]), "unpublished shares leaked into the forecast"
    assert not np.allclose(out[0], out[2]), "check is vacuous: the latest published share has no effect"


def load_all(P):
    old = pd.read_csv(OUT / "e38_e41_paths.csv", parse_dates=["origin", "target"])
    old = old[old.name.isin([f"{d} | {w}" for d in ORDERS for w in ("none", "9~32")])]
    old = old.assign(name=old.name.str.replace("9~32", "total"))
    chk = P[P.name.str.endswith("| total")]
    ref = old.set_index(["name", "period", "origin", "target"]).forecast
    diff = (chk.set_index(["name", "period", "origin", "target"]).forecast / ref.reindex(chk.set_index(["name", "period", "origin", "target"]).index) - 1).abs()
    assert diff.notna().all() and len(chk) == 2 * 20 * 12
    return pd.concat([old, P[~P.name.str.endswith("| total")]], ignore_index=True), diff.max(), chk


def mape(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    M = P.groupby(["period", "name", "origin"]).ape.mean().groupby(["period", "name"]).mean().unstack("period")
    return M[[p for p in PERIODS if p in M]]


def verdict(reb_lo, reb_hi, nor_lo):
    if reb_lo > 0:
        return "더 나은 입력" if nor_lo >= 0 else "판정 밖: 반등기 위, 평시 아래"
    return "전체 혼인이 나음" if reb_hi < 0 else "같음"


def summarize(raw):
    P, drift, chk = load_all(raw)
    M_chk = mape(chk)
    for d in ORDERS:
        got, want = M_chk.loc[f"{d} | total", REBOUND], mape(P).loc[f"{d} | total", REBOUND]
        print(f"Self-check {d} rebound, share = 1: MAPE {got:.3f} vs saved {want:.3f}")
    assert abs(M_chk.loc["d=1 | total", REBOUND] - 6.00) < 0.015, "share = 1 does not reproduce the E10 total"
    print(f"   max relative forecast gap vs saved total paths: {drift:.2e}")

    M = mape(P)
    M.index = pd.MultiIndex.from_tuples([tuple(n.split(" | ")) for n in M.index], names=["order", "input"])
    M = M.reindex(pd.MultiIndex.from_product([ORDERS, INPUTS], names=["order", "input"]))
    M.round(3).to_csv(OUT / "e49_mape.csv")

    rng = np.random.default_rng(49)
    by_target = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100).groupby(["period", "name", "target"]).ape.mean()
    rows = []
    for period in PERIODS:
        L = by_target[period].unstack("name")
        idx = stationary_idx(len(L), 6, 5000, rng)  # one matrix per period, shared by every comparison
        for d in ORDERS:
            for base, inputs in (("total", list(GROUPS)), ("none", ["total", *GROUPS])):
                for inp in inputs:
                    x = (L[f"{d} | {base}"] - L[f"{d} | {inp}"]).values
                    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
                    rows.append(dict(order=d, period=period, input=inp, vs=base, n_targets=len(x), gain=x.mean(), ci_lo=lo, ci_hi=hi))
    G = pd.DataFrame(rows)
    G.round(4).to_csv(OUT / "e49_gains.csv", index=False)

    coef = raw[(raw.period == REBOUND) & (raw.origin == rt.BLOCKS[REBOUND])].groupby("name")[["b_marr", "t_marr"]].first()
    fits = raw[~raw.name.str.endswith("| total")].drop_duplicates(["name", "period", "origin"])
    fits = fits[(fits.period == "official normal") | (fits.origin == fits.groupby("period").origin.transform("min"))]
    conv = fits.groupby("name").converged.agg(n_fits="size", n_not_converged=lambda c: int((~c.astype(bool)).sum()))
    rows = []
    g = G[G.vs == "total"].set_index(["order", "input", "period"])
    for d in ORDERS:
        for inp in ["total", *GROUPS]:
            n = f"{d} | {inp}"
            row = dict(order=d, input=inp, b_marr_2023_12=coef.loc[n, "b_marr"], t_marr_2023_12=coef.loc[n, "t_marr"])
            if inp != "total":
                reb, nor, c20 = (g.loc[(d, inp, p)] for p in (REBOUND, "official normal", "2020-12 start"))
                row |= dict(rebound_gain=reb.gain, rebound_lo=reb.ci_lo, rebound_hi=reb.ci_hi, normal_gain=nor.gain,
                            normal_lo=nor.ci_lo, normal_hi=nor.ci_hi, b2020_gain=c20.gain, b2020_lo=c20.ci_lo, b2020_hi=c20.ci_hi,
                            n_fits=conv.loc[n, "n_fits"], n_not_converged=conv.loc[n, "n_not_converged"],
                            verdict=verdict(reb.ci_lo, reb.ci_hi, nor.ci_lo))
            rows.append(row)
    S = pd.DataFrame(rows)
    S.round(4).to_csv(OUT / "e49_summary.csv", index=False)
    return M, G, S


if __name__ == "__main__":
    t0 = time.time()
    SHARES.round(5).rename_axis("year").to_csv(OUT / "e49_shares.csv")
    data = OUT / "e49_paths.csv"
    if "--summary-only" not in sys.argv:
        check_unpublished()
        tasks = [(d, inp, PERIODS) for d in ORDERS for inp in GROUPS] + [(d, "total", [REBOUND]) for d in ORDERS]
        with ProcessPoolExecutor(16) as ex:
            pd.concat(ex.map(run, tasks), ignore_index=True).to_csv(data, index=False)
    P = pd.read_csv(data, parse_dates=["origin", "target"])
    assert len(P) == (10 * 108 + 2 * 20) * 12 and P.actual.notna().all()
    M, G, S = summarize(P)
    pd.set_option("display.width", 220)
    print("Not converged (name, period: forecasts):\n",
          P[~P.converged].groupby(["name", "period"]).size().to_string() if (~P.converged).any() else " none")
    print("Shares 2015~2025\n", SHARES.loc[2015:].round(4).to_string())
    print("MAPE by origin (%)\n", M.round(2).to_string())
    print("Gains vs none, rebound and normal (points)\n",
          G[(G.vs == "none") & G.period.isin(["official normal", REBOUND])].round(3).to_string(index=False))
    print("Summary vs total marriages (points)\n", S.round(3).to_string(index=False))
    print(f"Run time {time.time() - t0:.0f} s")
