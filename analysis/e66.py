"""E66: women population by age window (25~29, 30~34, 35~39, 25~39, age-weighted 15~49) against no women.

Design is in sarimax_etc/notes/decisions.md (E66). Run from the repo root: python -I analysis/e66.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
from e37_e38_e41 import ORDERS, PERIODS, stationary_idx  # noqa: E402  (puts sarimax_etc/scripts on sys.path)
import realtime as rt  # noqa: E402
import population_variable as pv  # noqa: E402

mo = rt.mo
NORMAL, REB = "official normal", "rebound 2023-12"
STARTS = ["2005-01", "1991-01"]
MARR = {"9~32": (9, 32), "A2": (0, 47)}
BANDS = pv.BANDS  # July 1 mid-year values, linear between (the common.women_30_34 rule)
WOMEN = {"W25": np.log(BANDS["25 - 29세"]), "W30": np.log(BANDS["30 - 34세"]), "W35": np.log(BANDS["35 - 39세"]),
         "W2539": np.log(BANDS["25 - 29세"] + BANDS["30 - 34세"] + BANDS["35 - 39세"])}
VARS = ["none", *WOMEN, "WAW"]
assert WOMEN["W30"].index.equals(rt.log_w.index) and np.allclose(WOMEN["W30"], rt.log_w), "W30 is not the existing women series"
CELLS = [(s, d, mk, w) for s in STARTS for d in ORDERS for mk in MARR for w in VARS if s == "2005-01" or d == "d=1"]
name = lambda d, mk, w: f"{d} | {mk} | {w}"


def setup(start):
    """Worker processes are reused across tasks, so every task sets the module globals realtime reads."""
    rt.y = np.log(rt.m.births[start:rt.REBOUND_END]).rename("y")
    rt.level = np.exp(rt.y)


def women_log(w, wo):
    return pv.exposure(pv.weight_year(wo)) if w == "WAW" else WOMEN[w]


def path(cell, o, wo, res0=None):
    """wo: origin whose published rates set the WAW weights (the first origin in frozen segments)."""
    _, d, mk, w = cell
    lo, hi = MARR[mk]
    ex, known_to = rt.frames(dict(name=name(d, mk, w), calendar=False, kind="win", lo=lo, hi=hi), o)
    if w != "none":
        ex["women"] = pv.safe(women_log(w, wo), o, known_to, ex.index)  # same vintage proxy as realtime.women_series
    assert ex.notna().all().all(), (cell, o)
    tr = rt.y[:known_to]
    r = rt.fit(tr, ex, ORDERS[d]) if res0 is None else res0.apply(tr, exog=ex.loc[tr.index])
    fut = ex.loc[known_to + mo(1):]
    f = np.exp(r.get_forecast(len(fut), exog=fut).predicted_mean)
    return r, f[pd.date_range(o + mo(1), periods=12, freq="MS")]


def run(cell):
    s, d, mk, w = cell
    setup(s)
    rows, fits = [], []

    def add(period, o, wo, res0=None):
        r, f = path(cell, o, wo, res0)
        if res0 is None:
            fits.append(dict(start=s, name=name(d, mk, w), order=d, marr=mk, women=w, period=period, origin=o,
                             weight_year=pv.weight_year(wo) if w == "WAW" else np.nan, converged=bool(r.mle_retvals["converged"]),
                             b_women=r.params.get("women", np.nan), se_women=r.bse.get("women", np.nan),
                             b_marr=r.params["marr"], se_marr=r.bse["marr"]))
        rows.append(pd.DataFrame(dict(start=s, name=name(d, mk, w), period=period, origin=o, target=f.index, h=range(1, 13),
                                      forecast=f.values, actual=rt.level[f.index].values)))
        return r

    for o in rt.NORMAL:
        add(NORMAL, o, o)
    for label, start in rt.BLOCKS.items():
        o0, res0 = pd.Timestamp(start), None
        for o in pd.date_range(o0, periods=20, freq="MS"):
            r = add(label, o, o0, res0)
            if res0 is None:
                res0 = r
    return pd.concat(rows, ignore_index=True), pd.DataFrame(fits)


def summarize(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    M = P.groupby(["start", "name", "period", "origin"]).ape.mean().groupby(["start", "name", "period"]).mean()
    T = M.unstack("period")[PERIODS]
    T.insert(0, "worst", T.max(axis=1))
    T.insert(0, "S", T[PERIODS].mean(axis=1))
    T = T.reindex(pd.MultiIndex.from_tuples([(s, name(d, mk, w)) for s, d, mk, w in CELLS], names=["start", "name"]))
    T.round(3).to_csv(OUT / "e66_mape.csv")

    for n, want in [("d=1 | 9~32 | none", (4.57, 6.00)), ("d=1 | 9~32 | W30", (4.65, 5.49)),
                    ("d=0 | 9~32 | W30", (4.78, 4.73)), ("d=1 | A2 | none", (3.84, 5.85))]:
        got = T.loc[("2005-01", n), [NORMAL, REB]].to_numpy()
        assert np.all(np.abs(got - want) < .015), f"reference not reproduced: {n} {got.round(3)} vs {want}"

    tm = P.groupby(["period", "start", "name", "target"]).ape.mean()
    rng = np.random.default_rng(66)
    L = {p: tm.loc[p].unstack(["start", "name"]) for p in PERIODS}
    assert all(x.notna().all().all() for x in L.values())
    idx = {p: stationary_idx(len(L[p]), 6, 5000, rng) for p in PERIODS}  # one draw set per period, shared by every comparison
    rows = []
    for s, d, mk, w in CELLS:
        if w == "none":
            continue
        ref, cand = (s, name(d, mk, "none")), (s, name(d, mk, w))
        draws = {}
        for p in PERIODS:
            D = (L[p][ref] - L[p][cand]).to_numpy()  # positive: the women variable helps
            draws[p] = D[idx[p]].mean(axis=1)
            lo, hi = np.percentile(draws[p], [2.5, 97.5])
            rows.append(dict(start=s, order=d, marr=mk, women=w, period=p, gain=T.loc[ref, p] - T.loc[cand, p],
                             gain_target=D.mean(), ci_lo=lo, ci_hi=hi))
        lo, hi = np.percentile(np.mean(list(draws.values()), axis=0), [2.5, 97.5])
        rows.append(dict(start=s, order=d, marr=mk, women=w, period="S", gain=T.loc[ref, "S"] - T.loc[cand, "S"],
                         gain_target=np.mean([r["gain_target"] for r in rows[-len(PERIODS):]]), ci_lo=lo, ci_hi=hi))
    G = pd.DataFrame(rows)
    G.round(4).to_csv(OUT / "e66_gains.csv", index=False)

    g = G.set_index(["start", "order", "marr", "women", "period"])
    out = []
    for d in ORDERS:
        for mk in MARR:
            helps = {}
            for w in VARS[1:]:
                row = dict(order=d, marr=mk, women=w)
                for key, p in (("S", "S"), ("normal", NORMAL), ("rebound", REB)):
                    a = g.loc[("2005-01", d, mk, w, p)]
                    row |= {f"{key}_gain_2005": a.gain, f"{key}_lo_2005": a.ci_lo, f"{key}_hi_2005": a.ci_hi}
                    if d == "d=1":
                        b = g.loc[("1991-01", d, mk, w, p)]
                        row |= {f"{key}_gain_1991": b.gain, f"{key}_lo_1991": b.ci_lo, f"{key}_hi_1991": b.ci_hi}
                for key in ("S", "rebound"):
                    row[f"helps_{key}"] = bool(row[f"{key}_lo_2005"] > 0 and (d == "d=0" or row[f"{key}_gain_1991"] > 0))
                row["positive_segments_2005"] = int(sum(g.loc[("2005-01", d, mk, w, p), "gain"] > 0 for p in PERIODS))
                helps[w] = row
                out.append(row)
            for key in ("S", "rebound"):
                h = {w: helps[w][f"helps_{key}"] for w in helps}
                verdict = ("30~34세에 한정된다" if h["W30"] and not h["W2539"] and not h["WAW"] else
                           "W30이 돕지 않아 해당 없음" if not h["W30"] else "30~34세에 한정되지 않는다")
                out.append(dict(order=d, marr=mk, women=f"verdict ({key})", verdict=verdict,
                                helping=", ".join(w for w, v in h.items() if v) or "none"))
    Sm = pd.DataFrame(out)
    Sm.round(4).to_csv(OUT / "e66_summary.csv", index=False)
    return T, G, Sm


if __name__ == "__main__":
    t0 = time.time()
    data, coef_file = OUT / "e66_paths.csv", OUT / "e66_coefs.csv"
    if "--summary-only" not in sys.argv:
        with ProcessPoolExecutor(6) as ex:
            res = list(ex.map(run, CELLS))
        pd.concat([p for p, _ in res], ignore_index=True).to_csv(data, index=False)
        pd.concat([c for _, c in res], ignore_index=True).to_csv(coef_file, index=False)
    C = pd.read_csv(coef_file)
    bad = C[~C.converged]
    print(f"{len(C)} estimated fits; not converged:", "\n" + bad.to_string(index=False) if len(bad) else "none")
    P = pd.read_csv(data, parse_dates=["origin", "target"])
    assert len(P) == len(CELLS) * (8 + 5 * 20) * 12 and P.actual.notna().all()
    T, G, Sm = summarize(P)
    print("self-checks passed (E10 9~32 4.57 / 6.00, E59 d=1 W30 4.65 / 5.49, d=0 W30 4.78 / 4.73, E60 A2 3.84 / 5.85)")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("MAPE (%)\n", T.round(2).to_string())
    print("Gains vs no women (S and segments)\n", G.round(2).to_string(index=False))
    print("Summary\n", Sm.round(2).to_string(index=False))
    print("Coefficients at the first rebound origin\n",
          C[(C.period == REB)].drop(columns=["period", "origin", "name"]).round(4).to_string(index=False))
    print(f"run time {time.time() - t0:.0f} s")
