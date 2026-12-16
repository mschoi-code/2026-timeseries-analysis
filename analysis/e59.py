"""E59: which input carries the d=0 rebound gain, women 30~34 or log weekdays, across six segments and two training starts.

Design is in sarimax_etc/notes/decisions.md (E59). Run from the repo root: python -I analysis/e59.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
from e37_e38_e41 import ORDERS, PERIODS, paths, stationary_idx  # noqa: E402
import realtime as rt  # noqa: E402  (put on sys.path by e37_e38_e41)

STARTS = ["2005-01", "1991-01"]
INPUTS = {
    "none": {},
    "9~32": dict(kind="win", lo=9, hi=32),
    "9~32 + weekdays": dict(kind="win", lo=9, hi=32, calendar=True),
    "9~32 + women": dict(kind="win", lo=9, hi=32, women="safe"),
    "9~32 + weekdays + women": dict(kind="win", lo=9, hi=32, calendar=True, women="safe"),
    "women": dict(women="safe"),
}
ADDS = {"weekdays": "9~32 + weekdays", "women": "9~32 + women", "weekdays + women": "9~32 + weekdays + women"}
SENS = ["9~32 + women", "9~32 + weekdays + women"]
MAIN = ("2005-01", "d=1 | 9~32")
NORMAL, REB = "official normal", "rebound 2023-12"
VINTAGE = rt.VINTAGE
FIT = rt.fit
rt.log_wd = np.log(rt.weekdays(pd.date_range("1988-01-01", "2032-12-01", freq="MS")))  # realtime builds it from 2004 only


def models():
    return [dict(name=f"{d} | {inp}", spec=spec, calendar=False) | extra for d, spec in ORDERS.items() for inp, extra in INPUTS.items()]


def setup(start, vintage=VINTAGE):
    """Worker processes are reused across tasks, so every task sets the module globals it reads."""
    rt.y = np.log(rt.m.births[start:rt.REBOUND_END]).rename("y")
    rt.level = np.exp(rt.y)
    rt.VINTAGE = vintage


def coef_row(start, variant, name, period, origin, r):
    row = dict(start=start, variant=variant, name=name, period=period, origin=origin, converged=bool(r.mle_retvals["converged"]))
    for c in ("marr", "women", "weekdays"):
        row |= {f"b_{c}": r.params.get(c, np.nan), f"se_{c}": r.bse.get(c, np.nan)}
    return row


def run(task):
    start, model = task
    setup(start)
    fits = []
    rt.fit = lambda *a: fits.append(FIT(*a)) or fits[-1]  # realtime.path looks up fit at call time
    try:
        P = paths(model)
    finally:
        rt.fit = FIT
    origins = [*rt.NORMAL, *pd.to_datetime(list(rt.BLOCKS.values()))]
    periods = [NORMAL] * len(rt.NORMAL) + list(rt.BLOCKS)
    assert len(fits) == len(origins), (model["name"], len(fits))
    C = pd.DataFrame([coef_row(start, "base", model["name"], p, o, r) for p, o, r in zip(periods, origins, fits)])
    return P.assign(start=start, variant="base"), C


def run_sens(model):
    """Rebound only, projection vintage one month later: the 2023-12 coefficients see the extrapolated women path."""
    setup("2005-01", VINTAGE + rt.mo(1))
    rows, res0 = [], None
    for o in pd.date_range(rt.BLOCKS[REB], periods=20, freq="MS"):
        r, f = rt.path(None, model, o, res0=res0)
        if res0 is None:
            res0 = r
        rows.append(pd.DataFrame(dict(name=model["name"], period=REB, origin=o, target=f.index, h=range(1, 13),
                                      forecast=f.values, actual=rt.level[f.index].values)))
    C = pd.DataFrame([coef_row("2005-01", "vintage+1m", model["name"], REB, pd.Timestamp(rt.BLOCKS[REB]), res0)])
    return pd.concat(rows, ignore_index=True).assign(start="2005-01", variant="vintage+1m"), C


def summarize(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    base = P[P.variant == "base"]
    M = base.groupby(["start", "period", "name", "origin"]).ape.mean().groupby(["start", "period", "name"]).mean()
    names = [md["name"] for md in models()]
    T = M.unstack("period")[PERIODS].reindex(pd.MultiIndex.from_product([STARTS, names]))
    T.round(3).to_csv(OUT / "e59_mape.csv", index_label=["start", "name"])

    for n, p, want in [("d=1 | none", NORMAL, 3.96), ("d=1 | none", REB, 9.52), ("d=1 | 9~32", NORMAL, 4.57), ("d=1 | 9~32", REB, 6.00),
                       ("d=0 | 9~32 + weekdays + women", NORMAL, 4.95), ("d=0 | 9~32 + weekdays + women", REB, 4.42),
                       ("d=1 | 9~32 + weekdays + women", NORMAL, 4.54), ("d=1 | 9~32 + weekdays + women", REB, 6.59)]:
        assert abs(M["2005-01", p, n] - want) < 0.015, f"reference not reproduced: {n} {p} {M['2005-01', p, n]:.3f} vs {want}"

    tm = P.groupby(["variant", "start", "period", "name", "target"]).ape.mean()
    rng = np.random.default_rng(59)
    gains, idx = [], {}
    for period in PERIODS:
        L = tm.xs(("base", period), level=["variant", "period"]).unstack(["start", "name"])
        assert L.notna().all().all(), period
        idx[period] = stationary_idx(len(L), 6, 5000, rng)  # one draw set per period, shared by every comparison
        ci = lambda D: np.percentile(D[idx[period]].mean(1), [2.5, 97.5])

        def add(kind, start, name, ref, cand):
            D = (L[ref] - L[cand]).values
            lo, hi = ci(D)
            gains.append(dict(kind=kind, start=start, name=name, period=period, n_targets=len(D), gain=D.mean(),
                              gain_by_origin=M[ref[0], period, ref[1]] - M[cand[0], period, cand[1]], ci_lo=lo, ci_hi=hi))

        for s in STARTS:
            for d in ORDERS:
                for var, inp in ADDS.items():
                    add(f"(a) +{var}", s, f"{d} | {inp}", (s, f"{d} | 9~32"), (s, f"{d} | {inp}"))
            for n in names:
                if (s, n) != MAIN:
                    add("(b) vs main", s, n, MAIN, (s, n))
    G = pd.DataFrame(gains)

    S = P[P.variant == "vintage+1m"]
    So = S.groupby(["name", "origin"]).ape.mean().groupby("name").mean()
    Lr = tm.xs(("base", REB), level=["variant", "period"]).unstack(["start", "name"])
    Ls = tm.xs(("vintage+1m", "2005-01", REB), level=["variant", "start", "period"]).unstack("name")
    assert Ls.index.equals(Lr.index)
    sens = []
    for n in So.index:
        D = (Lr[MAIN] - Ls[n]).values
        lo, hi = np.percentile(D[idx[REB]].mean(1), [2.5, 97.5])
        sens.append(dict(kind="(b) vs main, vintage+1m", start="2005-01", name=n, period=REB, n_targets=len(D), gain=D.mean(),
                         gain_by_origin=M["2005-01", REB, MAIN[1]] - So[n], ci_lo=lo, ci_hi=hi, mape=So[n], mape_base=M["2005-01", REB, n]))
    G = pd.concat([G, pd.DataFrame(sens)], ignore_index=True)
    G.round(4).to_csv(OUT / "e59_gains.csv", index=False)

    g = G[G.kind == "(b) vs main"].set_index(["start", "name", "period"])
    a = G[G.kind.str.startswith("(a)")].set_index(["kind", "start", "name", "period"])
    rows = []
    for n in names:
        if n == MAIN[1]:
            continue
        rb = [g.loc[(s, n, REB)] for s in STARTS]
        nm = g.loc[("2005-01", n, NORMAL)]
        pos = int(sum(g.loc[("2005-01", n, p), "gain"] > 0 for p in PERIODS))
        c1, c2, c3 = all(r.ci_lo > 0 for r in rb), nm.ci_hi >= 0, pos >= 4
        verdict = "주 모델 후보" if c1 and c2 and c3 else "아님" if rb[0].ci_hi < 0 or nm.ci_hi < 0 else "판단 보류"
        rows.append(dict(name=n, normal_2005=M["2005-01", NORMAL, n], rebound_2005=M["2005-01", REB, n], rebound_1991=M["1991-01", REB, n],
                         reb_gain_2005=rb[0].gain, reb_lo_2005=rb[0].ci_lo, reb_hi_2005=rb[0].ci_hi,
                         reb_gain_1991=rb[1].gain, reb_lo_1991=rb[1].ci_lo, reb_hi_1991=rb[1].ci_hi,
                         normal_gain_2005=nm.gain, normal_lo_2005=nm.ci_lo, normal_hi_2005=nm.ci_hi,
                         positive_segments_2005=pos, c1=c1, c2=c2, c3=c3, verdict=verdict))
    for d in ORDERS:
        for var, inp in ADDS.items():
            r = [a.loc[(f"(a) +{var}", s, f"{d} | {inp}", REB)] for s in STARTS]
            rows.append(dict(name=f"{d} | contribution of {var}", reb_gain_2005=r[0].gain, reb_lo_2005=r[0].ci_lo, reb_hi_2005=r[0].ci_hi,
                             reb_gain_1991=r[1].gain, reb_lo_1991=r[1].ci_lo, reb_hi_1991=r[1].ci_hi,
                             verdict="반등기에 기여한다" if all(x.ci_lo > 0 for x in r) else "기여가 두 학습 시작 모두에서 확인되지 않는다"))
    Sm = pd.DataFrame(rows)
    Sm.round(4).to_csv(OUT / "e59_summary.csv", index=False)
    return T, G, Sm


if __name__ == "__main__":
    t0 = time.time()
    data = OUT / "e59_paths.csv"
    if "--summary-only" not in sys.argv:
        tasks = [(s, md) for s in STARTS for md in models()]
        sens = [md for md in models() if md["name"].split(" | ")[1] in SENS]
        with ProcessPoolExecutor(16) as ex:
            res = list(ex.map(run, tasks)) + list(ex.map(run_sens, sens))
        pd.concat([p for p, _ in res], ignore_index=True).to_csv(data, index=False)
        C = pd.concat([c for _, c in res], ignore_index=True)
        bad = C[~C.converged]
        print(f"{len(C)} estimated fits; not converged:\n", bad.to_string(index=False) if len(bad) else " none")
        C[C.period == REB].to_csv(OUT / "e59_coefs.csv", index=False)
    P = pd.read_csv(data, parse_dates=["origin", "target"])
    assert len(P) == (len(STARTS) * len(models()) * (8 + 5 * 20) + len(SENS) * 2 * 20) * 12 and P.actual.notna().all()
    T, G, Sm = summarize(P)
    print("self-checks passed (E10 3.96 / 9.52, 4.57 / 6.00; E32 full d0 4.95 / 4.42, full d1 4.54 / 6.59)")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("MAPE by origin (%)\n", T.round(2).to_string())
    print("Gains, rebound and normal\n", G[G.period.isin([NORMAL, REB])].round(2).to_string(index=False))
    print("Summary\n", Sm.round(2).to_string(index=False))
    print("Coefficients at the first rebound origin\n", pd.read_csv(OUT / "e59_coefs.csv").round(4).to_string(index=False))
    print(f"run time {time.time() - t0:.0f} s")
