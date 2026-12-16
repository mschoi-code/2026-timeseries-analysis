"""E46 normal and rebound evaluation with training from 1991-01 instead of 2005-01.

Design is in sarimax_etc/notes/decisions.md (E46). The 2005-01 version is read from the saved E38 forecasts.
Run: python -I analysis/e46.py [--summary-only]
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

VERSIONS = ["1991-01", "2005-01"]
INPUTS = {"none": None, "9~32": (9, 32), "12~35": (12, 35)}
WINS = ["9~32", "12~35"]
REBOUND = "rebound 2023-12"
FIT = rt.fit


def models():
    out = []
    for d, spec in ORDERS.items():
        for inp, win in INPUTS.items():
            model = dict(name=f"{d} | {inp}", spec=spec, calendar=False)
            if win:
                model |= dict(kind="win", lo=win[0], hi=win[1])
            out.append(model)
    return out


def use_start(start):
    rt.y = np.log(rt.m.births[start:rt.REBOUND_END]).rename("y")
    rt.level = np.exp(rt.y)


def fit_row(version, name, period, origin, r):
    b, se = r.params.get("marr", np.nan), r.bse.get("marr", np.nan)
    return dict(version=version, name=name, period=period, origin=origin, converged=bool(r.mle_retvals["converged"]),
                b_marr=b, se_marr=se, t_marr=b / se)


def run(model):
    """1991-01 forecast paths, plus every estimated fit (8 December origins, first origin of each block)."""
    use_start("1991-01")  # worker processes own their module globals
    fits = []
    rt.fit = lambda *a: fits.append(FIT(*a)) or fits[-1]  # realtime.path looks up fit at call time
    try:
        P = paths(model)
    finally:
        rt.fit = FIT
    origins = [*rt.NORMAL, *pd.to_datetime(list(rt.BLOCKS.values()))]
    periods = ["official normal"] * len(rt.NORMAL) + list(rt.BLOCKS)
    assert len(fits) == len(origins), (model["name"], len(fits))
    return P.assign(version="1991-01"), pd.DataFrame([fit_row("1991-01", model["name"], p, o, r) for p, o, r in zip(periods, origins, fits)])


def coefs_2005():
    """One refit per marriage model at the first rebound origin, 2005-01 training (the saved E38 file has no coefficients)."""
    use_start("2005-01")
    o = pd.Timestamp(rt.BLOCKS[REBOUND])
    return pd.DataFrame([fit_row("2005-01", md["name"], REBOUND, o, rt.path(None, md, o)[0]) for md in models() if md.get("kind")])


def summarize(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    by_origin = P.groupby(["version", "period", "name", "origin"]).ape.mean()
    M = by_origin.groupby(["version", "period", "name"]).mean()
    names = [md["name"] for md in models()]
    T = M.unstack("period")[PERIODS].reindex(pd.MultiIndex.from_product([VERSIONS, names]))
    T.round(3).to_csv(OUT / "e46_mape.csv", index_label=["version", "name"])

    for v, n, p, want, tol in [("2005-01", "d=1 | none", REBOUND, 9.52, 0.015), ("2005-01", "d=1 | 9~32", REBOUND, 6.00, 0.015),
                               ("2005-01", "d=1 | none", "official normal", 3.96, 0.015), ("2005-01", "d=1 | 9~32", "official normal", 4.57, 0.015),
                               ("1991-01", "d=1 | none", REBOUND, 8.21, 0.02), ("1991-01", "d=1 | 9~32", REBOUND, 6.58, 0.02)]:
        assert abs(M[v, p, n] - want) < tol, f"reference not reproduced: {v} {n} {p} {M[v, p, n]:.3f} vs {want}"

    by_target = P.groupby(["version", "period", "name", "target"]).ape.mean()
    rng = np.random.default_rng(46)
    gains, base = [], []
    for period in PERIODS:
        L = by_target.xs(period, level="period").unstack(["version", "name"])
        assert L.notna().all().all(), period
        idx = stationary_idx(len(L), 6, 5000, rng)  # one draw set per period, shared by versions, orders and windows
        ci = lambda D: np.percentile(D[idx].mean(1), [2.5, 97.5])
        for d in ORDERS:
            none = f"{d} | none"
            for v in VERSIONS:
                for w in WINS:
                    D = (L[(v, none)] - L[(v, f"{d} | {w}")]).values
                    lo, hi = ci(D)
                    gains.append(dict(version=v, order=d, window=w, period=period, n_targets=len(D),
                                      gain_by_origin=M[v, period, none] - M[v, period, f"{d} | {w}"], gain_by_target=D.mean(), ci_lo=lo, ci_hi=hi))
            D = (L[("2005-01", none)] - L[("1991-01", none)]).values  # positive: 1991-01 training is better
            lo, hi = ci(D)
            base.append(dict(order=d, period=period, mape_2005=M["2005-01", period, none], mape_1991=M["1991-01", period, none],
                             diff_by_origin=M["2005-01", period, none] - M["1991-01", period, none], diff_by_target=D.mean(), ci_lo=lo, ci_hi=hi))
    G, B = pd.DataFrame(gains), pd.DataFrame(base)
    g = G.set_index(["version", "order", "window", "period"])
    assert abs(g.loc[("2005-01", "d=1", "9~32", REBOUND), "gain_by_target"] - 3.80) < 0.015, "E38 target-month gain not reproduced"
    G.round(4).to_csv(OUT / "e46_gains.csv", index=False)
    B.round(4).to_csv(OUT / "e46_baseline.csv", index=False)

    W = G.pivot_table(index=["order", "window", "period"], columns="version", values=["gain_by_origin", "gain_by_target"], sort=False)
    sign = pd.DataFrame({f"same_sign_{k}": np.sign(W[(k, "1991-01")]) == np.sign(W[(k, "2005-01")]) for k in ("gain_by_origin", "gain_by_target")})
    return T, G, B, sign


if __name__ == "__main__":
    t0 = time.time()
    data = OUT / "e46_paths.csv"
    if "--summary-only" not in sys.argv:
        with ProcessPoolExecutor(16) as ex:
            res = list(ex.map(run, models()))
        pd.concat([p for p, _ in res], ignore_index=True).to_csv(data, index=False)
        C = pd.concat([*(f for _, f in res), coefs_2005()], ignore_index=True)
        C.to_csv(OUT / "e46_coefs.csv", index=False)
    C = pd.read_csv(OUT / "e46_coefs.csv")
    new = pd.read_csv(data, parse_dates=["origin", "target"])
    old = pd.read_csv(OUT / "e38_e41_paths.csv", parse_dates=["origin", "target"])
    old = old[old.name.isin(new.name.unique())].assign(version="2005-01")
    assert len(new) == len(old) == 6 * (8 + 5 * 20) * 12 and new.actual.notna().all()
    T, G, B, sign = summarize(pd.concat([new, old], ignore_index=True))

    pd.set_option("display.width", 200)
    bad = C[~C.converged]
    print(f"{len(C)} estimated fits; not converged:\n", bad.to_string(index=False) if len(bad) else " none")
    print("MAPE by origin (%)\n", T.round(2).to_string())
    print("Gain none - marriage (points), per target month with 95% stationary-bootstrap interval\n", G.round(2).to_string(index=False))
    print("Same gain sign in both versions\n", sign.to_string())
    print("Count over six periods\n", sign.groupby(level=["order", "window"], sort=False).sum().to_string())
    print("No-marriage baseline, 2005-01 minus 1991-01 MAPE (positive: 1991-01 better)\n", B.round(2).to_string(index=False))
    print("Marriage coefficient at the first rebound origin\n", C[C.period == REBOUND].dropna(subset=["b_marr"]).round(3).to_string(index=False))
    r = G.set_index(["version", "order", "window", "period"]).loc[("1991-01", "d=1", "9~32", REBOUND)]
    print(f"Verdict (1991-01, d=1, 9~32, rebound): gain {r.gain_by_target:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}] ->",
          "robust to training start" if r.ci_lo > 0 else "depends on training start")
    print(f"run time {time.time() - t0:.0f} s")
