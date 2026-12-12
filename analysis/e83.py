"""E83: bagged SARIMAX (Bergmeir, Hyndman & Benitez 2016): STL + moving-block bootstrap of the remainder, main model fit
on each of 50 series (the original included), log forecasts averaged.

Design in sarimax_etc/notes/decisions.md (E83). Same origins and coefficient freezing as e54.paths.
Run from the repo root: nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I analysis/e83.py   (E83_WORKERS, default 12)
Writes analysis/e83_paths.csv, analysis/e83_summary.csv, analysis/e83_fits.csv.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e84  # noqa: E402  (compare_main, check_same_cells, rt)

rt = e84.rt
B, BLOCK, SEED = 50, 24, 83
MODEL = dict(name="bag", spec=rt.D1, calendar=False, kind="win", lo=0, hi=47)


def bootstrap(y, rng):
    """B log series: member 0 is y itself, the rest are trend + seasonal + moving-block-bootstrapped STL remainder."""
    st = STL(y, period=12, robust=True).fit()
    base, rem = (st.trend + st.seasonal).to_numpy(), st.resid.to_numpy()
    n, out = len(y), [y]
    for _ in range(B - 1):
        starts = rng.integers(0, n - BLOCK + 1, size=n // BLOCK + 2)
        r = np.concatenate([rem[s:s + BLOCK] for s in starts])
        off = rng.integers(0, BLOCK)
        out.append(pd.Series(base + r[off:off + n], index=y.index))
    return out


def origin_paths(o, members, res0=None):
    """Forecasts of each member at origin o; fits when res0 is None, else applies the frozen member results."""
    ex, known_to = rt.frames(MODEL, o)
    tr = rt.y[:known_to]
    fut = ex.loc[known_to + rt.mo(1):]
    tg = pd.date_range(o + rt.mo(1), periods=12, freq="MS")
    logs, fits, conv = [], [], []
    for b, yb in enumerate(members):
        assert yb.index.equals(tr.index)
        if res0 is None:
            r = rt.fit(yb, ex, MODEL["spec"])
            conv.append(bool(r.mle_retvals["converged"]))
        else:
            r = res0[b].apply(yb, exog=ex.loc[tr.index])
        fits.append(r)
        logs.append(r.get_forecast(len(fut), exog=fut).predicted_mean[tg].to_numpy())
    return np.array(logs), fits, conv, tg


def rows_of(period, o, logs, tg):
    a = rt.level[tg].to_numpy()
    base = dict(period=period, origin=o, target=tg, h=range(1, 13), actual=a)
    return [pd.DataFrame(base | dict(name="bag member 0", forecast=np.exp(logs[0]))),
            pd.DataFrame(base | dict(name="d=1 | 0~47 bagged mean", forecast=np.exp(logs.mean(axis=0)))),
            pd.DataFrame(base | dict(name="d=1 | 0~47 bagged median", forecast=np.exp(np.median(logs, axis=0))))]


def job(task):
    kind, key, idx = task
    rng = np.random.default_rng(np.random.SeedSequence([SEED, idx]))
    rows, conv = [], []
    if kind == "normal":
        o = key
        logs, _, c, tg = origin_paths(o, bootstrap(rt.y[:o - rt.mo(rt.PUB_LAG)], rng))
        rows += rows_of("official normal", o, logs, tg)
        conv += c
    else:
        res0 = None
        for o in pd.date_range(rt.BLOCKS[key], periods=20, freq="MS"):
            members = bootstrap(rt.y[:o - rt.mo(rt.PUB_LAG)], rng)
            logs, fits, c, tg = origin_paths(o, members, res0)
            if res0 is None:
                res0, conv = fits, c
            rows += rows_of(key, o, logs, tg)
    return pd.concat(rows, ignore_index=True), dict(task=f"{kind} {key}", fits=len(conv), converged=sum(conv))


if __name__ == "__main__":
    tasks = [("normal", o, i) for i, o in enumerate(rt.NORMAL)] + [("block", k, 100 + i) for i, k in enumerate(rt.BLOCKS)]
    with ProcessPoolExecutor(int(os.environ.get("E83_WORKERS", 12))) as ex:
        res = list(ex.map(job, tasks))
    P = pd.concat([r[0] for r in res], ignore_index=True)
    F = pd.DataFrame([r[1] for r in res])

    m0 = P[P.name == "bag member 0"]
    ref = e84.main_paths()
    c = m0.merge(ref, on=["period", "origin", "target"], suffixes=("", "_ref"))
    assert len(c) == len(ref) and np.allclose(c.forecast, c.forecast_ref, rtol=1e-6), "member 0 does not reproduce E60 A2"
    P = P[P.name != "bag member 0"]
    e84.check_same_cells(P)
    names = ["d=1 | 0~47 bagged mean", "d=1 | 0~47 bagged median"]
    Mt, S = e84.compare_main(P, names, SEED)

    P.to_csv(OUT / "e83_paths.csv", index=False)
    S.to_csv(OUT / "e83_summary.csv", index=False)
    F.to_csv(OUT / "e83_fits.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"member 0 reproduces E60 A2; fits {F.fits.sum()}, converged {F.converged.sum()}\n")
    print("MAPE\n", Mt.round(2).to_string())
    print("\nmain - bagged (positive = bagged better)\n", S.round(2).to_string(index=False))
