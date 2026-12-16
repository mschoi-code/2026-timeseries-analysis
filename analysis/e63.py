"""E63: SARIMAX with marriage lag weights (0-59 months) chosen by ridge / nonnegative lasso instead of a hand-picked window.

Design in sarimax_etc/notes/decisions.md. Run from the repo root: python -I analysis/e63.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e60  # noqa: E402  (also puts realtime on sys.path)
from e60 import NORMAL, PERIODS, REB, rt, stationary_idx  # noqa: E402

mo = rt.mo
LAGS = 60
DIFF = {"d=1": lambda s: s.diff(1).diff(12), "d=0": lambda s: s.diff(12)}
REFS = ["none", "9~32", "A2", "B1"]
BASES = ["d=1 | 9~32", "d=1 | A2"]


def lag_weights(order, est, known_to):
    """Regularized regression of differenced log births on differenced log marriages at lags 0..59, data <= known_to."""
    yb = DIFF[order](rt.y[:known_to])
    mz = DIFF[order](np.log(rt.m.marr[:known_to]))
    X = pd.concat({k: mz.shift(k) for k in range(LAGS)}, axis=1).reindex(yb.index)
    ok = yb.notna() & X.notna().all(axis=1)
    X, yv = X[ok], yb[ok]
    assert X.index.max() <= known_to and rt.m.marr[:known_to].index.max() <= known_to  # no data after known_to
    if est == "R":
        model, grid = Ridge(), np.logspace(-1, 5, 30)
    else:
        Z = (X - X.mean()) / X.std(ddof=0)
        amax = np.abs(Z.T @ (yv - yv.mean())).max() / len(yv)  # LassoCV's alpha_max
        model, grid = Lasso(positive=True, max_iter=200_000), amax * np.logspace(-3, 0, 30)
    pipe = make_pipeline(StandardScaler(), model)
    cv = GridSearchCV(pipe, {f"{type(model).__name__.lower()}__alpha": grid}, cv=TimeSeriesSplit(5, test_size=12),
                      scoring="neg_mean_squared_error").fit(X.to_numpy(), yv.to_numpy())
    best = cv.best_estimator_
    coef = best[-1].coef_ / best[0].scale_
    pos = np.clip(coef, 0, None)
    w = pos / pos.sum() if pos.sum() > 0 else None
    return dict(alpha=cv.best_params_.popitem()[1], coef=coef, w=w, n=len(yv), nonzero=int((np.abs(best[-1].coef_) > 0).sum()))


def path(model, o, res0, W):
    known_to, end = o - mo(rt.PUB_LAG), o + mo(12)
    idx = pd.date_range(rt.y.index[0], end, freq="MS")
    ex = None if W["w"] is None else e60.dl(W["w"], rt.extend_marr(known_to, end)).reindex(idx).rename("marr").to_frame()
    assert ex is None or ex.notna().all().all(), (model["name"], o)
    tr = rt.y[:known_to]
    r = rt.fit(tr, ex, model["spec"]) if res0 is None else res0.apply(tr, exog=None if ex is None else ex.loc[tr.index])
    fut = pd.date_range(known_to + mo(1), end, freq="MS")
    f = np.exp(r.get_forecast(len(fut), exog=None if ex is None else ex.loc[fut]).predicted_mean)
    return r, f[pd.date_range(o + mo(1), periods=12, freq="MS")]


def paths(model):
    rows, conv, wts = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings of the CV grid; final fits are recorded below

        def est(point, o):
            W = lag_weights(model["order"], model["est"], o - mo(rt.PUB_LAG))
            wts.append(pd.DataFrame(dict(name=model["name"], point=point, origin=o, alpha=W["alpha"], n=W["n"],
                                         nonzero=W["nonzero"], fallback_none=W["w"] is None, lag=range(LAGS),
                                         coef=W["coef"], w=np.zeros(LAGS) if W["w"] is None else W["w"])))
            return W

        def add(period, o, f):
            rows.append(pd.DataFrame(dict(name=model["name"], period=period, origin=o, target=f.index, h=range(1, 13),
                                          forecast=f.values, actual=rt.level[f.index].values)))

        for o in rt.NORMAL:
            r, f = path(model, o, None, est(NORMAL, o))
            conv.append(dict(name=model["name"], period=NORMAL, origin=o, converged=r.mle_retvals["converged"]))
            add(NORMAL, o, f)
        for label, start in rt.BLOCKS.items():
            o0 = pd.Timestamp(start)
            W, res0 = est(label, o0), None  # weights fixed at the first origin, like the coefficients
            for o in pd.date_range(o0, periods=20, freq="MS"):
                r, f = path(model, o, res0, W)
                if res0 is None:
                    res0 = r
                    conv.append(dict(name=model["name"], period=label, origin=o, converged=r.mle_retvals["converged"]))
                add(label, o, f)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(conv), pd.concat(wts, ignore_index=True)


MODELS = [dict(name=f"{d} | {e}", order=d, est=e, spec=spec) for d, spec in e60.ORDERS.items() for e in ("R", "L")]


def profile(Wt):
    rows = []
    for (name, point, o), g in Wt.groupby(["name", "point", "origin"]):
        w = g.sort_values("lag")["w"].to_numpy()
        rows.append(dict(name=name, point=point, origin=o, alpha=g["alpha"].iloc[0], nonzero=g["nonzero"].iloc[0],
                         fallback_none=g["fallback_none"].iloc[0], mean_lag=(w * np.arange(LAGS)).sum(),
                         **{f"{a}-{a + 5}": w[a:a + 6].sum() for a in range(0, LAGS, 6)}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    files = {k: OUT / f"e63_{k}.csv" for k in ("paths", "convergence", "weights")}
    if "--summary-only" not in sys.argv:
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(paths, MODELS))
        for i, k in enumerate(files):
            pd.concat([r[i] for r in res], ignore_index=True).to_csv(files[k], index=False)
    C = pd.read_csv(files["convergence"])
    print(f"SARIMAX fits not converged: {int((~C['converged']).sum())} of {len(C)}")
    if (~C["converged"]).any():
        print(C[~C["converged"]].to_string(index=False))
    Wt = pd.read_csv(files["weights"], parse_dates=["origin"])
    print(f"cells falling back to none: {int(Wt.groupby(['name', 'point', 'origin'])['fallback_none'].first().sum())}")

    P = pd.read_csv(files["paths"], parse_dates=["origin", "target"])
    P60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"])
    P = pd.concat([P, P60[P60["name"].isin([f"{d} | {r}" for d in e60.ORDERS for r in REFS])]], ignore_index=True)
    key = ["period", "origin", "target", "h"]
    assert (P.groupby(key)["actual"].nunique() == 1).all() and P.groupby(key).size().nunique() == 1
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    mape = P.groupby(["period", "name", "origin"]).ape.mean().groupby(["period", "name"]).mean().unstack("period")[PERIODS]
    for name, want in {"d=1 | none": (3.96, 9.52), "d=1 | 9~32": (4.57, 6.00), "d=1 | A2": (3.84, 5.85)}.items():
        got = (mape.loc[name, NORMAL], mape.loc[name, REB])
        assert all(abs(g - v) < .015 for g, v in zip(got, want)), f"{name}: {got} vs {want}"
    print("self-checks passed (E10 none 3.96 / 9.52, 9~32 4.57 / 6.00, E60 A2 3.84 / 5.85)")
    table = mape.copy()
    table.insert(0, "S", mape.mean(axis=1))
    table.insert(1, "worst", mape.max(axis=1))
    table.insert(2, "worst segment", mape.idxmax(axis=1))
    table.round(3).to_csv(OUT / "e63_mape.csv")

    rng = np.random.default_rng(63)
    tm = P.groupby(["period", "target", "name"]).ape.mean().unstack("name")
    idx = {p: stationary_idx(len(tm.loc[p]), 6, 5000, rng) for p in PERIODS}  # one draw set shared by all comparisons
    rows = []
    for c in [m["name"] for m in MODELS]:
        for ref in BASES:
            draws = np.mean([(tm.loc[p, ref] - tm.loc[p, c]).to_numpy()[idx[p]].mean(axis=1) for p in PERIODS], axis=0)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            rows.append({"model": c, "ref": ref, "S diff": table.loc[ref, "S"] - table.loc[c, "S"],
                         "target-month diff": np.mean([(tm.loc[p, ref] - tm.loc[p, c]).mean() for p in PERIODS]),
                         "lo": lo, "hi": hi, "verdict": "낫다" if lo > 0 else "나쁘다" if hi < 0 else "구분되지 않음"})
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "e63_summary.csv", index=False)
    Pr = profile(Wt)
    pd.set_option("display.width", 250)
    print(table[["S", "worst", "worst segment", NORMAL, REB]].round(2).to_string())
    print(S.round(2).to_string(index=False))
    print(Pr[Pr["origin"].isin(pd.to_datetime(["2015-12-01", "2023-12-01"]))].round(3).to_string(index=False))
    print(Pr.groupby("name")[["alpha", "nonzero", "mean_lag"]].describe().round(3).T.to_string())
