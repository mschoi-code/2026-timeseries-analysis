"""E64: ensembles of different model families (SARIMAX, VARX, Holt-Winters, ridge panel, TimesFM) on the common harness.

Design in sarimax_etc/notes/decisions.md. Run from the repo root: python -I analysis/e64.py [--workers N] [--device cuda]
Writes analysis/e64_{paths,members,summary,corr,weights}.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import multiprocessing as mp
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
for d in ("evaluation", "var", "timesfm_e45", "global_e55"):  # python -I leaves script folders off sys.path
    sys.path.append(str(ROOT / d))
from harness import TRAIN_START, evaluate, mo  # noqa: E402

warnings.filterwarnings("ignore")
MEMBERS = ["M1", "M2", "M3", "M4", "M5"]
NAMES = {"M1": "M1 SARIMAX d=1 + 0~47", "M2": "M2 VARX-2 dummy", "M3": "M3 Holt-Winters mul",
         "M4": "M4 ridge all panel", "M5": "M5 TimesFM 3.0 X 2005", "main": "main d=1 + 9~32"}
# known (normal, rebound) MAPE: E60 A2, var/results_delay2 VARX-2 dummy, holt_winter lag2, E55, E45, E10
KNOWN = {"M1": (3.84, 5.85), "M2": (6.09, 7.89), "M3": (4.78, 10.45), "M4": (4.74, 7.97), "M5": (5.94, 8.25),
         "main": (4.57, 6.00)}
LAG = 2


class VarX2:
    """Team VARX-2 'dummy': (1-B) log (marriages, births), constant + 11 month dummies + d log women 30~34, p = 11."""

    def __init__(self):
        import var_model as vm
        self.vm = vm
        raw = vm.read_csv(ROOT / "var/data/monthly.csv")
        self.Xt = vm.exog_for(vm.build_exog(raw, ["women30_34"]), "dummy")

    def _levels(self, data):
        return np.log(data[["marr", "births"]][TRAIN_START:]).rename(columns={"marr": "marriages"})

    def fit(self, data):
        return self.vm.Model("dummy", self._levels(data), self.Xt, 11)

    def predict(self, state, data, targets):
        L = self._levels(data)
        steps = len(pd.date_range(L.index[-1] + mo(months=1), targets[-1], freq="MS"))
        return np.exp(state.forecast(L, self.Xt, steps)["births"])[targets]


class HoltWinters:
    """Team multiplicative Holt-Winters (holt_winters_mul_lag2.py SPEC); frozen params are re-smoothed on newer data."""
    SPEC = dict(error="mul", trend="add", seasonal="mul", damped_trend=False, seasonal_periods=12)

    def fit(self, data):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        y = data.births[TRAIN_START:]
        return ETSModel(y, **self.SPEC).fit(disp=False), y.index[-1]

    def predict(self, state, data, targets):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        res, end = state
        y = data.births[TRAIN_START:]
        if y.index[-1] != end:
            res = ETSModel(y, **self.SPEC).smooth(res.params)
        h = len(pd.date_range(y.index[-1] + mo(months=1), targets[-1], freq="MS"))
        return res.forecast(h)[targets]


def build(key, device):
    if key in ("M1", "main"):
        from check import Sarimax
        return Sarimax(NAMES[key], (0, 47) if key == "M1" else (9, 32))
    if key == "M2":
        return VarX2()
    if key == "M3":
        return HoltWinters()
    if key == "M4":
        from run_e55 import Global
        return Global("ridge", "all", "panel")
    import timesfm
    from run_e45 import STEPS, TimesFM
    m3 = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=device)
    return TimesFM("3.0", lambda y, cov: m3.predict(y, STEPS, past_future_covariates=cov).forecast, pd.Timestamp("2005-01-01"), x=True)


def run(job):
    key, device = job
    m = build(key, device)
    m.name = NAMES[key]
    _, _, s, p = evaluate([m], lag=LAG, paths=True)
    print(f"done {key}", flush=True)
    return key, s, p


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


def stack(F, y):
    """Non-negative weights summing to 1 minimising squared error of the weighted log forecast."""
    k = F.shape[1]
    obj = lambda w: np.sum((y - F @ w) ** 2)  # noqa: E731
    r = minimize(obj, np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                 constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)], options=dict(ftol=1e-14, maxiter=1000))
    w = np.clip(r.x, 0, None)
    w /= w.sum()
    assert r.success and obj(w) <= obj(np.full(k, 1 / k)) + 1e-12, r
    return w


def c3_weights(LF, ly):
    """Per origin: weights fitted on earlier normal forecasts whose targets are published by origin - 2 months."""
    normal = LF.loc["normal"]
    rows = []
    for period, origins in (("normal", sorted(normal.index.unique("origin"))),
                            ("rebound", sorted(LF.loc["rebound"].index.unique("origin")))):
        for o in origins:
            if period == "rebound":
                o_fit = origins[0]  # fitted once at the first rebound origin, then fixed
            else:
                o_fit = o
            known = o_fit - mo(months=LAG)
            pool = normal[(normal.index.get_level_values("origin") < o_fit) & (normal.index.get_level_values("target") <= known)]
            assert (pool.index.get_level_values("target") <= known).all()
            n = len(pool)
            w = np.full(len(MEMBERS), 1 / len(MEMBERS)) if n < 12 else stack(pool[MEMBERS].to_numpy(), ly.loc["normal"].loc[pool.index].to_numpy())
            rows.append(dict(period=period, origin=o, fit_origin=o_fit, n_train=n, **dict(zip(MEMBERS, w))))
    return pd.DataFrame(rows)


def per_origin(P):
    e = P.forecast - P.actual
    g = P.assign(ape=e.abs() / P.actual * 100, se=e**2, pe=e / P.actual * 100).groupby(["name", "period", "origin"])
    o = pd.DataFrame(dict(mape=g.ape.mean(), rmse=np.sqrt(g.se.mean()), bias=g.pe.mean()))
    return o.groupby(["name", "period"]).mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    keys = ["M5", "M4", "M1", "main", "M2", "M3"]  # slow first
    with ProcessPoolExecutor(min(a.workers, 6), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(run, [(k, a.device) for k in keys]))
    P = pd.concat([p for _, _, p in res], ignore_index=True)

    # member reproduction (harness metrics as returned, untouched)
    S = pd.concat([s for _, s, _ in res]).pivot_table(index="name", columns="period", values=["mape", "rmse", "bias"])
    rep = []
    for k in [*MEMBERS, "main"]:
        r = S.loc[NAMES[k]]
        rep.append(dict(key=k, name=NAMES[k], normal=r[("mape", "normal")], rebound=r[("mape", "rebound")],
                        known_normal=KNOWN[k][0], known_rebound=KNOWN[k][1],
                        normal_rmse=r[("rmse", "normal")], rebound_rmse=r[("rmse", "rebound")], rebound_bias=r[("bias", "rebound")]))
    R = pd.DataFrame(rep)
    R["max_abs_diff"] = np.maximum((R.normal - R.known_normal).abs(), (R.rebound - R.known_rebound).abs())
    R["reproduced"] = R.max_abs_diff <= .05
    # M1 against E60's own code path (saved d=1 | A2 forecasts)
    e60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"])
    e60 = e60[(e60.name == "d=1 | A2") & e60.period.isin(["official normal", "rebound 2023-12"])]
    e60 = e60.assign(name="M1 E60 code", period=e60.period.map({"official normal": "normal", "rebound 2023-12": "rebound"}))
    m1 = P[P.name == NAMES["M1"]].set_index(["period", "origin", "target"])
    gap = (m1.forecast / e60.set_index(["period", "origin", "target"]).forecast.reindex(m1.index) - 1).abs().max()
    e60m = per_origin(e60).mape
    R = pd.concat([R, pd.DataFrame([dict(key="M1 (E60 code)", name="M1 E60 code", normal=e60m["M1 E60 code", "normal"],
                                         rebound=e60m["M1 E60 code", "rebound"], known_normal=3.84, known_rebound=5.85,
                                         max_abs_diff=float(gap * 100))])], ignore_index=True)  # max_abs_diff here = max |path gap| in %
    R.to_csv(OUT / "e64_members.csv", index=False)

    # combinations on log forecasts
    key = ["period", "origin", "target", "h"]
    W = P.pivot_table(index=key, columns="name", values="forecast").rename(columns={v: k for k, v in NAMES.items()})
    A = P.groupby(key).actual.first()
    assert (P.groupby(key).actual.nunique() == 1).all() and W.notna().all().all() and len(W) == 12 * 28
    LF, ly = np.log(W), np.log(A)
    Wt = c3_weights(LF, ly)
    Wt.round(4).to_csv(OUT / "e64_weights.csv", index=False)
    wmap = Wt.set_index(["period", "origin"])[MEMBERS]
    C = {"C1": LF[MEMBERS].mean(axis=1), "C2": LF[["M1", "M2", "M3", "M4"]].mean(axis=1),
         "C3": (LF[MEMBERS] * wmap.reindex(LF.index.droplevel(["target", "h"])).to_numpy()).sum(axis=1),
         "C4": LF[MEMBERS].median(axis=1)}
    F = pd.concat([W[[*MEMBERS, "main"]], pd.DataFrame({k: np.exp(v) for k, v in C.items()})], axis=1).rename_axis(columns="model")
    paths = F.stack().rename("forecast").reset_index().merge(
        A.rename("actual").reset_index(), on=key)
    paths.to_csv(OUT / "e64_paths.csv", index=False)

    # metrics (origin MAPE averaged over origins, as the harness does)
    M = per_origin(paths.rename(columns={"model": "name"})).unstack("period")
    for k in [*MEMBERS, "main"]:  # same numbers as the harness summary
        assert np.allclose(M.loc[k, ("mape", "normal")], R.set_index("key").loc[k, "normal"])
    T = pd.DataFrame({"normal": M[("mape", "normal")], "rebound": M[("mape", "rebound")]})
    T["S2"] = T.mean(axis=1)
    T["worst"] = T[["normal", "rebound"]].max(axis=1)
    T["normal_rmse"], T["rebound_rmse"], T["rebound_bias"] = M[("rmse", "normal")], M[("rmse", "rebound")], M[("bias", "rebound")]

    # stationary bootstrap of target-month loss differences (ref - candidate)
    ape = (F.sub(A, axis=0).abs().div(A, axis=0) * 100)
    tm = ape.groupby(level=["period", "target"]).mean()
    rng = np.random.default_rng(64)
    idx = {p: stationary_idx(len(tm.loc[p]), 6, 5000, rng) for p in ("normal", "rebound")}
    for ref in ("M1", "main"):
        for c in [k for k in F.columns if k != ref]:
            d = {p: (tm.loc[p, ref] - tm.loc[p, c]).to_numpy() for p in idx}
            draws = {p: d[p][idx[p]].mean(axis=1) for p in idx}
            draws["S2"] = (draws["normal"] + draws["rebound"]) / 2
            pt = {p: d[p].mean() for p in idx}
            pt["S2"] = (pt["normal"] + pt["rebound"]) / 2
            for p, dr in draws.items():
                lo, hi = np.percentile(dr, [2.5, 97.5])
                T.loc[c, f"vs {ref} {p}"] = pt[p]
                T.loc[c, f"vs {ref} {p} lo"], T.loc[c, f"vs {ref} {p} hi"] = lo, hi
    T.round(4).to_csv(OUT / "e64_summary.csv")

    # descriptive: correlation of signed % errors (target-month means, as in E62)
    err = (W[MEMBERS].sub(A, axis=0).div(A, axis=0) * 100).groupby(level=["period", "target"]).mean()
    corr = pd.concat({p: err.loc[p].corr() for p in ("normal", "rebound")})
    corr.round(3).to_csv(OUT / "e64_corr.csv")

    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))
    print(f"check.py-style self-checks: M1 harness vs E60 code max path gap {gap * 100:.4f}%")
    print(T[["normal", "rebound", "S2", "worst", "rebound_bias"]].round(2).to_string())
    cols = [f"vs {r} {p}{s}" for r in ("M1", "main") for p in ("normal", "rebound", "S2") for s in ("", " lo", " hi")]
    print(T[cols].round(2).to_string())
    print(corr.round(2).to_string())
    for p in ("normal", "rebound"):
        c = corr.loc[p].to_numpy()
        print(p, "mean pairwise corr", round(c[np.triu_indices(5, 1)].mean(), 3))
    print(Wt.round(3).to_string(index=False))
