"""E76: the 2026-11-06 order rule rerun with the main model's marriage input 0~47 (d=1 only).

Design in sarimax_etc/notes/decisions.md (E76). Stage 1 reuses 01_box_jenkins.pick (never its main block, which writes
sarimax_etc/reports/); the six-period evaluation reuses e54.paths.
Run from the repo root: python -I analysis/e76.py
Writes analysis/e76_grid.csv, analysis/e76_stage2.csv, analysis/e76_summary.csv (+ e76_paths.csv when a new order is evaluated).
"""
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e54  # noqa: E402  (paths(), PERIODS, stationary_idx; realtime as e54.rt)

rt = e54.rt
_spec = importlib.util.spec_from_file_location("box_jenkins", OUT.parent / "sarimax_etc/src/01_box_jenkins.py")
bj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bj)  # module level only loads data; its writers sit under __main__

Y = np.log(rt.m.births["2005-01":bj.SELECT_END]).rename("y")
XS = pd.DataFrame({"marr": rt.window(0, 47, rt.m.marr)}).reindex(Y.index)
assert XS.notna().all().all() and np.allclose(Y.values, bj.y.values)
SPECS = [dict(order=(p, 1, q), seasonal_order=(P, 1, Q, bj.S), trend=None) for p, q, P, Q in itertools.product(range(3), range(3), range(2), range(2))]
PROPOSAL = bj.PROPOSAL
assert bj.label(PROPOSAL) == bj.label(rt.D1) == "(0,1,1)(0,1,1)12"


def grid_job(args):
    """One grid cell on 2005-01~2015-12: AIC and Ljung-Box (as bj.job + bj.diagnose, with or without the 0~47 input)."""
    spec, with_x = args
    base = dict(input="0~47" if with_x else "none", model=bj.label(spec), d=1, spec=spec)
    try:
        r = bj.fit(Y, XS if with_x else None, spec)
    except Exception as e:  # keep the cell; pick() skips non-converged fits
        return base | dict(k=np.nan, aic=np.nan, bic=np.nan, converged=False, lb12=np.nan, lb24=np.nan, err=str(e)[:60])
    u = pd.Series(r.resid, index=Y.index).iloc[r.loglikelihood_burn:]
    n_arma = sum(spec["order"][i] for i in (0, 2)) + sum(spec["seasonal_order"][i] for i in (0, 2))
    lb = acorr_ljungbox(u, lags=[12, 24], model_df=n_arma)["lb_pvalue"].round(3).tolist()
    return base | dict(k=len(r.params), aic=r.aic, bic=r.bic, converged=bool(r.mle_retvals["converged"]), lb12=lb[0], lb24=lb[1])


def select(g):
    """bj.pick on one grid; its diagnose calls are served from the grid's Ljung-Box values (same deterministic fits)."""
    lb = {r.model: dict(lb12=r.lb12, lb24=r.lb24) for r in g.itertuples()}
    bj.diagnose = lambda spec, calendar, with_x: (None, lb[bj.label(spec)])
    spec, n_rejected = bj.pick(g, False)
    return spec, bj.passes(lb[bj.label(spec)]), n_rejected


def model(spec):
    return dict(name=f"d=1 | 0~47 | {bj.label(spec)}", spec=spec, calendar=False, kind="win", lo=0, hi=47)


def origin_metrics(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100, se=(P.forecast - P.actual) ** 2)
    by_o = P.groupby(["name", "period", "origin"]).agg(mape=("ape", "mean"), mse=("se", "mean"))
    by_o["rmse"] = np.sqrt(by_o.mse)
    return by_o.groupby(["name", "period"])[["mape", "rmse"]].mean()


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as ex:
        G = pd.DataFrame(list(ex.map(grid_job, [(s, w) for w in (False, True) for s in SPECS])))
    print(f"grid fits {len(G)}, not converged {int((~G.converged).sum())}")
    picks = {}
    for inp, g in G.groupby("input"):
        picks[inp] = select(g)
    spec0, ok0, _ = picks["none"]
    assert (bj.label(spec0), ok0) == ("(2,1,2)(0,1,1)12", True), ("11-06 d=1 pick not reproduced", bj.label(spec0), ok0)
    print("reproduced the 11-06 d=1 pick without regressors: (2,1,2)(0,1,1)12, Ljung-Box passed")
    spec1, ok1, rej1 = picks["0~47"]
    G["picked"] = [m == bj.label(picks[i][0]) for m, i in zip(G.model, G.input)]

    cands = [spec1] if bj.label(spec1) == bj.label(PROPOSAL) else [spec1, PROPOSAL]
    with ProcessPoolExecutor(len(cands)) as ex:
        res = list(ex.map(e54.paths, [model(s) for s in cands]))
    P = pd.concat([r[0] for r in res], ignore_index=True)
    AIC = pd.concat([r[1] for r in res], ignore_index=True)
    assert AIC.converged.all(), AIC[~AIC.converged]
    Mt = origin_metrics(P)
    main = model(PROPOSAL)["name"]
    assert abs(Mt.loc[(main, "official normal"), "mape"] - 3.84) < .015 and abs(Mt.loc[(main, "rebound 2023-12"), "mape"] - 5.85) < .015
    e60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"]).query("name == 'd=1 | A2'")
    chk = P[P.name == main].merge(e60, on=["period", "origin", "target"], suffixes=("", "_e60"))
    assert len(chk) == len(e60)
    print(f"reproduced E60 A2 (3.84 / 5.85); max relative forecast difference {((chk.forecast / chk.forecast_e60) - 1).abs().max():.1e}")

    # stage 2: Ljung-Box passers first, then the lowest normal MAPE, ties within 0.1 go to the lower RMSE
    g1 = G[G.input == "0~47"].set_index("model")
    S2 = pd.DataFrame([dict(model=bj.label(s), lb12=g1.at[bj.label(s), "lb12"], lb24=g1.at[bj.label(s), "lb24"],
                            lb_ok=bj.passes(g1.loc[bj.label(s)]), normal_mape=Mt.loc[(model(s)["name"], "official normal"), "mape"],
                            normal_rmse=Mt.loc[(model(s)["name"], "official normal"), "rmse"]) for s in cands])
    pool = S2[S2.lb_ok] if S2.lb_ok.any() else S2
    best = pool.sort_values("normal_mape").iloc[0]
    near = pool[pool.normal_mape < best.normal_mape + 0.1]
    chosen = near.sort_values("normal_rmse").iloc[0].model
    S2["chosen"] = S2.model == chosen
    S2["flag"] = "" if S2.lb_ok.any() else "진단 미통과"

    rows = []
    if len(cands) == 2:
        new = model(spec1)["name"]
        P["ape"] = (P.forecast - P.actual).abs() / P.actual * 100
        tl = P.groupby(["name", "period", "target"]).ape.mean()
        rng = np.random.default_rng(76)
        draws = []
        for p in e54.PERIODS:
            D = (tl.loc[(main, p)] - tl.loc[(new, p)]).to_numpy()
            dm = D[e54.stationary_idx(len(D), 6, 5000, rng)].mean(axis=1)
            draws.append(dm)
            lo, hi = np.percentile(dm, [2.5, 97.5])
            rows.append(dict(period=p, mape_main=Mt.loc[(main, p), "mape"], mape_new=Mt.loc[(new, p), "mape"], diff=D.mean(), ci_lo=lo, ci_hi=hi))
        dm = np.mean(draws, axis=0)
        lo, hi = np.percentile(dm, [2.5, 97.5])
        rows.append(dict(period="S6", mape_main=np.mean([r["mape_main"] for r in rows]), mape_new=np.mean([r["mape_new"] for r in rows]),
                         diff=np.mean([r["diff"] for r in rows]), ci_lo=lo, ci_hi=hi))
        P.drop(columns="ape").to_csv(OUT / "e76_paths.csv", index=False)
    R = pd.DataFrame(rows)
    if len(R):
        R["verdict"] = np.where(R.ci_lo > 0, "새 차수가 낫다", np.where(R.ci_hi < 0, "새 차수가 나쁘다", "구분되지 않음"))

    G.drop(columns="spec").sort_values(["input", "aic"]).to_csv(OUT / "e76_grid.csv", index=False)
    S2.to_csv(OUT / "e76_stage2.csv", index=False)
    R.to_csv(OUT / "e76_summary.csv", index=False)

    pd.set_option("display.width", 220)
    for inp, g in G.groupby("input"):
        g = g[g.converged].sort_values("aic").assign(delta=lambda x: x.aic - x.aic.min())
        print(f"\nstage 1, input {inp}: top 6 by AIC\n", g.head(6)[["model", "k", "aic", "delta", "lb12", "lb24", "picked"]].round(3).to_string(index=False))
        print("  proposal order:", g[g.model == bj.label(PROPOSAL)][["aic", "delta", "lb12", "lb24"]].round(3).to_dict("records"))
    print(f"\nstage 1 pick with 0~47: {bj.label(spec1)}, Ljung-Box passed {ok1}, rejected before it {rej1}")
    print("\nstage 2\n", S2.round(3).to_string(index=False))
    if len(R):
        print("\nsix periods, main - new (target-month loss, positive = new order better)\n", R.round(2).to_string(index=False))
