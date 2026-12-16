"""E47 SARIMA orders reselected on 1991-01~2015-12 with the stage-1 rule, then the 1991-01 evaluation rerun.

Design is in sarimax_etc/notes/decisions.md (E47). Selection reuses the functions of sarimax_etc/src/01_box_jenkins.py
(never its main block, which writes sarimax_etc/reports/). E10-order numbers are read from the saved E46 forecasts.
Run: python -I analysis/e47.py
"""
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import itertools
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e46  # noqa: E402  (module level only reads data)
from e37_e38_e41 import ORDERS, PERIODS, stationary_idx  # noqa: E402
import realtime as rt  # noqa: E402

_spec = importlib.util.spec_from_file_location("box_jenkins", OUT.parent / "sarimax_etc/src/01_box_jenkins.py")
bj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bj)  # module level loads data and sets bj.y to 2005-01~2015-12; its writers sit under __main__

STARTS = ["2005-01", "1991-01"]  # 2005-01 is the self-check against reports/01_candidates.json
RECORDED = {1: ("(2,1,2)(0,1,1)12", True), 0: ("(2,0,0)(0,1,1)12+c", False)}  # proposal track: (pick, passed Ljung-Box)
SPECS = [dict(order=(p, d, q), seasonal_order=(P, 1, Q, bj.S), trend="c" if d == 0 else None)
         for d in (1, 0) for p, q, P, Q in itertools.product(range(3), range(3), range(2), range(2))]  # as in bj's main
WINS = e46.WINS
REBOUND = e46.REBOUND


def sample(start):
    return np.log(rt.m.births[start:bj.SELECT_END]).rename("y")


def grid_job(args):
    """One grid cell: pure SARIMA (proposal track, no regressors) AIC and Ljung-Box on one selection sample."""
    start, spec = args
    bj.y = sample(start)  # bj.job and bj.diagnose read the module global y
    row = {"start": start, **bj.job(("proposal", spec))}
    try:
        info = bj.diagnose(spec, False, False)[1]
        row |= dict(lb12=info["lb12"], lb24=info["lb24"])
    except Exception as e:  # keep the cell; pick() skips non-converged fits anyway
        row |= dict(lb12=np.nan, lb24=np.nan, diag_err=str(e)[:60])
    return row


def select(G):
    """bj.pick per sample x d; its diagnose calls are served from the grid's Ljung-Box values (same fits)."""
    lb = {(r.start, r.model): dict(lb12=r.lb12, lb24=r.lb24) for r in G.itertuples()}
    picks, rows = {}, []
    for (start, d), g in G.groupby(["start", "d"], sort=False):
        bj.diagnose = lambda spec, calendar, with_x, s=start: (None, lb[(s, bj.label(spec))])
        spec, n_rejected = bj.pick(g, False)
        ok = bj.passes(lb[(start, bj.label(spec))])
        picks[(start, d)] = (spec, ok, n_rejected)
        g = g.sort_values("aic").assign(rank=range(1, len(g) + 1), delta_aic=lambda x: x.aic - x.aic.min(),
                                        lb_ok=lambda x: [bj.passes(dict(lb12=a, lb24=b)) for a, b in zip(x.lb12, x.lb24)],
                                        picked=lambda x: x.model == bj.label(spec), n_rejected=n_rejected)
        rows.append(g)
    return picks, pd.concat(rows, ignore_index=True).drop(columns=["spec", "track"])


def models(d, spec):
    out = []
    for inp, win in e46.INPUTS.items():
        model = dict(name=f"{d} | {inp}", spec=spec, calendar=False)
        if win:
            model |= dict(kind="win", lo=win[0], hi=win[1])
        out.append(model)
    return out


def run(model):
    """E46's 1991-01 run, plus every coefficient at the first rebound origin (a deterministic refit of the same fit)."""
    P, F = e46.run(model)
    o = pd.Timestamp(rt.BLOCKS[REBOUND])
    r = rt.path(None, model, o)[0]
    C = pd.DataFrame(dict(name=model["name"], order=bj.label(model["spec"]), param=r.params.index, b=r.params.values,
                          se=r.bse.values, t=r.params.values / r.bse.values, converged=bool(r.mle_retvals["converged"])))
    return P, F.assign(order=bj.label(model["spec"])), C


def summarize(P):
    """MAPE by origin per order kind, and per-target-month gains for the reselected orders against E46."""
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    M = P.groupby(["kind", "period", "name", "origin"]).ape.mean().groupby(["kind", "period", "name"]).mean()
    T = M.unstack("period")[PERIODS]
    for n, want in [("d=1 | none", 8.21), ("d=1 | 9~32", 6.58)]:
        assert abs(T.loc[("E10", n), REBOUND] - want) < 0.02, f"E46 1991-01 reference not reproduced: {n}"

    new = P[P.kind == "reselected"]
    if new.empty:
        return T, pd.DataFrame()
    by_target = new.groupby(["period", "name", "target"]).ape.mean()
    rng = np.random.default_rng(47)
    rows = []
    for period in PERIODS:
        L = by_target.xs(period, level="period").unstack("name")
        assert L.notna().all().all(), period
        idx = stationary_idx(len(L), 6, 5000, rng)  # one draw set per period, shared by orders and windows
        for d in sorted({n.split(" | ")[0] for n in L.columns}, reverse=True):
            for w in WINS:
                D = (L[f"{d} | none"] - L[f"{d} | {w}"]).values
                lo, hi = np.percentile(D[idx].mean(1), [2.5, 97.5])
                rows.append(dict(order=d, window=w, period=period, n_targets=len(D), gain_by_origin=M["reselected", period, f"{d} | none"] - M["reselected", period, f"{d} | {w}"],
                                 gain_by_target=D.mean(), ci_lo=lo, ci_hi=hi))
    G = pd.DataFrame(rows)
    E = pd.read_csv(OUT / "e46_gains.csv").query("version == '1991-01'").drop(columns=["version", "n_targets", "gain_by_origin"])
    G = G.merge(E.rename(columns={"gain_by_target": "e46_gain", "ci_lo": "e46_ci_lo", "ci_hi": "e46_ci_hi"}), on=["order", "window", "period"], how="left")
    G["same_sign"] = np.sign(G.gain_by_target) == np.sign(G.e46_gain)
    return T, G


if __name__ == "__main__":
    t0 = time.time()
    assert sample("2005-01").equals(bj.y), "2005-01 sample differs from the stage-1 sample"
    assert sample("1991-01").index[0] == pd.Timestamp("1991-01-01") and len(sample("1991-01")) == 300

    with ProcessPoolExecutor(16) as ex:
        G = pd.DataFrame(list(ex.map(grid_job, [(s, sp) for s in STARTS for sp in SPECS])))
    picks, O = select(G)
    O.round(4).to_csv(OUT / "e47_orders.csv", index=False)
    for d, (want, ok) in RECORDED.items():
        spec, got_ok, _ = picks[("2005-01", d)]
        assert (bj.label(spec), got_ok) == (want, ok), f"2005-01 self-check failed for d={d}: {bj.label(spec)} passed={got_ok}"

    pd.set_option("display.width", 200)
    print(f"grid fits {len(G)} | failed {int(G.aic.isna().sum())} | not converged:", G[~G.converged][["start", "model"]].values.tolist())
    for (s, d), g in O.groupby(["start", "d"], sort=False):
        spec, ok, n_rej = picks[(s, d)]
        print(f"\n{s} d={d}: pick {bj.label(spec)} ({'passed' if ok else 'diagnostics failed'}, {n_rej} rejections)\n",
              g.head(6)[["rank", "model", "k", "aic", "delta_aic", "lb12", "lb24", "lb_ok", "converged", "picked"]].round(3).to_string(index=False))

    E10 = {d: bj.label(s) for d, s in ORDERS.items()}
    todo, verdict = [], {}
    for d in ORDERS:
        spec = picks[("1991-01", int(d[-1]))][0]
        if bj.label(spec) == E10[d]:
            verdict[d] = "same"
        else:
            todo += models(d, spec)
    if todo:
        with ProcessPoolExecutor(16) as ex:
            res = list(ex.map(run, todo))
        new = pd.concat([p for p, _, _ in res], ignore_index=True)
        new = new.assign(order=new.name.map({m["name"]: bj.label(m["spec"]) for m in todo}))
        assert len(new) == len(todo) * (8 + 5 * 20) * 12 and new.actual.notna().all()
        new.to_csv(OUT / "e47_paths.csv", index=False)
        F = pd.concat([f for _, f, _ in res], ignore_index=True)
        F.to_csv(OUT / "e47_fits.csv", index=False)
        C = pd.concat([c for _, _, c in res], ignore_index=True)
        C.round(5).to_csv(OUT / "e47_coefs.csv", index=False)
        print(f"\n{len(F)} estimated evaluation fits; not converged:\n", F[~F.converged].to_string(index=False) if (~F.converged).any() else " none")
        print("Coefficients at the first rebound origin\n", C.round(3).to_string(index=False))
    else:
        new = pd.DataFrame(columns=["name"])

    old = pd.read_csv(OUT / "e46_paths.csv", parse_dates=["origin", "target"]).query("version == '1991-01'").assign(kind="E10")
    old = old.assign(order=old.name.str[:3].map(E10))
    P = pd.concat([old, new.assign(kind="reselected")], ignore_index=True)
    P[["origin", "target"]] = P[["origin", "target"]].apply(pd.to_datetime)
    T, Gn = summarize(P)
    T = T.assign(order=[E10[n[:3]] if k == "E10" else bj.label(picks[("1991-01", int(n[2]))][0]) for k, n in T.index])
    T.round(3).to_csv(OUT / "e47_mape.csv", index_label=["kind", "name"])
    print("\nMAPE by origin (%), training from 1991-01\n", T.round(2).to_string())
    if len(Gn):
        Gn.round(4).to_csv(OUT / "e47_gains.csv", index=False)
        print("Gain none - marriage (points), reselected orders, with E46 (E10 order) alongside\n", Gn.round(2).to_string(index=False))
        print("Same sign as E46 over six periods\n", Gn.groupby(["order", "window"], sort=False).same_sign.sum().to_string())
        for d in ORDERS:
            if d in verdict:
                continue
            r = Gn.set_index(["order", "window", "period"]).loc[(d, "9~32", REBOUND)]
            verdict[d] = "robust to order choice" if r.ci_lo > 0 else "depends on order"
            print(f"Verdict {d} 9~32 rebound: gain {r.gain_by_target:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}] vs E46 {r.e46_gain:.2f} [{r.e46_ci_lo:.2f}, {r.e46_ci_hi:.2f}]")
    print("Verdicts:", verdict)
    print(f"run time {time.time() - t0:.0f} s")
