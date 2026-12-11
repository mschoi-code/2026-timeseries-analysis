"""E54: choose marriage-window start and length from a fixed 35-window grid by rule (past error A, AIC B).

Design in sarimax_etc/notes/decisions.md. Run from the repo root: python -I analysis/e54.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / "sarimax_etc/scripts"))  # python -I leaves script folders off sys.path
import realtime as rt  # noqa: E402

STARTS, LENGTHS = (0, 3, 6, 9, 12, 15, 18), (6, 12, 18, 24, 36)
ORDERS = {"d=1": rt.D1, "d=0": rt.D0}
PERIODS = ["official normal", *rt.BLOCKS]
REB, LATE = "rebound 2023-12", "2020-12 start"
LAG = pd.DateOffset(months=rt.PUB_LAG)


def models():
    out = []
    for d, spec in ORDERS.items():
        out.append(dict(name=f"{d} | none", spec=spec, calendar=False))
        out += [dict(name=f"{d} | {s}~{s + n - 1}", spec=spec, calendar=False, kind="win", lo=s, hi=s + n - 1)
                for s in STARTS for n in LENGTHS]
    return out


def paths(model):
    """Same origins and freezing as e37_e38_e41.paths, plus the AIC wherever coefficients are estimated."""
    rows, aic = [], []

    def add(period, o, f):
        rows.append(pd.DataFrame(dict(name=model["name"], period=period, origin=o, target=f.index, h=range(1, 13),
                                      forecast=f.values, actual=rt.level[f.index].values)))

    for o in rt.NORMAL:
        r, f = rt.path(None, model, o)
        aic.append(dict(name=model["name"], period="official normal", origin=o, aic=r.aic, converged=r.mle_retvals["converged"]))
        add("official normal", o, f)
    for label, start in rt.BLOCKS.items():
        res0 = None
        for o in pd.date_range(start, periods=20, freq="MS"):
            r, f = rt.path(None, model, o, res0=res0)
            if res0 is None:
                res0 = r
                aic.append(dict(name=model["name"], period=label, origin=o, aic=r.aic, converged=r.mle_retvals["converged"]))
            add(label, o, f)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(aic)


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


def summarize(P, A):
    P["ape"] = (P["forecast"] - P["actual"]).abs() / P["actual"] * 100
    m = lambda f: f.groupby("origin")["ape"].mean().mean()
    assert abs(m(P[(P["name"] == "d=1 | none") & (P["period"] == REB)]) - 9.52) < .015  # E10 / E38 baseline
    print("self-check passed (d=1 rebound none 9.52)")
    picks = []
    for d in ORDERS:
        cand = P[P["name"].str.startswith(f"{d} |")]
        for p in (LATE, REB):  # rule A: past error over forecasts already scored at o
            for o in sorted(cand.loc[cand["period"] == p, "origin"].unique()):
                v = cand[cand["target"] <= o - LAG]
                loss = v.groupby(["name", "target"])["ape"].mean().groupby("name").mean()
                assert len(loss) == 36, (d, p, o)
                picks.append(dict(d=d, rule="A", period=p, origin=o, pick=loss.idxmin()))
        a = A[A["name"].str.startswith(f"{d} |")]
        for (p, o), g in a.groupby(["period", "origin"]):  # rule B: AIC where coefficients are estimated
            best = g.loc[g["aic"].idxmin(), "name"]
            origins = [o] if p == "official normal" else pd.date_range(o, periods=20, freq="MS")
            picks += [dict(d=d, rule="B", period=p, origin=x, pick=best) for x in origins]
    K = pd.DataFrame(picks)

    rng = np.random.default_rng(54)
    tl = lambda f: f.groupby("target")["ape"].mean()
    idx, rows = {}, []
    for (d, rule, p), g in K.groupby(["d", "rule", "period"], sort=False):
        sel = P.merge(g.rename(columns={"pick": "name"})[["name", "period", "origin"]], on=["name", "period", "origin"])
        assert sel["origin"].nunique() == g["origin"].nunique()
        none = P[(P["name"] == f"{d} | none") & (P["period"] == p)]
        x, s = tl(none), tl(sel)
        assert (x.index == s.index).all()
        diff = (x - s).to_numpy()
        if p not in idx:
            idx[p] = stationary_idx(len(diff), 6, 5000, rng)
        lo, hi = np.percentile(diff[idx[p]].mean(axis=1), [2.5, 97.5])
        verdict = ("그때 자료로는 혼인 모델을 고르지 않았다" if set(g["pick"]) == {f"{d} | none"} else
                   "이득이 남는다" if lo > 0 else "남지 않는다" if hi < 0 else "판단 보류")
        top = g["pick"].str.split(" \\| ").str[1].value_counts()
        rows.append(dict(d=d, rule=rule, period=p, mape_none=m(none), mape_selected=m(sel), gain=diff.mean(), ci_lo=lo,
                         ci_hi=hi, verdict=verdict, picks="; ".join(f"{k} x{v}" for k, v in top.items())))
    S = pd.DataFrame(rows)
    S["period"] = pd.Categorical(S["period"], PERIODS, ordered=True)
    return S.sort_values(["d", "rule", "period"]), K


if __name__ == "__main__":
    data, aic_file = OUT / "e54_paths.csv", OUT / "e54_aic.csv"
    if "--summary-only" not in sys.argv:
        with ProcessPoolExecutor(16) as ex:
            res = []
            for i, r in enumerate(ex.map(paths, models()), 1):
                res.append(r)
                print(f"PROGRESS: {i}/72", flush=True)
        pd.concat([r[0] for r in res], ignore_index=True).to_csv(data, index=False)
        pd.concat([r[1] for r in res], ignore_index=True).to_csv(aic_file, index=False)
    P, A = pd.read_csv(data, parse_dates=["origin", "target"]), pd.read_csv(aic_file, parse_dates=["origin"])
    print(f"fits not converged: {int((~A['converged']).sum())} of {len(A)}")
    S, K = summarize(P, A)
    S.to_csv(OUT / "e54_summary.csv", index=False)
    K.to_csv(OUT / "e54_picks.csv", index=False)
    pd.set_option("display.width", 240)
    print(S.round(2).to_string(index=False))
