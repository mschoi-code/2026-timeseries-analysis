"""E37 pre-rebound fit of the marriage windows, E38 SPA test over the window search, E41 split of the 9~32 window.

Designs are in sarimax_etc/notes/decisions.md. Run: python -I analysis/e37_e38_e41.py [--summary-only]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / "sarimax_etc/scripts"))
import realtime as rt

WINDOWS = [(12, 35), (9, 32), (14, 37), (14, 25), (14, 49), (14, 61), (9, 20), (12, 23)]
ORDERS = {"d=1": rt.D1, "d=0": rt.D0}
SPLITS = {"9~11": [(9, 11)], "12~32": [(12, 32)], "9~11 + 12~32": [(9, 11), (12, 32)]}
PERIODS = ["official normal", *rt.BLOCKS]


def models():
    out = []
    for d, spec in ORDERS.items():
        out.append(dict(name=f"{d} | none", spec=spec, calendar=False))
        out += [dict(name=f"{d} | {lo}~{hi}", spec=spec, calendar=False, kind="win", lo=lo, hi=hi) for lo, hi in WINDOWS]
    out += [dict(name=f"d=1 | {k}", spec=rt.D1, calendar=False, kind="wins", wins=v) for k, v in SPLITS.items()]
    return out


def paths(model):
    """Every 1~12-month forecast: 8 re-estimated December origins, then five blocks of 20 frozen origins."""
    rows = []

    def add(period, o, f):
        rows.append(pd.DataFrame(dict(name=model["name"], period=period, origin=o, target=f.index, h=range(1, 13),
                                      forecast=f.values, actual=rt.level[f.index].values)))

    for o in rt.NORMAL:
        add("official normal", o, rt.path(None, model, o)[1])
    for label, start in rt.BLOCKS.items():
        res0 = None
        for o in pd.date_range(start, periods=20, freq="MS"):
            r, f = rt.path(None, model, o, res0=res0)
            if res0 is None:
                res0 = r
            add(label, o, f)
    return pd.concat(rows, ignore_index=True)


def e37():
    rows = []
    for d, spec in ORDERS.items():
        for end in ("2015-12", "2023-10"):
            for name, win in [("none", None), ("12~35", (12, 35)), ("9~32", (9, 32)), ("14~37", (14, 37))]:
                X = None if win is None else rt.window(*win, rt.m.marr[:end]).rename("marr").to_frame()
                r = rt.fit(rt.y[:end], X, spec)
                assert r.mle_retvals["converged"], (d, end, name)
                rows.append(dict(order=d, sample_end=end, window=name, aic=r.aic, bic=r.bic,
                                 b_marr=r.params.get("marr"), se_marr=r.bse.get("marr")))
    A = pd.DataFrame(rows)
    wide = A.pivot_table(index=["order", "sample_end"], columns="window", values="aic", sort=False)
    A["delta_9_32"] = [wide.loc[(o, e), "9~32"] - min(wide.loc[(o, e), "none"], wide.loc[(o, e), "12~35"]) for o, e in zip(A.order, A.sample_end)]
    return A


def stationary_idx(n, mean_block, draws, rng):
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


def spa(d, idx):
    """Hansen (2005) consistent SPA p-value. d[t, k] = benchmark loss - model k loss; H0: no model beats the benchmark."""
    n = len(d)
    mean, boot = d.mean(0), d[idx].mean(1)
    omega = np.sqrt(n) * boot.std(0)
    t = np.sqrt(n) * mean / omega
    centre = np.where(t >= -np.sqrt(2 * np.log(np.log(n))), mean, 0.0)
    stat_b = np.maximum((np.sqrt(n) * (boot - centre) / omega).max(1), 0)
    return float((stat_b >= max(t.max(), 0)).mean())


def summarize(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    by_origin = P.groupby(["period", "name", "origin"], sort=False).ape.mean()
    M = by_origin.groupby(["period", "name"], sort=False).mean().unstack("period")[PERIODS]
    M.round(3).to_csv(OUT / "e38_e41_mape.csv")
    ref = M.loc["d=1 | none"], M.loc["d=1 | 9~32"]
    for got, want in zip([ref[0]["rebound 2023-12"], ref[1]["rebound 2023-12"], ref[0]["official normal"], ref[1]["official normal"]], [9.52, 6.00, 3.96, 4.57]):
        assert abs(got - want) < 0.015, f"E10 headline not reproduced: {got:.3f} vs {want}"

    gain = (M.loc["d=1 | none"] - M.loc[["d=1 | 9~32", *(f"d=1 | {k}" for k in SPLITS)]]).T
    gain.columns = [c.split(" | ")[1] for c in gain.columns]
    E41 = gain.assign(**{f"share {k}": gain[k] / gain["9~32"] for k in SPLITS})
    E41.round(3).to_csv(OUT / "e41_split.csv")

    rng = np.random.default_rng(37)
    by_target = P.groupby(["period", "name", "target"], sort=False).ape.mean()
    rows = []
    for d in ORDERS:
        cols = [f"{d} | {lo}~{hi}" for lo, hi in WINDOWS]
        for period in PERIODS:
            L = by_target[period].unstack("name")
            D = (-L[cols].sub(L[f"{d} | none"], axis=0)).values
            idx = stationary_idx(len(D), 6, 5000, rng)
            k = cols.index(f"{d} | 9~32")
            lo, hi = np.percentile(D[idx][:, :, k].mean(1), [2.5, 97.5])
            row = dict(order=d, period=period, n_targets=len(D), spa_p=spa(D, idx), best=cols[int(D.mean(0).argmax())].split(" | ")[1],
                       best_gain=D.mean(0).max(), gain_9_32=D[:, k].mean(), ci_lo=lo, ci_hi=hi,
                       gain_9_32_by_origin=M.loc[f"{d} | none", period] - M.loc[f"{d} | 9~32", period])
            if period != "official normal":  # 8 origins are too few for the h=12 correction
                o = by_origin[period].unstack("name")
                row["dm_p"] = rt.dm(o[f"{d} | 9~32"], o[f"{d} | none"])["p"]
            rows.append(row)
    S = pd.DataFrame(rows)
    S.round(4).to_csv(OUT / "e38_spa.csv", index=False)
    return M, E41, S


if __name__ == "__main__":
    rng = np.random.default_rng(0)  # self-check of the test on known cases
    noise = rng.normal(0, 1, (60, 8))
    assert spa(noise - noise.mean(0), stationary_idx(60, 6, 2000, rng)) > 0.2
    assert spa(noise + np.r_[1.5, np.zeros(7)], stationary_idx(60, 6, 2000, rng)) < 0.01

    data = OUT / "e38_e41_paths.csv"
    if "--summary-only" not in sys.argv:
        A = e37()
        A.round(4).to_csv(OUT / "e37_aic.csv", index=False)
        with ProcessPoolExecutor(16) as ex:
            pd.concat(ex.map(paths, models()), ignore_index=True).to_csv(data, index=False)
    print("E37 AIC by sample; delta = AIC(9~32) - min(none, 12~35)\n", pd.read_csv(OUT / "e37_aic.csv").round(2).to_string(index=False))
    M, E41, S = summarize(pd.read_csv(data, parse_dates=["origin", "target"]))
    print("MAPE by origin (%)\n", M.round(2).to_string())
    print("E41 gain over d=1 SARIMA (points) and share of the 9~32 gain\n", E41.round(2).to_string())
    print("E38 SPA over 8 windows; gains in points, per target month\n", S.round(3).to_string(index=False))
