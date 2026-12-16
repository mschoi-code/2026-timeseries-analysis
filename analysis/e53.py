"""E53: 12- vs 24-month marriage windows at starts 9, 12, 14. Saved E38 forecasts plus a pre-rebound AIC check.

Run from the repo root: python -I analysis/e53.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / "sarimax_etc/scripts"))  # python -I leaves script folders off sys.path
import realtime as rt  # noqa: E402

STARTS = (9, 12, 14)
PERIODS = ["official normal", "2015-12 start", "2017-08 start", "2019-04 start", "2020-12 start", "rebound 2023-12"]
CURVE = ["14~25", "14~37", "14~49", "14~61"]
win = lambda s, n: f"{s}~{s + n - 1}"


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


P = pd.read_csv(OUT / "e38_e41_paths.csv")
P["ape"] = (P["forecast"] - P["actual"]).abs() / P["actual"] * 100
mape = P.groupby(["name", "period", "origin"])["ape"].mean().groupby(["name", "period"]).mean()
assert abs(mape[("d=1 | none", PERIODS[-1])] - 9.52) < .015 and abs(mape[("d=1 | 9~32", PERIODS[-1])] - 6.00) < .015
print("self-checks passed (d=1 rebound none 9.52, 9~32 6.00)")

loss = P.groupby(["name", "period", "target"])["ape"].mean()
rng = np.random.default_rng(53)
idx = {p: stationary_idx(len(loss.loc[("d=1 | none", p)]), 6, 5000, rng) for p in PERIODS}

rows = []
for d in ("d=1", "d=0"):
    for s in STARTS:
        a, b = f"{d} | {win(s, 12)}", f"{d} | {win(s, 24)}"
        for p in PERIODS:
            diff = (loss.loc[(a, p)] - loss.loc[(b, p)]).to_numpy()
            lo, hi = np.percentile(diff[idx[p]].mean(axis=1), [2.5, 97.5])
            rows.append(dict(order=d, start=s, period=p, mape_none=mape[(f"{d} | none", p)], mape_12=mape[(a, p)],
                             mape_24=mape[(b, p)], diff_12_minus_24=diff.mean(), ci_lo=lo, ci_hi=hi))
D = pd.DataFrame(rows)

summ = []
for d, g in D.groupby("order", sort=False):
    reb = g[g["period"] == PERIODS[-1]]
    v = "24개월이 낫다" if (reb["ci_lo"] > 0).all() else "12개월이 낫다" if (reb["ci_hi"] < 0).all() else "시작 시점에 따라 다름"
    counts = g.groupby("start")["diff_12_minus_24"].apply(lambda x: int((x > 0).sum()))
    summ.append(dict(order=d, verdict=v, **{f"n24_better_start{s}": counts[s] for s in STARTS}))
S = pd.DataFrame(summ)

C = mape.unstack("period").loc[[f"{d} | {w}" for d in ("d=1", "d=0") for w in ["none", *CURVE]], PERIODS]

aic = []
for d, spec in (("d=1", rt.D1), ("d=0", rt.D0)):
    for end in ("2015-12", "2023-10"):
        for name in ["none"] + [win(s, n) for s in STARTS for n in (12, 24)]:
            X = None if name == "none" else rt.window(*map(int, name.split("~")), rt.m.marr[:end]).rename("marr").to_frame()
            r = rt.fit(rt.y[:end], X, spec)
            assert r.mle_retvals["converged"], (d, end, name)
            aic.append(dict(order=d, sample_end=end, window=name, aic=r.aic, bic=r.bic, b_marr=r.params.get("marr"),
                            t_marr=r.params.get("marr", np.nan) / r.bse.get("marr", np.nan)))
A = pd.DataFrame(aic)
A["aic_minus_none"] = A["aic"] - A.groupby(["order", "sample_end"])["aic"].transform(lambda x: x.iloc[0])
e37 = pd.read_csv(OUT / "e37_aic.csv")  # same fits as E37 for the shared windows
for _, r in e37[e37["window"].isin(["none", "9~32", "12~35"])].iterrows():
    mine = A[(A.order == r.order) & (A.sample_end == r.sample_end) & (A.window == r.window)].aic.iloc[0]
    assert abs(mine - r.aic) < 1e-4, (r.order, r.sample_end, r.window)
print("self-check passed (E37 AIC reproduced)")

D.to_csv(OUT / "e53_length.csv", index=False)
S.to_csv(OUT / "e53_summary.csv", index=False)
C.to_csv(OUT / "e53_curve.csv")
A.to_csv(OUT / "e53_aic.csv", index=False)
pd.set_option("display.width", 220)
print(D[D["period"].isin([PERIODS[0], PERIODS[-1]])].round(2).to_string(index=False))
print(D.pivot_table(index=["order", "start"], columns="period", values="diff_12_minus_24", sort=False)[PERIODS].round(2).to_string())
print(S.to_string(index=False))
print(C.round(2).to_string())
print(A.round(2).to_string(index=False))
