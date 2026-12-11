"""E58: inverse-error weighted log-average combinations of saved E38 forecasts versus the main model (d=1 9~32).

Weights at each origin come only from saved forecasts whose target was published by then. No new fits.
Run from the repo root: python -I analysis/e58.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
MAIN = "d=1 | 9~32"
POOLS = {"P4": ["d=1 | none", "d=1 | 9~32", "d=0 | none", "d=0 | 9~32"], "P2": ["d=1 | none", "d=1 | 9~32"]}
RULES = ("all", "recent36")
NORMAL, REB = "official normal", "rebound 2023-12"
LAG = pd.DateOffset(months=2)  # realtime.PUB_LAG
MIN_KNOWN = 24


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py (its import loads realtime)
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


P = pd.read_csv(OUT / "e38_e41_paths.csv", parse_dates=["origin", "target"])
P["ape"] = (P["forecast"] - P["actual"]).abs() / P["actual"] * 100
key = ["period", "origin", "target", "h"]
W = P.pivot_table(index=key, columns="name", values="forecast")
A = P.groupby(key)["actual"].first()
assert (P.groupby(key)["actual"].nunique() == 1).all()


def weights(members, o, recent):
    """w_m ∝ 1/L_m, L_m = target-month-mean APE over forecasts whose target was published by origin o."""
    known = o - LAG
    v = P[P["name"].isin(members) & (P["target"] <= known)]
    if recent:
        v = v[v["target"] > known - pd.DateOffset(months=36)]
    assert v["target"].max() <= known
    loss = v.groupby(["name", "target"])["ape"].mean().groupby("name").mean()
    assert len(loss) == len(members), (o, len(loss))
    w = (1 / loss) / (1 / loss).sum()
    assert abs(w.sum() - 1) < 1e-12
    return w[members], int(v["target"].nunique())


# a segment qualifies when every origin already has MIN_KNOWN distinct published validation targets
n_known = {p: min(P.loc[P["name"].isin(POOLS["P4"]) & (P["target"] <= o - LAG), "target"].nunique()
                  for o in g["origin"].unique()) for p, g in P.groupby("period")}
segs = [p for p, n in n_known.items() if n >= MIN_KNOWN]
assert REB in segs
print("min known targets per segment:", n_known, "\nqualified:", segs)

F = {MAIN: W[MAIN], "d=1 | none": W["d=1 | none"]}
wrows = []
for pool, members in POOLS.items():
    for rule in RULES:
        c = f"{pool} {rule}"
        parts = []
        for p in segs:
            for o in W.loc[p].index.unique("origin"):
                w, n = weights(members, o, rule == "recent36")
                wrows.append(dict(pool=pool, rule=rule, period=p, origin=o.date(), n_known_targets=n) | w.to_dict())
                f = W.loc[(p, o), members]
                parts.append(pd.Series(np.exp(np.log(f).to_numpy() @ w.to_numpy()), index=pd.MultiIndex.from_tuples(
                    [(p, o, t, h) for t, h in f.index], names=key)))
        F[c] = pd.concat(parts)
ape = pd.DataFrame({k: (v - A.loc[v.index]).abs() / A.loc[v.index] * 100 for k, v in F.items()})

mape = ape.groupby(level=["period", "origin"]).mean().groupby(level="period").mean()
assert abs(mape.loc[REB, MAIN] - 6.00) < .015 and abs(mape.loc[REB, "d=1 | none"] - 9.52) < .015
assert abs(mape.loc[NORMAL, MAIN] - 4.57) < .015 and abs(mape.loc[NORMAL, "d=1 | none"] - 3.96) < .015
print("self-checks passed (E10: none 3.96 / 9.52, 9~32 4.57 / 6.00; weights sum to 1, no target after o - 2 months)")

rng = np.random.default_rng(58)
tm = ape.groupby(level=["period", "target"]).mean()
idx = {p: stationary_idx(len(tm.loc[p]), 6, 5000, rng) for p in segs}
rows = []
for c in [k for k in F if k not in (MAIN, "d=1 | none")]:
    r = {"combo": c}
    for p in segs:
        g = tm.loc[p]
        diff = (g[MAIN] - g[c]).to_numpy()
        lo, hi = np.percentile(diff[idx[p]].mean(axis=1), [2.5, 97.5])
        r |= {f"{p} mape": mape.loc[p, c], f"{p} gain": diff.mean(), f"{p} lo": lo, f"{p} hi": hi}
    r["verdict"] = ("맞바꿈" if r[f"{REB} hi"] < 0
                    else "주 모델보다 낫다" if NORMAL in segs and r[f"{NORMAL} lo"] > 0 else "판단 보류")
    r["gain>0 segments"] = f"{sum(r[f'{p} gain'] > 0 for p in segs)}/{len(segs)}"
    rows.append(r)

S = pd.DataFrame(rows)
S.to_csv(OUT / "e58_summary.csv", index=False)
mape.T.to_csv(OUT / "e58_mape.csv")
Wt = pd.DataFrame(wrows)
Wt.to_csv(OUT / "e58_weights.csv", index=False)
pd.set_option("display.width", 250)
print(mape.T.round(2).to_string())
print(S.round(2).to_string(index=False))
print(Wt[Wt["period"] == REB].round(3).to_string(index=False))
