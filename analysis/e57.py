"""E57: equal-weight log-average combinations of saved E38 forecasts versus the main model (d=1 9~32).

No new fits. Run from the repo root: python -I analysis/e57.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
MAIN = "d=1 | 9~32"
COMBOS = {
    "E1 d1 none + d1 9~32": ["d=1 | none", "d=1 | 9~32"],
    "E2 d1 9~32 + d0 9~32": ["d=1 | 9~32", "d=0 | 9~32"],
    "E3 d1 none + d0 none": ["d=1 | none", "d=0 | none"],
    "E4 all four": ["d=1 | none", "d=1 | 9~32", "d=0 | none", "d=0 | 9~32"],
}
NORMAL, REB = "official normal", "rebound 2023-12"


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py (its import loads realtime)
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


P = pd.read_csv(OUT / "e38_e41_paths.csv", parse_dates=["origin", "target"])
key = ["period", "origin", "target", "h"]
W = P.pivot_table(index=key, columns="name", values="forecast")
A = P.groupby(key)["actual"].first()
assert W.notna().all().all() and (P.groupby(key)["actual"].nunique() == 1).all()

F = {MAIN: W[MAIN], "d=1 | none": W["d=1 | none"]}
for c, members in COMBOS.items():
    F[c] = np.exp(np.log(W[members]).mean(axis=1))
ape = pd.DataFrame({k: (v - A).abs() / A * 100 for k, v in F.items()})

mape = ape.groupby(level=["period", "origin"]).mean().groupby(level="period").mean()
assert abs(mape.loc[REB, MAIN] - 6.00) < .015 and abs(mape.loc[REB, "d=1 | none"] - 9.52) < .015
assert abs(mape.loc[NORMAL, MAIN] - 4.57) < .015 and abs(mape.loc[NORMAL, "d=1 | none"] - 3.96) < .015
print("self-checks passed (E10: none 3.96 / 9.52, 9~32 4.57 / 6.00)")

rng = np.random.default_rng(57)
tm = ape.groupby(level=["period", "target"]).mean()
idx = {p: stationary_idx(len(tm.loc[p]), 6, 5000, rng) for p in tm.index.unique("period")}
rows = []
for c in COMBOS:
    r = {"combo": c}
    for p, g in tm.groupby(level="period"):
        diff = (g[MAIN] - g[c]).to_numpy()
        lo, hi = np.percentile(diff[idx[p]].mean(axis=1), [2.5, 97.5])
        r |= {f"{p} mape": mape.loc[p, c], f"{p} gain": diff.mean(), f"{p} lo": lo, f"{p} hi": hi}
    r["verdict"] = ("맞바꿈" if r[f"{REB} hi"] < 0
                    else "주 모델보다 낫다" if r[f"{NORMAL} lo"] > 0 else "판단 보류")
    r["gain>0 segments"] = sum(r[f"{p} gain"] > 0 for p in tm.index.unique("period"))
    rows.append(r)

S = pd.DataFrame(rows)
S.to_csv(OUT / "e57_summary.csv", index=False)
mape.T.to_csv(OUT / "e57_mape.csv")
pd.set_option("display.width", 250)
print(mape.T.round(2).to_string())
print(S[["combo", f"{NORMAL} mape", f"{NORMAL} gain", f"{NORMAL} lo", f"{NORMAL} hi",
         f"{REB} mape", f"{REB} gain", f"{REB} lo", f"{REB} hi", "gain>0 segments", "verdict"]].round(2).to_string(index=False))
