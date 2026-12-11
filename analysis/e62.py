"""E62: equal-weight log-average ensembles of SARIMAX models that differ only in the marriage window.

Saved forecasts only (E38 e38_e41_paths.csv, E60 e60_paths.csv; 2005-01 training). No new fits.
Run from the repo root: python -I analysis/e62.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
E38_WINDOWS = ["12~35", "9~32", "14~37", "14~25", "14~49", "14~61", "9~20", "12~23"]
E60_RULES = ["A1", "A2", "B1"]  # main 2005–2015 distribution, not the "rt" rows
NORMAL, REB = "official normal", "rebound 2023-12"
REFS = ["d=1 | 9~32", "d=1 | A2"]


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py (its import loads realtime)
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


key = ["period", "origin", "target", "h"]
P38 = pd.read_csv(OUT / "e38_e41_paths.csv", parse_dates=["origin", "target"])
P60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"])
P60 = P60[P60["name"].isin([f"d={d} | {r}" for d in (1, 0) for r in E60_RULES])]
W38 = P38.pivot_table(index=key, columns="name", values="forecast")
W60 = P60.pivot_table(index=key, columns="name", values="forecast")
A38, A60 = P38.groupby(key)["actual"].first(), P60.groupby(key)["actual"].first()
assert W38.index.equals(W60.index) and np.allclose(A38, A60.reindex(A38.index)), "E38/E60 cells differ"
assert (P38.groupby(key)["actual"].nunique() == 1).all() and (P60.groupby(key)["actual"].nunique() == 1).all()
W, A = W38.join(W60), A38
assert W.notna().all().all()

F = {}
for d in (1, 0):
    F[f"d={d} | W8"] = np.exp(np.log(W[[f"d={d} | {w}" for w in E38_WINDOWS]]).mean(axis=1))
    F[f"d={d} | WD"] = np.exp(np.log(W[[f"d={d} | {r}" for r in E60_RULES]]).mean(axis=1))
    for r in ["9~32", "A2", "none"]:
        F[f"d={d} | {r}"] = W[f"d={d} | {r}"]
ape = pd.DataFrame({k: (v - A).abs() / A * 100 for k, v in F.items()})

mape = ape.groupby(level=["period", "origin"]).mean().groupby(level="period").mean()
for name, want in {"d=1 | none": (3.96, 9.52), "d=1 | 9~32": (4.57, 6.00), "d=1 | A2": (3.84, 5.85)}.items():
    got = (mape.loc[NORMAL, name], mape.loc[REB, name])
    assert all(abs(g - w) < .015 for g, w in zip(got, want)), f"{name}: {got} vs {want}"
print("self-checks passed (E10 none 3.96 / 9.52, 9~32 4.57 / 6.00, E60 A2 3.84 / 5.85)")

table = mape.T
table.insert(0, "S", mape.mean())
table.insert(1, "worst", mape.max())
table.to_csv(OUT / "e62_mape.csv")

rng = np.random.default_rng(62)
tm = ape.groupby(level=["period", "target"]).mean()
periods = list(tm.index.unique("period"))
idx = {p: stationary_idx(len(tm.loc[p]), 6, 5000, rng) for p in periods}  # one draw set shared by all comparisons
rows = []
for c in ["d=1 | W8", "d=1 | WD", "d=0 | W8", "d=0 | WD"]:
    for ref in REFS:
        draws = np.mean([(tm.loc[p, ref] - tm.loc[p, c]).to_numpy()[idx[p]].mean(axis=1) for p in periods], axis=0)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append({"combo": c, "ref": ref, "S diff": table.loc[ref, "S"] - table.loc[c, "S"],
                     "target-month diff": np.mean([(tm.loc[p, ref] - tm.loc[p, c]).mean() for p in periods]),
                     "lo": lo, "hi": hi, "verdict": "낫다" if lo > 0 else "나쁘다" if hi < 0 else "구분되지 않음"})
S = pd.DataFrame(rows)
S.to_csv(OUT / "e62_summary.csv", index=False)

# descriptive: signed % error by target month, d=1 E38 windows, all segments pooled
err = pd.DataFrame({w: (W[f"d=1 | {w}"] - A) / A * 100 for w in E38_WINDOWS}).groupby(level=["period", "target"]).mean()
C = err.corr().to_numpy()
corr = C[np.triu_indices_from(C, 1)].mean()

pd.set_option("display.width", 250)
print(table[["S", "worst", NORMAL, REB]].round(2).to_string())
print(S.round(2).to_string(index=False))
print(f"mean pairwise corr of target-month errors, d=1 E38 windows: {corr:.3f} (min {C[np.triu_indices_from(C, 1)].min():.3f})")
