"""E68 (post-hoc re-aggregation, not declared before running): re-rank E61 candidates on the five pre-rebound
segments and look at the rebound once; bootstrap d=1 9~32 vs A2 and A2 vs A2 + women on target-month losses.

Saved E59/E60/E61 paths only; nothing is refitted. Run from the repo root: python -I analysis/e68.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e61  # noqa: E402
from e37_e38_e41 import PERIODS, stationary_idx  # noqa: E402

PRE = [p for p in PERIODS if p != e61.REB]
P = pd.concat([e61.saved(), pd.read_csv(OUT / "e61_paths.csv", parse_dates=["origin", "target"])], ignore_index=True)
P["ape"] = (P.forecast - P.actual).abs() / P.actual * 100
assert (P.groupby(["start", "name"]).size() == 108 * 12).all() and P.groupby(["start", "name"]).ngroups == 2 * len(e61.MODELS)
assert P[P.period.isin(PRE)].target.max() < P[P.period == e61.REB].target.min()  # rebound targets are untouched by PRE

M = P.groupby(["start", "name", "period", "origin"]).ape.mean().groupby(["start", "name", "period"]).mean().unstack("period")[PERIODS]
assert abs(M.loc[("2005-01", e61.MAIN), e61.REB] - 6.00) < .015 and abs(M.loc[("2005-01", "d=1 | A2"), e61.REB] - 5.85) < .015
T = M.assign(S5=M[PRE].mean(axis=1), worst5=M[PRE].max(axis=1), S6=M.mean(axis=1))
rank, diffs = [], []
for s in e61.STARTS:
    r = e61.rank(T.loc[s].rename(columns={"S5": "S", "worst5": "worst"}))  # E61's rule, applied to PRE only
    rank.append(T.loc[s].assign(start=s, rank_pre5=r).sort_values("rank_pre5"))
    top = r.idxmin()
    tm = P[P.start == s].groupby(["period", "target", "name"]).ape.mean().unstack("name")
    rng = np.random.default_rng(68)
    idx = {p: stationary_idx(len(tm.loc[p]), 6, 5000, rng) for p in PERIODS}
    pairs = [(e61.MAIN, top), ("d=1 | A2", top), ("d=1 | A1", top), (e61.MAIN, "d=1 | A2"), ("d=1 | A2", "d=1 | A2 + women")]
    for ref, cand in pairs:
        for lab, ps in (("S6", PERIODS), ("pre5", PRE), ("rebound", [e61.REB])):
            d = [(tm.loc[p][ref] - tm.loc[p][cand]).to_numpy() for p in ps]
            draws = np.mean([x[idx[p]].mean(axis=1) for x, p in zip(d, ps)], axis=0)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            diffs.append(dict(start=s, ref=ref, cand=cand, cand_is_pre5_top=cand == top, over=lab,
                              diff=np.mean([x.mean() for x in d]), lo=lo, hi=hi))
R = pd.concat(rank).reset_index().round(3)
D = pd.DataFrame(diffs).round(3)
R.to_csv(OUT / "e68_rank_pre5.csv", index=False)
D.to_csv(OUT / "e68_diffs.csv", index=False)
pd.set_option("display.width", 220)
print(R.groupby("start").head(6)[["start", "name", "S5", "worst5", e61.REB, "S6", "rank_pre5"]].to_string(index=False))
print(D.to_string(index=False))
