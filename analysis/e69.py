"""E69: ceiling for regime switching. d=1 A2 everywhere, the hindsight-best rebound candidate from rebound origin k on.

Design is in sarimax_etc/notes/decisions.md (E69). Saved E59/E60/E61 paths only; nothing is refitted.
Run from the repo root: python -I analysis/e69.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e61  # noqa: E402
from e37_e38_e41 import stationary_idx  # noqa: E402

X = "d=1 | A2"
DELAYS = (0, 3, 6, 12)  # rebound origins that still use X before switching to Y

P = pd.concat([e61.saved(), pd.read_csv(OUT / "e61_paths.csv", parse_dates=["origin", "target"])], ignore_index=True)
P["ape"] = (P.forecast - P.actual).abs() / P.actual * 100
assert (P.groupby(["start", "name"]).size() == 108 * 12).all() and P.groupby(["start", "name"]).ngroups == 2 * len(e61.MODELS)

rng = np.random.default_rng(69)
rows, per_origin = [], []
for s in e61.STARTS:
    A = P[P.start == s]
    s_x = A[A.name == X].groupby(["period", "origin"]).ape.mean().groupby("period").mean().mean()  # six-segment S of X
    R = A[A.period == e61.REB]
    om = R.groupby(["origin", "name"]).ape.mean().unstack("name")  # origin x candidate MAPE
    assert om.shape == (20, len(e61.MODELS))
    y = om.mean().idxmin()  # hindsight pick: a ceiling, not a usable rule
    reb_x, reb_y = om[X].mean(), om[y].mean()
    per_origin.append(om[[X, y]].set_axis(["X", "Y"], axis=1).assign(start=s, Y_name=y).reset_index())
    x_tm = R[R.name == X].groupby("target").ape.mean()
    idx = stationary_idx(len(x_tm), 6, 5000, rng)  # shared by every delay in this start
    for k in DELAYS:
        late = R.origin >= om.index[k]
        sw = pd.concat([R[(R.name == X) & ~late], R[(R.name == y) & late]])
        assert len(sw) == 20 * 12
        reb_sw = sw.groupby("origin").ape.mean().mean()
        sw_tm = sw.groupby("target").ape.mean()
        assert sw_tm.index.equals(x_tm.index)
        d = (x_tm - sw_tm).to_numpy()
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        rows.append(dict(start=s, Y=y, k=k, reb_X=reb_x, reb_Y=reb_y, reb_switch=reb_sw, gain=d.mean(), lo=lo, hi=hi,
                         S_X=s_x, S_switch=s_x - (reb_x - reb_sw) / 6,
                         verdict="상한에서는 낫다" if lo > 0 else "나쁘다" if hi < 0 else "상한에서도 구분되지 않음"))
        if k == 0:
            assert abs(reb_sw - reb_y) < 1e-9
    if s == "2005-01":
        assert abs(reb_x - 5.85) < .015 and y == "d=0 | 9~32 + weekdays + women" and abs(reb_y - 4.42) < .015, (reb_x, y, reb_y)
print("self-checks passed (2005 rebound: X 5.85, Y d=0 9~32 + weekdays + women 4.42, k=0 switch equals Y)")

S = pd.DataFrame(rows)
h = S[S.start == "2005-01"].set_index("k")
S["hypothesis_holds"] = bool(h.lo[0] > 0 and h.lo[6] <= 0 <= h.hi[6])
S.round(4).to_csv(OUT / "e69_summary.csv", index=False)
O = pd.concat(per_origin, ignore_index=True)
O.round(3).to_csv(OUT / "e69_origins.csv", index=False)

pd.set_option("display.width", 250)
print(S.round(2).to_string(index=False))
print(O.round(2).to_string(index=False))
