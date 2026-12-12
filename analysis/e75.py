"""E75: Akaike-weighted average over E54's window grid (AIC used to mix instead of pick).

Design in sarimax_etc/notes/decisions.md (E75). Saved E54/E60 outputs only, no new fits.
Run from the repo root: python -I analysis/e75.py
Writes analysis/e75_summary.csv, analysis/e75_mape.csv, analysis/e75_weights.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
from e54 import PERIODS, stationary_idx  # noqa: E402

ORDERS = ("d=1", "d=0")
VERDICT = {"a": ("이득이 남는다", "판단 보류", "남지 않는다"), "b": ("가중 평균이 낫다", "구분되지 않음", "나쁘다")}

P = pd.read_csv(OUT / "e54_paths.csv", parse_dates=["origin", "target"])
A = pd.read_csv(OUT / "e54_aic.csv", parse_dates=["origin"])
E60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"]).query("name in ['d=1 | A2', 'd=0 | A2']")
assert A.converged.all() and len(A) == 2 * 36 * 13
KEY = ["period", "origin", "target"]
for d in ORDERS:  # the two files must score the same cells
    a = P[P.name == f"{d} | none"][KEY + ["actual"]].sort_values(KEY).reset_index(drop=True)
    b = E60[E60.name == f"{d} | A2"][KEY + ["actual"]].sort_values(KEY).reset_index(drop=True)
    assert len(a) == len(b) and (a[KEY] == b[KEY]).all().all() and np.allclose(a.actual, b.actual), d

# weights at every coefficient-estimating origin, held through the 20 frozen origins as rule B does
rows = []
for (d, p, o), g in A.assign(d=A.name.str.split(" \\| ").str[0]).groupby(["d", "period", "origin"]):
    assert len(g) == 36
    delta = g.aic - g.aic.min()
    w = np.exp(-delta / 2)
    w = w / w.sum()
    for x in [o] if p == "official normal" else pd.date_range(o, periods=20, freq="MS"):
        rows.append(pd.DataFrame(dict(d=d, period=p, est_origin=o, origin=x, name=g.name.values, delta=delta.values, w=w.values)))
W = pd.concat(rows, ignore_index=True)

M = P.merge(W, on=["name", "period", "origin"])
assert len(M) == len(P)
aw = (M.assign(lw=np.log(M.forecast) * M.w).groupby(["d", "period", "origin", "target"])
      .agg(lw=("lw", "sum"), actual=("actual", "first"), wsum=("w", "sum")).reset_index())
assert np.allclose(aw.wsum, 1)
aw = aw.assign(name=aw.d + " | AW", forecast=np.exp(aw.lw))

pick = W.loc[W.groupby(["d", "period", "origin"]).w.idxmax(), ["d", "period", "origin", "name"]]  # rule B = top weight
rb = P.merge(pick, on=["name", "period", "origin"]).assign(name=lambda x: x.d + " | rule B")
none = P[P.name.str.endswith("| none")].assign(d=lambda x: x.name.str.split(" \\| ").str[0])
a2 = E60.assign(d=E60.name.str.split(" \\| ").str[0])
S = pd.concat([x[["d", "name", "period", "origin", "target", "forecast", "actual"]] for x in (none, rb, aw, a2)], ignore_index=True)
S["ape"] = (S.forecast - S.actual).abs() / S.actual * 100
S["series"] = S.name.str.split(" \\| ").str[1]

mape = S.groupby(["d", "series", "period", "origin"]).ape.mean().groupby(["d", "series", "period"]).mean().unstack("period")[PERIODS]
mape["S6"] = mape.mean(axis=1)
ref = pd.read_csv(OUT / "e54_summary.csv").query("rule == 'B'").set_index(["d", "period"]).mape_selected
for (d, p), v in ref.items():
    assert abs(mape.loc[(d, "rule B"), p] - v) < .015, ("rule B not reproduced", d, p)
assert abs(mape.loc[("d=1", "A2"), "official normal"] - 3.84) < .015 and abs(mape.loc[("d=1", "A2"), "rebound 2023-12"] - 5.85) < .015

tl = S.groupby(["d", "series", "period", "target"]).ape.mean()
rng = np.random.default_rng(75)
idx = {p: stationary_idx(tl.loc[("d=1", "AW", p)].size, 6, 5000, rng) for p in PERIODS}  # one draw set per period
out = []
for d in ORDERS:
    for comp, ref_series, kind in (("a: none - AW", "none", "a"), ("b: rule B - AW", "rule B", "b"), ("c: A2 - AW", "A2", "b")):
        draws = []
        for p in PERIODS:
            x, y = tl.loc[(d, ref_series, p)], tl.loc[(d, "AW", p)]
            assert (x.index == y.index).all()
            D = (x - y).to_numpy()
            dm = D[idx[p]].mean(axis=1)
            draws.append(dm)
            lo, hi = np.percentile(dm, [2.5, 97.5])
            out.append(dict(d=d, comparison=comp, period=p, mape_ref=mape.loc[(d, ref_series), p], mape_aw=mape.loc[(d, "AW"), p],
                            diff=D.mean(), ci_lo=lo, ci_hi=hi))
        dm = np.mean(draws, axis=0)
        lo, hi = np.percentile(dm, [2.5, 97.5])
        out.append(dict(d=d, comparison=comp, period="S6", mape_ref=mape.loc[(d, ref_series), "S6"], mape_aw=mape.loc[(d, "AW"), "S6"],
                        diff=float(np.mean([r["diff"] for r in out[-6:]])), ci_lo=lo, ci_hi=hi))
R = pd.DataFrame(out)
R["verdict"] = [VERDICT["a" if c.startswith("a") else "b"][0 if lo > 0 else 2 if hi < 0 else 1] for c, lo, hi in zip(R.comparison, R.ci_lo, R.ci_hi)]

W0 = W[W.origin == W.est_origin].drop(columns="origin")  # one row per candidate per estimating origin
top = W0.groupby(["d", "period", "est_origin"]).apply(lambda g: pd.Series(dict(
    top=g.loc[g.w.idxmax(), "name"].split(" | ")[1], top_w=g.w.max(), eff_n=1 / (g.w ** 2).sum())), include_groups=False).reset_index()
R.to_csv(OUT / "e75_summary.csv", index=False)
mape.reset_index().to_csv(OUT / "e75_mape.csv", index=False)
W0.to_csv(OUT / "e75_weights.csv", index=False)

pd.set_option("display.width", 220)
print("reproduced E54 rule B MAPE by period; E54 and E60 cells aligned\n")
print("MAPE by period\n", mape.round(2).to_string())
print("\ncomparisons (target-month loss, positive = AW better)\n", R.round(2).to_string(index=False))
print("\nweights at estimating origins (eff_n = 1 / sum w^2 within one origin)\n", top.round(3).to_string(index=False))
print("\nmean top weight:", top.groupby("d").top_w.mean().round(3).to_dict())
