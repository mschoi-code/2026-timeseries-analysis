"""E43: which differencing and which training start to report. Saved forecasts only, no fitting."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
NAMES = [f"d={d} | {w}" for d in (1, 0) for w in ("none", "9~32")]
PERIODS = ["official normal", "2015-12 start", "2017-08 start", "2019-04 start", "2020-12 start", "rebound 2023-12"]
SETTINGS = {"a": "e38_e41_paths.csv", "b": "e46_paths.csv", "c": "e47_paths.csv"}  # a: 2005 E10, b: 1991 E10, c: 1991 reselected


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py (its import loads realtime)
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


raw = {k: pd.read_csv(OUT / f) for k, f in SETTINGS.items()}
raw = {k: v[v["name"].isin(NAMES)].copy() for k, v in raw.items()}
keys = ["name", "period", "origin", "target"]
base = raw["a"].sort_values(keys).reset_index(drop=True)
for k in "bc":  # same forecast set and same actuals in all three files
    o = raw[k].sort_values(keys).reset_index(drop=True)
    assert len(o) == len(base) and (o[keys] == base[keys]).all().all(), k
    assert np.allclose(o["actual"], base["actual"]), k
for d in ("d=1", "d=0"):  # exactly one order per d in (c)
    assert raw["c"][raw["c"]["name"].str.startswith(d)]["order"].nunique() == 1, d
for v in raw.values():
    v["ape"] = (v["forecast"] - v["actual"]).abs() / v["actual"] * 100


def origin_mape(v, name, period):
    return v[(v["name"] == name) & (v["period"] == period)].groupby("origin")["ape"].mean().mean()


m = {(k, n, p): origin_mape(raw[k], n, p) for k in raw for n in NAMES for p in PERIODS}
for k, n, p, val, tol in [("a", "d=1 | none", "rebound 2023-12", 9.52, .015), ("a", "d=1 | 9~32", "rebound 2023-12", 6.00, .015),
                          ("a", "d=1 | none", "official normal", 3.96, .015), ("a", "d=1 | 9~32", "official normal", 4.57, .015),
                          ("b", "d=1 | none", "rebound 2023-12", 8.21, .02), ("b", "d=1 | 9~32", "rebound 2023-12", 6.58, .02)]:
    assert abs(m[(k, n, p)] - val) <= tol, (k, n, p, m[(k, n, p)])
print("self-checks passed")
print("origin-averaged MAPE (normal / rebound)")
for k in raw:
    for n in NAMES:
        print(f"  {k} {n:12s} {m[(k, n, PERIODS[0])]:.2f} / {m[(k, n, PERIODS[-1])]:.2f}")

# loss series per target month: mean APE over all origins and horizons hitting that month
loss = {k: v.groupby(["name", "period", "target"])["ape"].mean() for k, v in raw.items()}
rng = np.random.default_rng(43)
idx = {}
for p in PERIODS:  # one index matrix per period, reused by every comparison (paired)
    n = len(loss["a"].loc[(NAMES[0], p)])
    idx[p] = stationary_idx(n, 6, 5000, rng)


def compare(x, y, p):
    """Mean and 95% percentile interval of mean(x - y) over target months in period p."""
    xs, ys = x.loc[p], y.loc[p]
    assert (xs.index == ys.index).all()
    diff = (xs - ys).to_numpy()
    bs = diff[idx[p]].mean(axis=1)
    return diff.mean(), *np.percentile(bs, [2.5, 97.5])


def series(k, name):
    return loss[k].xs(name, level="name")


diff_rows, start_rows = [], []
for k in raw:
    for w in ("none", "9~32"):
        for p in PERIODS:
            diff_rows.append((k, w, p, *compare(series(k, f"d=0 | {w}"), series(k, f"d=1 | {w}"), p)))
for d in (1, 0):
    for w in ("none", "9~32"):
        for p in PERIODS:
            start_rows.append((f"d={d}", w, p, *compare(series("a", f"d={d} | {w}"), series("b", f"d={d} | {w}"), p)))
cols = ["mean_diff", "ci_lo", "ci_hi"]
dd = pd.DataFrame(diff_rows, columns=["setting", "input"] + ["period"] + cols)
ss = pd.DataFrame(start_rows, columns=["d", "input", "period"] + cols)
dd.to_csv(OUT / "e43_differencing.csv", index=False)
ss.to_csv(OUT / "e43_start.csv", index=False)

summ = []
for (k, w), g in dd.groupby(["setting", "input"], sort=False):
    g = g.set_index("period")
    n1, n0 = int((g["mean_diff"] > 0).sum()), int((g["mean_diff"] < 0).sum())
    key = g.loc[["official normal", "rebound 2023-12"]]
    if n1 >= 5 and (key["ci_lo"] > 0).all():
        v = "d=1 대표"
    elif n0 >= 5 and (key["ci_hi"] < 0).all():
        v = "d=0 대표"
    else:
        v = "둘을 나란히"
    summ.append(dict(kind="differencing", setting=k, d="", input=w, n_d1_better=n1, verdict=v))
verd = {r["verdict"] for r in summ}
if len(verd) > 1:
    for r in summ:
        r["verdict"] += " (설정에 따라 다름)"
for (d, w), g in ss.groupby(["d", "input"], sort=False):
    key = g.set_index("period").loc[["official normal", "rebound 2023-12"]]
    if (key["ci_lo"] > 0).all():
        v = "1991-01"
    elif (key["ci_hi"] < 0).all():
        v = "2005-01"
    else:
        v = "2005-01 유지, 1991-01은 민감도"
    summ.append(dict(kind="start", setting="", d=d, input=w, n_d1_better=np.nan, verdict=v))
pd.DataFrame(summ).to_csv(OUT / "e43_summary.csv", index=False)

pd.set_option("display.width", 200)
key = ["official normal", "rebound 2023-12"]
print(dd[dd["period"].isin(key)].round(2).to_string(index=False))
print(ss[ss["period"].isin(key)].round(2).to_string(index=False))
print(pd.DataFrame(summ).to_string(index=False))
