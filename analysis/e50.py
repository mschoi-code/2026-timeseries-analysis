"""E50: pick the marriage window at each rebound origin from forecasts scored by then, plus a frozen 2026-10 forecast.

Saved E38 forecasts only for the selection; the frozen forecast is the one new fit. Run from the repo root:
python -I analysis/e50.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
WINDOWS = ["none", "12~35", "9~32", "14~37", "14~25", "14~49", "14~61", "9~20", "12~23"]
REB = "rebound 2023-12"
LAG = pd.DateOffset(months=2)  # realtime.PUB_LAG
FROZEN = OUT / "e50_frozen.csv"


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py (its import loads realtime)
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


P = pd.read_csv(OUT / "e38_e41_paths.csv", parse_dates=["origin", "target"])
P["ape"] = (P["forecast"] - P["actual"]).abs() / P["actual"] * 100
origins = sorted(P.loc[P["period"] == REB, "origin"].unique())


def select(d, o, recent):
    """Candidate with the lowest target-month loss over forecasts whose target was published by origin o."""
    known = o - LAG
    v = P[P["name"].isin([f"d={d} | {w}" for w in WINDOWS]) & (P["target"] <= known)]
    if recent:
        v = v[v["target"] > known - pd.DateOffset(months=36)]
    loss = v.groupby(["name", "target"])["ape"].mean().groupby("name").mean()
    assert len(loss) == len(WINDOWS), (d, o, len(loss))
    return loss.idxmin(), int(v["target"].nunique())


rows, picks = [], []
for d in (1, 0):
    reb = P[(P["period"] == REB) & P["name"].str.startswith(f"d={d} |")]
    fixed = {w: reb[reb["name"] == f"d={d} | {w}"] for w in ("none", "9~32")}
    for rule in ("all", "recent36"):
        chosen = []
        for o in origins:
            name, n_val = select(d, o, rule == "recent36")
            picks.append(dict(d=f"d={d}", rule=rule, origin=o.date(), pick=name.split(" | ")[1], n_val_targets=n_val))
            chosen.append(reb[(reb["name"] == name) & (reb["origin"] == o)])
        sel = pd.concat(chosen)
        rows.append((f"d={d}", rule, sel, fixed))

# self-check: E10 rebound numbers from the same file
m = lambda f: f.groupby("origin")["ape"].mean().mean()
assert abs(m(rows[0][3]["none"]) - 9.52) < .015 and abs(m(rows[0][3]["9~32"]) - 6.00) < .015
print("self-checks passed (d=1 rebound none 9.52, 9~32 6.00)")

rng = np.random.default_rng(50)
n_t = P.loc[P["period"] == REB, "target"].nunique()
idx = stationary_idx(n_t, 6, 5000, rng)  # one matrix for every comparison (paired)
tl = lambda f: f.groupby("target")["ape"].mean()
summ = []
for d, rule, sel, fixed in rows:
    s = tl(sel)
    r = dict(d=d, rule=rule, mape_selected=m(sel), mape_none=m(fixed["none"]), mape_9_32=m(fixed["9~32"]))
    for ref in ("none", "9~32"):
        x = tl(fixed[ref])
        assert (x.index == s.index).all()
        diff = (x - s).to_numpy()
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        r |= {f"gain_vs_{ref}": diff.mean(), f"lo_vs_{ref}": lo, f"hi_vs_{ref}": hi}
    pk = pd.DataFrame(picks)
    pk = pk[(pk["d"] == d) & (pk["rule"] == rule)]
    r["picks"] = "; ".join(f"{k} x{v}" for k, v in pk["pick"].value_counts().items())
    r["verdict"] = ("이득이 남는다" if r["lo_vs_none"] > 0 else "남지 않는다" if r["hi_vs_none"] < 0 else "판단 보류")
    if set(pk["pick"]) == {"none"}:
        r["verdict"] = "그때 자료로는 혼인 모델을 고르지 않았다"
    summ.append(r)

S = pd.DataFrame(summ)
S.to_csv(OUT / "e50_summary.csv", index=False)
pd.DataFrame(picks).to_csv(OUT / "e50_picks.csv", index=False)
pd.set_option("display.width", 220)
print(S.round(2).to_string(index=False))
print(pd.DataFrame(picks).pivot_table(index="origin", columns=["d", "rule"], values="pick", aggfunc="first").to_string())

# frozen forecast for months nobody has seen yet; never overwritten
if FROZEN.exists():
    print(f"{FROZEN.name} exists, left unchanged")
else:
    sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
    from e32_final import R  # noqa: E402  (API data through 2026-08)
    assert R.y.index[-1] == pd.Timestamp("2026-08-01") and R.PUB_LAG == 2
    o = pd.Timestamp("2026-10-01")
    out = []
    for name, model in (("d=1 | none", dict(spec=R.D1, calendar=False)),
                        ("d=1 | 9~32", dict(spec=R.D1, calendar=False, kind="win", lo=9, hi=32))):
        res, f = R.path(None, model, o)
        assert res.mle_retvals["converged"], name
        out += [dict(name=name, origin=o.date(), target=t.date(), h=h, forecast=v, made="2026-12-04")
                for h, (t, v) in enumerate(f.items(), 1)]
    pd.DataFrame(out).to_csv(FROZEN, index=False)
    print(pd.DataFrame(out).pivot(index="target", columns="name", values="forecast").round(0).to_string())
