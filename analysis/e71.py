"""E71: E25 redone for the 0~47 main model: MAPE by horizon and 80/95% interval coverage, real-time design only.

Run from the repo root: python -I analysis/e71.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
from e32_final import R  # noqa: E402  (API data through 2026-08)
import extend_rebound as E  # noqa: E402  (already imported by e32_final; origins and last month)

assert R.PUB_LAG == 2 and E.LAST == R.y.index[-1]
MODELS = [
    dict(name="d=1 | 0~47", spec=R.D1, calendar=False, kind="win", lo=0, hi=47),
    dict(name="d=1 | 9~32", spec=R.D1, calendar=False, kind="win", lo=9, hi=32),
    dict(name="d=1 | none", spec=R.D1, calendar=False),
    dict(name="d=1 | 0~47 + women", spec=R.D1, calendar=False, kind="win", lo=0, hi=47, women="safe"),
]
HGRP = {h: f"{3 * ((h - 1) // 3) + 1}~{3 * ((h - 1) // 3) + 3}" for h in range(1, 13)}


def forecast(model, o, res0=None):
    """realtime.path that also keeps the log-scale 80/95% intervals, back-transformed (copied from scripts/uncertainty.py)."""
    ex, known_to = R.frames(model, o)
    tr = R.y[:known_to]
    r = R.fit(tr, R.xo(ex), model["spec"]) if res0 is None else res0.apply(tr, exog=R.xo(ex.loc[tr.index]))
    fut = ex.loc[known_to + R.mo(1):]
    g = r.get_forecast(len(fut), exog=R.xo(fut))
    tg = pd.date_range(o + R.mo(1), periods=12, freq="MS")
    out = pd.DataFrame({"f": g.predicted_mean})
    for a in (80, 95):
        ci = g.conf_int(alpha=1 - a / 100)
        out[f"lo{a}"], out[f"hi{a}"] = ci.iloc[:, 0], ci.iloc[:, 1]
    return r, np.exp(out.loc[tg])


def rows_of(F, name, period, scheme, o):
    F = F[F.index <= E.LAST]
    return [dict(name=name, period=period, scheme=scheme, o=o, h=h, t=t, actual=R.level[t], **F.loc[t].to_dict()) for h, t in enumerate(F.index, 1)]


def run(model):
    rows, res0 = [], None
    for o in R.NORMAL:
        r, F = forecast(model, o)
        assert r.mle_retvals["converged"], (model["name"], o)
        rows += rows_of(F, model["name"], "normal", "refit", o)
    for o in E.ORIGINS:
        if res0 is None:
            res0, F = forecast(model, o)
            assert res0.mle_retvals["converged"], model["name"]
            rows += rows_of(F, model["name"], "rebound", "frozen", o) + rows_of(F, model["name"], "rebound", "refit", o)
            continue
        rows += rows_of(forecast(model, o, res0)[1], model["name"], "rebound", "frozen", o)
        r, F = forecast(model, o)
        rows += [x | dict(converged=bool(r.mle_retvals["converged"])) for x in rows_of(F, model["name"], "rebound", "refit", o)]
    return rows


def coverage(B):
    out = []
    for hg in ["all", *dict.fromkeys(HGRP.values())]:
        g = B if hg == "all" else B[B.h.map(HGRP) == hg]
        for keys, s in g.groupby(["name", "period", "scheme"], sort=False):
            r = dict(zip(["name", "period", "scheme"], keys), h=hg, n=len(s))
            for a in (80, 95):
                above, below = s.actual > s[f"hi{a}"], s.actual < s[f"lo{a}"]
                miss = above | below
                r |= {f"cov{a}": 100 * (1 - miss.mean()), f"above{a}": 100 * above.sum() / miss.sum() if miss.any() else np.nan, f"misses{a}": int(miss.sum())}
            out.append(r)
    return pd.DataFrame(out)


if __name__ == "__main__":
    with ProcessPoolExecutor(len(MODELS)) as ex:
        B = pd.DataFrame([r for part in ex.map(run, MODELS) for r in part])
    if "converged" in B and (B.converged == False).any():  # noqa: E712  (NaN rows are the non-refit ones)
        print("monthly refits not converged:", B[B.converged == False][["name", "o"]].drop_duplicates().to_string(index=False))  # noqa: E712
    B["ape"] = (B.f / B.actual - 1).abs() * 100
    naive = pd.DataFrame([dict(name="seasonal naive", o=o, h=h, ape=abs(v / R.level[t] - 1) * 100)
                          for o in E.ORIGINS for h, (t, v) in enumerate(R.naive_path(o).items(), 1) if t <= E.LAST])
    fr = B[(B.period == "rebound") & (B.scheme == "frozen")]
    H = pd.concat([fr, naive]).groupby(["name", "h"]).ape.mean().unstack()
    C = coverage(B)

    # reproduction: E25 (9~32, SARIMA, naive; real-time, values as rounded in decisions.md) and E60 A2 (20 frozen origins)
    cv = C[C.h == "all"].set_index(["name", "period", "scheme"])
    for key, (c80, c95) in {("d=1 | 9~32", "normal", "refit"): (89, 100), ("d=1 | 9~32", "rebound", "frozen"): (75, 97),
                            ("d=1 | none", "rebound", "frozen"): (34, 69)}.items():
        assert abs(cv.loc[key, "cov80"] - c80) <= 0.5 and abs(cv.loc[key, "cov95"] - c95) <= 0.5, (key, cv.loc[key])
    assert cv.loc[("d=1 | 9~32", "normal", "refit"), "n"] == 96 and cv.loc[("d=1 | 9~32", "rebound", "frozen"), "n"] == 318
    for name, h1, h12 in (("d=1 | 9~32", 3.60, 7.82), ("d=1 | none", 4.47, 14.89), ("seasonal naive", 8.13, 12.88)):
        assert abs(H.loc[name, 1] - h1) <= 0.005 and abs(H.loc[name, 12] - h12) <= 0.005, (name, H.loc[name, [1, 12]])
    first20 = fr[fr.o <= pd.Timestamp("2025-07-01")].groupby(["name", "o"]).ape.mean().groupby("name").mean()
    assert abs(first20["d=1 | 0~47"] - 5.85) < 0.015 and abs(first20["d=1 | 9~32"] - 6.00) < 0.015, first20
    print("reproduced E25 (9~32, SARIMA, naive: coverage and h=1/h=12 MAPE) and E60 A2 rebound 5.85")

    o = pd.Timestamp("2023-12-01")
    fan = fr[fr.o == o].copy()
    fan["pct_err"] = (fan.f / fan.actual - 1) * 100
    fan["in80"], fan["in95"] = fan.actual.between(fan.lo80, fan.hi80), fan.actual.between(fan.lo95, fan.hi95)

    B.to_csv(OUT / "e71_intervals.csv", index=False)
    C.to_csv(OUT / "e71_coverage.csv", index=False)
    H.to_csv(OUT / "e71_by_h.csv")
    fan.to_csv(OUT / "e71_fan.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nrebound MAPE % by horizon (2023-12 coefficients, every scorable origin)\n", H.round(2).to_string())
    print("\nrebound MAPE, first 20 frozen origins:", first20.round(2).to_dict())
    print("\ncoverage % (above = share of misses where actual > upper)\n",
          C.pivot_table(index=["name", "period", "scheme"], columns="h", values=["cov80", "cov95", "above80"], sort=False).round(0).to_string())
    print("\nfan at origin 2023-12: months inside 80% / 95%, mean % error, mean 95% width % of point")
    print(fan.groupby("name").apply(lambda s: pd.Series(dict(in80=s.in80.sum(), in95=s.in95.sum(), mean_pct_err=s.pct_err.mean(),
                                                             w95_h1=(s.hi95 / s.f - s.lo95 / s.f).iloc[0] * 100, w95_h12=(s.hi95 / s.f - s.lo95 / s.f).iloc[-1] * 100)),
                                    include_groups=False).round(1).to_string())
