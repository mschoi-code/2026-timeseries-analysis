"""E22: rebound evaluation extended to 2026-08 (KOSIS API data), frozen vs monthly re-estimated, and 2031 scenarios
redone with data through 2026-08. Report only; rules in notes/decisions.md.

Run from sarimax_etc/: python -I scripts/extend_rebound.py   (BIRTHS_WORKERS sets the process count, default 6)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))  # appended last: scripts run with python -I
sys.path.append(str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import realtime as R  # noqa: E402
from econ_var import vital  # noqa: E402

WORKERS = int(os.environ.get("BIRTHS_WORKERS", 6))
DESIGNS = {"deck (no lag)": 0, "real-time (2-month lag)": 2}
LAST = pd.Timestamp("2026-08-01")
ORIGINS = pd.date_range("2023-12-01", "2026-07-01", freq="MS")
FULL = ORIGINS[ORIGINS + R.mo(12) <= LAST]  # origins whose 12 targets are all published

# swap in the API series; realtime's functions read these module globals at call time and forked workers inherit them
team = R.m
api = pd.DataFrame({"births": vital("출생아수(명)"), "marr": vital("혼인건수(건)")})
assert api.index[-1] == LAST and (api.loc[team.index] - team).abs().max().max() < 1e-9, "API differs from the team file"
R.m = api
R.y = np.log(api.births["2005":LAST]).rename("y")
R.level = np.exp(R.y)


def models():
    out = []
    for d, spec in (("d=1", R.D1), ("d=0", R.D0)):
        out.append(dict(name=f"{d} | SARIMA | no weekdays", spec=spec, calendar=False))
        for lo, hi in ((9, 32), (12, 35)):
            out.append(dict(name=f"{d} | newlywed {lo}~{hi} | no weekdays", spec=spec, calendar=False, kind="win", lo=lo, hi=hi))
    return out


def scored(name, scheme, o, f, converged=True):
    f = f[f.index <= LAST]
    a = R.level[f.index]
    return [dict(name=name, scheme=scheme, o=o, h=h, ape=float(abs(v / a[t] - 1) * 100), err=float(v - a[t]), converged=converged)
            for h, (t, v) in enumerate(f.items(), 1)]


def run(model):
    rows, res0 = [], None
    for o in ORIGINS:
        if res0 is None:
            res0, f = R.path(None, model, o)
            assert res0.mle_retvals["converged"], model["name"]
            rows += scored(model["name"], "frozen", o, f) + scored(model["name"], "refit", o, f)
            continue
        rows += scored(model["name"], "frozen", o, R.path(None, model, o, res0=res0)[1])
        r, f = R.path(None, model, o)
        rows += scored(model["name"], "refit", o, f, bool(r.mle_retvals["converged"]))
    return rows


def naive():
    rows = []
    for o in ORIGINS:
        for scheme in ("frozen", "refit"):
            rows += scored("seasonal naive", scheme, o, R.naive_path(o))
    return rows


def scen(args):
    lo, hi = args
    return R.scenarios(lo, hi, women=False, calendar=False)[0]


def main():
    rows = []
    for design, lag in DESIGNS.items():
        R.PUB_LAG = lag
        with ProcessPoolExecutor(WORKERS) as ex:
            rows += [r | {"design": design} for part in ex.map(run, models()) for r in part]
        rows += [r | {"design": design} for r in naive()]
    B = pd.DataFrame(rows)
    B.to_csv(R.REP / "34_extended_by_origin_h.csv", index=False)
    print("monthly refits not converged:", B[~B.converged][["design", "name", "o"]].drop_duplicates().to_string(index=False) if (~B.converged).any() else "none")

    per_o = B[B.o.isin(FULL)].groupby(["design", "name", "scheme", "o"], sort=False).ape.mean().reset_index()
    full = per_o.groupby(["design", "name", "scheme"], sort=False).ape.agg(["mean", "count"]).reset_index()
    first20 = per_o[per_o.o < FULL[-1]].groupby(["design", "name", "scheme"], sort=False).ape.mean()

    # the first 20 frozen origins must reproduce E10
    e10 = pd.read_csv(R.REP / "22_first_analysis_summary.csv")
    e10 = e10[e10.period == "rebound 2023-12"].set_index(["design", "name"]).mape
    mine = first20.xs("frozen", level="scheme")
    assert (mine - e10.loc[mine.index]).abs().max() < 1e-3, "E10 rebound not reproduced"
    full.to_csv(R.REP / "34_extended_summary.csv", index=False)

    byh = B.groupby(["design", "name", "scheme", "h"], sort=False).ape.agg(["mean", "count"]).reset_index()
    byh.to_csv(R.REP / "34_extended_by_h.csv", index=False)

    with ProcessPoolExecutor(2) as ex:
        S = pd.concat(list(ex.map(scen, ((9, 32), (12, 35)))), ignore_index=True)
    S.to_csv(R.REP / "34_scenarios_paths.csv", index=False)
    fr = pd.read_csv(R.REP / "10_fixed_rate_path.csv", index_col=0).births_at_2025_rates
    ratio = fr[2031] / fr[2026]  # same structure adjustment as E13
    actual25 = R.level["2025"].sum()
    y31 = S[S.year == 2031].pivot_table(index=["order", "window"], columns=["rate", "population"], values="births", sort=False)
    old = pd.read_csv(R.REP / "25_scenarios_2031.csv").set_index(["order", "window", "rate"]).fixed_rate_structure
    O = pd.DataFrame([dict(order=d, window=w, rate=rate, fixed_rate_structure=r[(rate, "frozen")] * ratio,
                           e13_through_2026_07=old[(d, w, rate)]) for (d, w), r in y31.iterrows() for rate in ("hold", "decline")])
    O["vs_2025_pct"] = (O.fixed_rate_structure / actual25 - 1) * 100
    O.to_csv(R.REP / "34_scenarios_2031.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"reproduced E10 rebound (first 20 frozen origins); full-horizon origins {FULL[0]:%Y-%m}~{FULL[-1]:%Y-%m} (n={len(FULL)})")
    for design in DESIGNS:
        w = full[full.design == design].pivot_table(index="name", columns="scheme", values="mean", sort=False)
        w["E10 (20 frozen)"] = e10.xs(design, level="design").reindex(w.index)
        print(f"\n{design}: rebound MAPE %, 12-month origins\n", w.round(2).to_string())
        h = byh[byh.design == design].pivot_table(index=["scheme", "name"], columns="h", values="mean", sort=False)
        n = byh[(byh.design == design)].groupby("h")["count"].first()
        print(f"\n{design}: MAPE % by horizon, every scorable origin (n by h: {n.tolist()})\n", h.round(2).to_string())
    print("\n2031 births, newlywed only, no weekdays, data through 2026-08 (structure-adjusted, vs E13)\n", O.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
