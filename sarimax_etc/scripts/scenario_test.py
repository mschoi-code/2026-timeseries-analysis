"""E25: forecast track vs scenario track; how well marriage scenarios would have bracketed past births. Report only.

Rules are in notes/decisions.md. Run from sarimax_etc/: python -I scripts/scenario_test.py   (BIRTHS_WORKERS, default 6)
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))  # appended last: scripts run with python -I
sys.path.append(str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import realtime as R  # noqa: E402
from marriage_stage import ACTUAL, ACTUAL_M, ORIGINS, actual_fill, model_fill  # noqa: E402

warnings.filterwarnings("ignore")
WORKERS = int(os.environ.get("BIRTHS_WORKERS", 6))
m, mo = R.m, R.mo


def growth(g):
    def fill(known_to, end):
        """Published marriages, then the same month a year earlier times (1+g): compounds once a year."""
        out = m.marr[:known_to].copy()
        for t in pd.date_range(known_to + mo(1), end, freq="MS"):
            out[t] = out[t - mo(12)] * (1 + g)
        return out
    return fill


FILLS = {"hold": growth(0.0), "+5%": growth(0.05), "-5%": growth(-0.05), "marriage model": model_fill, "actual (upper bound)": actual_fill}
SCEN = ["-5%", "hold", "+5%"]


def models():
    out = []
    for d, spec in (("d=1", R.D1), ("d=0", R.D0)):
        out.append(dict(name=f"{d} | SARIMA", spec=spec, calendar=False))
        for lo, hi in ((9, 32), (12, 35)):
            out.append(dict(name=f"{d} | newlywed {lo}~{hi}", spec=spec, calendar=False, kind="win", lo=lo, hi=hi))
    return out


def job(args):
    model, o, months, fill = args
    R.extend_marr = FILLS[fill]  # frames() reads it at call time
    r, f = R.path(None, model, o, months=months)
    assert r.mle_retvals["converged"], (model["name"], o, fill)
    return dict(name=model["name"], origin=o, months=months, fill=fill, forecast=f)


def main():
    jobs = [(mdl, o, n, fill) for mdl in models() for o, n in ORIGINS.items() for fill in (["hold"] if "SARIMA" in mdl["name"] else FILLS)]
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(job, jobs))

    annual, monthly = [], []
    for r in res:
        f = r["forecast"]
        if r["months"] == 60:
            for yr, v in f.groupby(f.index.year).sum().items():
                annual.append(dict(name=r["name"], fill=r["fill"], origin=r["origin"].year, ahead=yr - r["origin"].year, births=v, error=(v / ACTUAL[yr] - 1) * 100))
        else:
            a = R.level[f.index]
            ape = (np.abs(f - a) / a * 100).values
            monthly.append(dict(name=r["name"], fill=r["fill"], all_31=ape.mean(), h1_12=ape[:12].mean(), h13_24=ape[12:24].mean(), h25_31=ape[24:].mean(), bias_31=((f / a - 1) * 100).mean()))
    A, M = pd.DataFrame(annual), pd.DataFrame(monthly)

    old = pd.read_csv(R.REP / "25_backtest_newlywed.csv")
    chk = A[A.fill == "hold"].merge(old, on=["name", "origin", "ahead"], suffixes=("", "_old"))
    assert len(chk) == 120 and (chk.error - chk.error_old).abs().max() < 1e-3, "25 not reproduced"

    # T3: does the -5%..+5% band hold the actual annual births?
    B = A[A.fill.isin(SCEN)].pivot_table(index=["name", "origin", "ahead"], columns="fill", values="births").reset_index()
    B["actual"] = B.apply(lambda r: ACTUAL[r.origin + r.ahead], axis=1)
    B["lo"], B["hi"] = B[SCEN].min(axis=1), B[SCEN].max(axis=1)
    B["inside"] = (B.actual >= B.lo) & (B.actual <= B.hi)
    B["width"] = (B.hi - B.lo) / B.actual * 100
    B["miss"] = np.where(B.actual > B.hi, (B.actual / B.hi - 1) * 100, np.where(B.actual < B.lo, (B.actual / B.lo - 1) * 100, 0.0))

    mrows = []
    for o in [o for o, n in ORIGINS.items() if n == 60]:
        known_to, end = o - mo(R.PUB_LAG), o + mo(60)
        band = {g: FILLS[g](known_to, end)[o + mo(1):end] for g in SCEN}
        ann = {g: s.groupby(s.index.year).sum() for g, s in band.items()}
        for yr in ann["hold"].index:
            lo, hi = min(ann[g][yr] for g in SCEN), max(ann[g][yr] for g in SCEN)
            a = ACTUAL_M[yr]
            mrows.append(dict(origin=o.year, ahead=yr - o.year, inside=lo <= a <= hi, hold_error=(ann["hold"][yr] / a - 1) * 100, lo_error=(lo / a - 1) * 100, hi_error=(hi / a - 1) * 100))
    MB = pd.DataFrame(mrows)

    A.to_csv(R.REP / "37_annual.csv", index=False)
    M.to_csv(R.REP / "37_rebound_31m.csv", index=False)
    B.to_csv(R.REP / "37_band_births.csv", index=False)
    MB.to_csv(R.REP / "37_band_marriages.csv", index=False)

    pd.set_option("display.width", 220)
    print("reproduced 25 for hold filling (120 cells)")
    mae = A.assign(a=A.error.abs()).pivot_table(index=["name", "fill"], columns="ahead", values="a", sort=False)
    mae["mean"] = mae.mean(axis=1)
    print("\nT1/T2/T4 annual births, mean absolute error %, December 2015~2020 origins\n", mae.round(1).to_string())
    print("\nannual births, mean signed error %\n", A.pivot_table(index=["name", "fill"], columns="ahead", values="error", sort=False).round(1).to_string())
    print("\nT3 births inside the -5%..+5% band: share of 6 origins / mean width % / mean miss % when outside\n",
          B.groupby(["name", "ahead"]).agg(inside=("inside", "mean"), width=("width", "mean"), miss=("miss", lambda s: s[s != 0].mean() if (s != 0).any() else 0.0)).unstack("ahead").round(2).to_string())
    print("\nT3 marriages inside the band, by origin and year ahead (signed errors %)\n", MB.round(1).to_string(index=False))
    print("\n2023-12 origin, 31 months, MAPE % by horizon\n", M.set_index(["name", "fill"]).round(2).to_string())


if __name__ == "__main__":
    main()
