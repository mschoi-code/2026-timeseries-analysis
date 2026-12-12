"""E80: how unpublished marriages are filled in the main model's 0~47 window (same month last year, recent growth,
marriage SARIMA, actual marriages as an upper bound).

Design in sarimax_etc/notes/decisions.md (E80). Evaluation reuses e54.paths with realtime.extend_marr swapped.
Run from the repo root: python -I analysis/e80.py
Writes analysis/e80_paths.csv, analysis/e80_summary.csv, analysis/e80_by_h.csv, analysis/e80_marr.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e54  # noqa: E402
import e33_e34  # noqa: E402  (recent_growth, actual_marriages; it imports realtime the same way)

rt = e54.rt
sys.path.append(str(OUT.parent / "sarimax_etc/scripts"))
import marriage_stage as ms  # noqa: E402  (E11 marriage SARIMA fill)

assert e33_e34.rt is rt and ms.m is rt.m or np.allclose(ms.m.marr, rt.m.marr.reindex(ms.m.index))
seasonal = rt.extend_marr


def marr_model(known_to, end):
    out = ms.model_fill(known_to, end)
    return out[:end]


FILLS = {"S same month": seasonal, "G recent growth": e33_e34.recent_growth,
         "M marriage SARIMA": marr_model, "O actual (upper bound)": e33_e34.actual_marriages}
MODEL = dict(spec=rt.D1, calendar=False, kind="win", lo=0, hi=47)


def job(label):
    with patch.object(rt, "extend_marr", FILLS[label]):
        P, A = e54.paths(MODEL | dict(name=label))
    return P, A


def marr_errors():
    """Monthly marriage APE on the filled months (known_to+1 .. origin+12) at each evaluation origin."""
    rows = []
    origins = [(p, o) for p in ["official normal"] for o in rt.NORMAL] + [
        (p, o) for p, s in rt.BLOCKS.items() for o in pd.date_range(s, periods=20, freq="MS")]
    for p, o in origins:
        known_to, end = o - rt.mo(rt.PUB_LAG), o + rt.mo(12)
        act = rt.m.marr[known_to + rt.mo(1):end]
        for label in ("S same month", "G recent growth", "M marriage SARIMA"):
            f = FILLS[label](known_to, end)[act.index]
            rows.append(dict(fill=label, period=p, origin=o, mape=((f / act - 1).abs() * 100).mean(), bias=((f / act - 1) * 100).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        res = dict(zip(FILLS, ex.map(job, FILLS)))
        mres = ex.submit(marr_errors).result()
    P = pd.concat([r[0] for r in res.values()], ignore_index=True)
    AIC = pd.concat([r[1] for r in res.values()], ignore_index=True)
    assert AIC.converged.all(), AIC[~AIC.converged]

    e60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"]).query("name == 'd=1 | A2'")
    chk = P[P.name == "S same month"].merge(e60, on=["period", "origin", "target"], suffixes=("", "_e60"))
    assert len(chk) == len(e60) and np.allclose(chk.forecast, chk.forecast_e60, rtol=1e-6), "E60 A2 not reproduced"

    P["ape"] = (P.forecast - P.actual).abs() / P.actual * 100
    Mt = P.groupby(["name", "period", "origin"]).ape.mean().groupby(["name", "period"]).mean()
    tl = P.groupby(["name", "period", "target"]).ape.mean()
    base = "S same month"
    rng = np.random.default_rng(80)
    rows, draws = [], {k: [] for k in FILLS if k != base}
    for p in e54.PERIODS:
        idx = None
        for other in draws:
            D = (tl.loc[(base, p)] - tl.loc[(other, p)]).to_numpy()
            idx = e54.stationary_idx(len(D), 6, 5000, rng) if idx is None else idx
            dm = D[idx].mean(axis=1)
            draws[other].append(dm)
            lo, hi = np.percentile(dm, [2.5, 97.5])
            rows.append(dict(fill=other, period=p, mape_S=Mt[(base, p)], mape_fill=Mt[(other, p)], diff=D.mean(), ci_lo=lo, ci_hi=hi))
    for other in draws:
        r = [x for x in rows if x["fill"] == other]
        dm = np.mean(draws[other], axis=0)
        lo, hi = np.percentile(dm, [2.5, 97.5])
        rows.append(dict(fill=other, period="S6", mape_S=np.mean([x["mape_S"] for x in r]), mape_fill=np.mean([x["mape_fill"] for x in r]),
                         diff=np.mean([x["diff"] for x in r]), ci_lo=lo, ci_hi=hi))
    S = pd.DataFrame(rows)
    S["verdict"] = np.where(S.ci_lo > 0, "낫다", np.where(S.ci_hi < 0, "나쁘다", "구분되지 않음"))
    byh = P.groupby(["name", "h"]).ape.mean().unstack("name")[list(FILLS)]
    reb_h = P[P.period == "rebound 2023-12"].groupby(["name", "h"]).ape.mean().unstack("name")[list(FILLS)]
    mm = mres.groupby(["fill", mres.period == "rebound 2023-12"])[["mape", "bias"]].mean().rename_axis(["fill", "rebound"])

    P.drop(columns="ape").to_csv(OUT / "e80_paths.csv", index=False)
    S.to_csv(OUT / "e80_summary.csv", index=False)
    pd.concat({"all": byh, "rebound": reb_h}, names=["scope"]).to_csv(OUT / "e80_by_h.csv")
    mres.to_csv(OUT / "e80_marr.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"reproduced E60 A2 with S; all {len(AIC)} birth-coefficient fits converged\n")
    print("MAPE by period\n", Mt.unstack("name")[list(FILLS)].reindex(e54.PERIODS).round(2).to_string())
    print("\nS - fill (target-month loss, positive = fill better)\n", S.round(2).to_string(index=False))
    print("\nMAPE by horizon, six periods pooled\n", byh.round(2).to_string())
    print("\nMAPE by horizon, rebound\n", reb_h.round(2).to_string())
    print("\nmarriage error on filled months (rebound=True for the rebound block)\n", mm.round(2).to_string())
