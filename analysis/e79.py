"""E79: six-period forecast accuracy of the main model plus log weekdays (0~47 + weekdays) against the main model.

Design in sarimax_etc/notes/decisions.md (E79). Evaluation reuses e54.paths; the main model comes from e60_paths.csv.
Run from the repo root: python -I analysis/e79.py
Writes analysis/e79_paths.csv, analysis/e79_summary.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e54  # noqa: E402

rt = e54.rt
MAIN, WD, W3 = "d=1 | A2", "d=1 | 0~47 + weekdays", "d=1 | A2 + weekdays + women"
MODELS = [dict(name=f"{MAIN} (rerun)", spec=rt.D1, calendar=False, kind="win", lo=0, hi=47),
          dict(name=WD, spec=rt.D1, calendar=True, kind="win", lo=0, hi=47)]


def metrics(P):
    P = P.assign(ape=(P.forecast - P.actual).abs() / P.actual * 100)
    return P.groupby(["name", "period", "origin"]).ape.mean().groupby(["name", "period"]).mean()


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(e54.paths, MODELS))
    P = pd.concat([r[0] for r in res], ignore_index=True)
    AIC = pd.concat([r[1] for r in res], ignore_index=True)
    assert AIC.converged.all(), AIC[~AIC.converged]
    M = metrics(P)
    rerun = MODELS[0]["name"]
    assert abs(M[(rerun, "official normal")] - 3.84) < .015 and abs(M[(rerun, "rebound 2023-12")] - 5.85) < .015, M[rerun]

    e60 = pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"]).query("name == @MAIN")
    e61 = pd.read_csv(OUT / "e61_paths.csv", parse_dates=["origin", "target"])
    e61 = e61[(e61.name == W3) & (e61.start == "2005-01")] if "start" in e61 else e61[e61.name == W3]
    keys = ["period", "origin", "target"]
    chk = P[P.name == rerun].merge(e60, on=keys, suffixes=("", "_e60"))
    assert len(chk) == len(e60) and np.allclose(chk.forecast, chk.forecast_e60, rtol=1e-6), "E60 A2 not reproduced"
    A = pd.concat([e60.assign(name=MAIN), P[P.name == WD], e61.assign(name=W3)[e60.columns]], ignore_index=True)
    assert A.groupby("name").size().nunique() == 1, A.groupby("name").size()
    Mt = metrics(A)

    A["ape"] = (A.forecast - A.actual).abs() / A.actual * 100
    tl = A.groupby(["name", "period", "target"]).ape.mean()
    rng = np.random.default_rng(79)
    rows, draws = [], {WD: [], W3: []}
    for p in e54.PERIODS:
        idx = None
        for other in (WD, W3):
            D = (tl.loc[(MAIN, p)] - tl.loc[(other, p)]).to_numpy()
            idx = e54.stationary_idx(len(D), 6, 5000, rng) if idx is None else idx  # one draw set per period
            dm = D[idx].mean(axis=1)
            draws[other].append(dm)
            lo, hi = np.percentile(dm, [2.5, 97.5])
            rows.append(dict(other=other, period=p, mape_main=Mt[(MAIN, p)], mape_other=Mt[(other, p)], diff=D.mean(), ci_lo=lo, ci_hi=hi))
    for other in (WD, W3):
        r = [x for x in rows if x["other"] == other]
        dm = np.mean(draws[other], axis=0)
        lo, hi = np.percentile(dm, [2.5, 97.5])
        rows.append(dict(other=other, period="S6", mape_main=np.mean([x["mape_main"] for x in r]),
                         mape_other=np.mean([x["mape_other"] for x in r]), diff=np.mean([x["diff"] for x in r]), ci_lo=lo, ci_hi=hi))
    S = pd.DataFrame(rows)
    S["verdict"] = np.where(S.ci_lo > 0, "낫다", np.where(S.ci_hi < 0, "나쁘다", "구분되지 않음"))
    byh = A.groupby(["name", "h"]).ape.mean().unstack("name")[[MAIN, WD, W3]]

    P[P.name == WD].to_csv(OUT / "e79_paths.csv", index=False)
    S.to_csv(OUT / "e79_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"reproduced E60 A2 (3.84 / 5.85); all {len(AIC)} coefficient fits converged\n")
    print("main - other (target-month loss, positive = other better)\n", S.round(2).to_string(index=False))
    print("\nMAPE by horizon, all six periods pooled\n", byh.round(2).to_string())
