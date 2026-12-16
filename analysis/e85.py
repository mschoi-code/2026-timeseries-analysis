"""E85: winsorize extreme year-over-year marriage changes (5th/95th percentile, real-time bounds) before the 0~47 window.

Design in sarimax_etc/notes/decisions.md (E85). Evaluation reuses e54.paths with realtime.extend_marr wrapped.
Run from the repo root: python -I analysis/e85.py
Writes analysis/e85_paths.csv, analysis/e85_summary.csv, analysis/e85_clipped.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e84  # noqa: E402  (compare_main, check_same_cells)

rt = e84.rt
seasonal = rt.extend_marr


def winsorize(known_to):
    """Published marriages with out-of-range yoy log changes pulled to the 5/95 bounds; the year-earlier value stays raw."""
    m = rt.m.marr[:known_to]
    g = np.log(m / m.shift(12))["2005":]
    lo, hi = g.quantile([0.05, 0.95])
    bad = g[(g < lo) | (g > hi)].index
    out = m.copy()
    out[bad] = m.shift(12)[bad] * np.exp(g[bad].clip(lo, hi))
    return out, bad, (lo, hi)


def extend_winsor(known_to, end):
    out, _, _ = winsorize(known_to)
    for t in pd.date_range(known_to + rt.mo(1), end, freq="MS"):
        out[t] = out[t - rt.mo(12)]
    return out


if __name__ == "__main__":
    # self-check: a month inside the bounds is untouched, a clipped month lands exactly on a bound
    w, bad, (lo, hi) = winsorize(pd.Timestamp("2026-06-01"))
    raw = rt.m.marr[:"2026-06"]
    keep = raw.index.difference(bad)
    assert np.allclose(w[keep], raw[keep]) and len(bad) > 0
    gb = np.log(w[bad] / raw.shift(12)[bad])
    assert np.all(np.isclose(gb, lo) | np.isclose(gb, hi))

    NAME = "d=1 | 0~47 winsorized"
    rt.extend_marr = extend_winsor
    P, AIC = e84.e54.paths(dict(name=NAME, spec=rt.D1, calendar=False, kind="win", lo=0, hi=47))
    rt.extend_marr = seasonal
    assert AIC.converged.all(), AIC[~AIC.converged]
    e84.check_same_cells(P)
    Mt, S = e84.compare_main(P, [NAME], 85)

    C = pd.DataFrame({"month": bad, "raw": raw[bad].values, "winsorized": w[bad].round(0).values,
                      "yoy_raw_pct": (np.exp(np.log(raw / raw.shift(12))[bad]) - 1).values * 100})
    P.to_csv(OUT / "e85_paths.csv", index=False)
    S.to_csv(OUT / "e85_summary.csv", index=False)
    C.to_csv(OUT / "e85_clipped.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"all {len(AIC)} coefficient fits converged; same cells as e60_paths.csv")
    print(f"bounds at known_to 2026-06: yoy {(np.exp(lo) - 1) * 100:.1f}% .. {(np.exp(hi) - 1) * 100:.1f}%, {len(bad)} months clipped\n")
    print("MAPE\n", Mt.round(2).to_string())
    print("\nmain - new (positive = new better)\n", S.round(2).to_string(index=False))
    print("\nclipped months (latest origin)\n", C.round(1).to_string(index=False))
