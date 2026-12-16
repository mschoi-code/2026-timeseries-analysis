"""E84: main model plus a recent-year marriage window (0~11) as a second term.

Design in sarimax_etc/notes/decisions.md (E84). Evaluation reuses e54.paths; the main model comes from e60_paths.csv.
Run from the repo root: python -I analysis/e84.py
Writes analysis/e84_paths.csv, analysis/e84_summary.csv. compare_main() is reused by E83 and E85.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e54  # noqa: E402

rt = e54.rt
MAIN = "d=1 | A2"
EARLY = pd.date_range("2023-12-01", periods=6, freq="MS")


def main_paths():
    return pd.read_csv(OUT / "e60_paths.csv", parse_dates=["origin", "target"]).query("name == @MAIN")


def compare_main(P, others, seed):
    """MAPE table and main - other target-month loss differences with stationary-bootstrap 95% intervals."""
    A = pd.concat([main_paths(), P[P.name.isin(others)]], ignore_index=True)
    A["ape"] = (A.forecast - A.actual).abs() / A.actual * 100
    by_o = A.groupby(["name", "period", "origin"]).ape.mean()
    Mt = by_o.groupby(["name", "period"]).mean().unstack("period")[e54.PERIODS]
    Mt["S6"] = Mt.mean(axis=1)
    Mt["rebound first 6"] = by_o.xs("rebound 2023-12", level="period").unstack("name").loc[EARLY].mean()
    tl = A.groupby(["name", "period", "target"]).ape.mean()
    rng = np.random.default_rng(seed)
    rows, draws = [], {o: [] for o in others}
    for p in e54.PERIODS:
        idx = None
        for o in others:
            D = (tl.loc[(MAIN, p)] - tl.loc[(o, p)]).to_numpy()
            idx = e54.stationary_idx(len(D), 6, 5000, rng) if idx is None else idx
            dm = D[idx].mean(axis=1)
            draws[o].append(dm)
            lo, hi = np.percentile(dm, [2.5, 97.5])
            rows.append(dict(other=o, period=p, diff=D.mean(), ci_lo=lo, ci_hi=hi))
    for o in others:
        dm = np.mean(draws[o], axis=0)
        lo, hi = np.percentile(dm, [2.5, 97.5])
        rows.append(dict(other=o, period="S6", diff=np.mean([r["diff"] for r in rows if r["other"] == o]), ci_lo=lo, ci_hi=hi))
    S = pd.DataFrame(rows)
    S["verdict"] = np.where(S.ci_lo > 0, "낫다", np.where(S.ci_hi < 0, "나쁘다", "구분되지 않음"))
    return Mt, S


def check_same_cells(P):
    ref = main_paths()
    for n, g in P.groupby("name"):
        c = g.merge(ref, on=["period", "origin", "target"], suffixes=("", "_ref"))
        assert len(c) == len(ref) == len(g) and np.allclose(c.actual, c.actual_ref), n


_frames = rt.frames


def frames_recent(model, o, months=12):
    """Main-model frame plus the recent-year window (0~11) as its own column (realtime 'wins' would name both marr0)."""
    ex, known_to = _frames(model, o, months)
    if model.get("recent"):
        ex["recent"] = rt.window(0, 11, rt.extend_marr(known_to, o + rt.mo(months))).reindex(ex.index)
        assert ex.notna().all().all()
    return ex, known_to


if __name__ == "__main__":
    NAME = "d=1 | 0~47 + 0~11"
    model = dict(name=NAME, spec=rt.D1, calendar=False, kind="win", lo=0, hi=47, recent=True)
    rt.frames = frames_recent
    P, AIC = e54.paths(model)
    assert AIC.converged.all(), AIC[~AIC.converged]
    check_same_cells(P)
    ex, known_to = rt.frames(model, pd.Timestamp("2023-12-01"))
    assert list(ex.columns) == ["marr", "recent"]
    r = rt.fit(rt.y[:known_to], ex, rt.D1)
    coefs = pd.DataFrame({"b": r.params[["marr", "recent"]], "se": r.bse[["marr", "recent"]]})
    Mt, S = compare_main(P, [NAME], 84)
    P.to_csv(OUT / "e84_paths.csv", index=False)
    S.to_csv(OUT / "e84_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"all {len(AIC)} coefficient fits converged; same cells as e60_paths.csv\n")
    print("MAPE\n", Mt.round(2).to_string())
    print("\nmain - new (positive = new better)\n", S.round(2).to_string(index=False))
    print("\ncoefficients at the 2023-12 origin (2005 training)\n", coefs.round(3).to_string())
