"""Overlap check: key verdicts under longer bootstrap blocks and every-other-month origins (forecast-window overlap 83%).
Saved paths only. Run from the repo root: python -I analysis/overlap_check.py   (writes analysis/overlap_check.csv)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

A = Path("analysis").resolve()
sys.path.append(str(A))
import e54  # noqa: E402  (stationary_idx)
import e73  # noqa: E402  (MAIN members, sarimax_d0)

SETTINGS = [("원래: 모든 기준점, 묶음 6", None, 6), ("모든 기준점, 묶음 12", None, 12),
            ("격월(짝수), 묶음 6", 0, 6), ("격월(짝수), 묶음 12", 0, 12), ("격월(홀수), 묶음 12", 1, 12)]
NORMAL = {"official normal", "normal"}  # December origins, no overlap: never thinned


def thin(P, parity):
    if parity is None:
        return P
    keep = []
    for p, g in P.groupby("period"):
        if p in NORMAL:
            keep.append(g)
            continue
        os_ = sorted(g.origin.unique())
        keep.append(g[g.origin.isin(os_[parity::2])])
    return pd.concat(keep)


def compare(P, base, other, periods, label, rng):
    """base - other target-month APE loss; positive = other better. Pooled row = mean over periods (S6 or S2)."""
    out = []
    for setting, parity, block in SETTINGS:
        Q = thin(P[P.name.isin([base, other])], parity)
        Q = Q.assign(ape=(Q.forecast - Q.actual).abs() / Q.actual * 100)
        tl = Q.groupby(["name", "period", "target"]).ape.mean()
        draws, pts = [], []
        for p in periods:
            D = (tl.loc[(base, p)] - tl.loc[(other, p)]).to_numpy()
            dm = D[e54.stationary_idx(len(D), block, 5000, rng)].mean(axis=1)
            draws.append(dm)
            pts.append(D.mean())
            if len(periods) == 1:
                break
        dm = np.mean(draws, axis=0)
        lo, hi = np.percentile(dm, [2.5, 97.5])
        n_or = Q[~Q.period.isin(NORMAL)].groupby("period").origin.nunique().max()
        out.append(dict(check=label, setting=setting, rebound_origins=n_or, diff=np.mean(pts), lo=lo, hi=hi,
                        verdict="낫다" if lo > 0 else "나쁘다" if hi < 0 else "구분되지 않음"))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(81)
    rows = []
    e60 = pd.read_csv(A / "e60_paths.csv", parse_dates=["origin", "target"])
    six = e54.PERIODS
    rows += compare(e60, "d=1 | none", "d=1 | A2", ["rebound 2023-12"], "E60 반등기: 0~47이 혼인 없음보다 (+면 0~47 나음)", rng)
    rows += compare(e60, "d=1 | 9~32", "d=1 | A2", six, "E61 6구간: 0~47이 9~32보다 (+면 0~47 나음)", rng)
    e76 = pd.read_csv(A / "e76_paths.csv", parse_dates=["origin", "target"])
    e76 = pd.concat([e60[e60.name == "d=1 | A2"], e76[e76.name.str.contains(r"\(2,1,2\)")]])
    rows += compare(e76, "d=1 | A2", e76.name.unique()[1], six, "E76 6구간: (2,1,2)가 주 모델보다", rng)
    e79 = pd.concat([e60[e60.name == "d=1 | A2"], pd.read_csv(A / "e79_paths.csv", parse_dates=["origin", "target"])])
    rows += compare(e79, "d=1 | A2", "d=1 | 0~47 + weekdays", six, "E79 6구간: 평일 판이 주 모델보다", rng)
    e80 = pd.read_csv(A / "e80_paths.csv", parse_dates=["origin", "target"])
    for o in ("M marriage SARIMA", "O actual (upper bound)"):
        rows += compare(e80, "S same month", o, six, f"E80 6구간: {o}가 전년 동월보다", rng)
    # E73: main-member mean vs F0 | A2 on the two harness periods (S2)
    P = pd.concat([pd.read_csv(A / "e65_paths.csv"), e73.sarimax_d0()], ignore_index=True)
    P["origin"], P["target"] = pd.to_datetime(P.origin), pd.to_datetime(P.target)
    F = P.pivot(index=e73.KEY, columns="name", values="forecast")
    act = P.pivot(index=e73.KEY, columns="name", values="actual")[e73.REF]
    mean = np.exp(np.log(F[list(e73.MAIN.values())]).mean(axis=1))
    C = pd.DataFrame({"forecast": mean, "actual": act}).reset_index().assign(name="main mean")
    R = pd.DataFrame({"forecast": F[e73.REF], "actual": act}).reset_index().assign(name=e73.REF)
    rows += compare(pd.concat([C, R]), e73.REF, "main mean", ["normal", "rebound"], "E73 S2: 주 구성원 평균이 주 모델보다", rng)

    T = pd.DataFrame(rows)
    out = Path(sys.argv[0]).with_name("overlap_check.csv")
    T.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    for c, g in T.groupby("check", sort=False):
        print(f"\n{c}\n", g.drop(columns="check").round(2).to_string(index=False))
