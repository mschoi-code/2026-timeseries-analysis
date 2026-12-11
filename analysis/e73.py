"""E73: general ensembles (mean, median, trimmed mean) of seven saved model families on the main-model marriage input 0~47.

Design in sarimax_etc/notes/decisions.md (E73). Saved forecasts only, no new fits.
Run from the repo root: python -I analysis/e73.py
Writes analysis/e73_{members,ensemble}.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))
import e64  # noqa: E402
import e65  # noqa: E402

KEY = ["period", "origin", "target", "h"]
PERIOD = {"official normal": "normal", "rebound 2023-12": "rebound"}
D0 = {"d=0 | none": "none", "d=0 | 9~32": "9~32", "d=0 | A1": "A1", "d=0 | A2": "A2", "d=0 | A2 + women": "A2+women"}
FAMS = {"F0": "SARIMAX d=1", "D0": "SARIMAX d=0", "F2": "VAR dummy", "F3": "ridge panel", "F4": "TimesFM", "F1": "AR2 reg", "HW": "Holt-Winters"}
MAIN = {f: f"{f} | A2" for f in FAMS} | {"HW": "HW | none"}  # declared: every family on the main-model input
REF, REF2 = "F0 | A2", "F0 | 9~32"
# known (normal, rebound): E60/E65, E10, E62, E61, E65 secondary table C1
KNOWN = {REF: (3.84, 5.85), REF2: (4.57, 6.00), "D0 | A2": (4.86, 12.85), "D0 | A2+women": (3.80, 8.78), "E65 C1": (4.04, 7.53)}


def sarimax_d0():
    """d=0 cells of E60 and E61, 2005 start, on the two harness periods."""
    b = pd.read_csv(OUT / "e61_paths.csv").query("start == '2005-01'").drop(columns="start")
    d = pd.concat([pd.read_csv(OUT / "e60_paths.csv"), b])
    d = d[d.name.isin(D0) & d.period.isin(PERIOD)]
    return d.assign(name="D0 | " + d.name.map(D0), period=d.period.map(PERIOD))


def combine(names, tag):
    L = np.log(F[list(names)])
    mid = np.sort(L.to_numpy(), axis=1)[:, 1:-1]  # drop the highest and lowest member at each cell
    return {f"{tag} mean": L.mean(axis=1), f"{tag} median": L.median(axis=1), f"{tag} trim": pd.Series(mid.mean(axis=1), index=L.index)}


if __name__ == "__main__":
    P = pd.concat([pd.read_csv(OUT / "e65_paths.csv"), sarimax_d0()], ignore_index=True)
    F = P.pivot(index=KEY, columns="name", values="forecast")  # raises on duplicate cells
    act = P.pivot(index=KEY, columns="name", values="actual")
    A = act[REF]
    assert len(F) == 12 * 28 and F.notna().all().all(), "every model on the same 8x12 normal + 20x12 rebound cells"
    assert np.allclose(act.to_numpy(), A.to_numpy()[:, None], rtol=1e-9), "same actuals in every file"

    T0 = e65.metrics(P.assign(actual=A[pd.MultiIndex.from_frame(P[KEY])].to_numpy()))
    BEST = {f: T0.loc[[f"{f} | {i}" for i in e65.INPUTS if f"{f} | {i}" in T0.index], "S2"].idxmin() for f in FAMS if f != "HW"}
    BEST["HW"] = "HW | none"

    C = combine(MAIN.values(), "main") | combine(BEST.values(), "best")
    C["main mean-TFM"] = np.log(F[[v for f, v in MAIN.items() if f != "F4"]]).mean(axis=1)
    C["E65 C1"] = np.log(F[["F0 | A2", "F2 | A2", "HW | none", "F3 | A2", "F4 | A2"]]).mean(axis=1)  # reproduction only
    G = pd.concat([F, np.exp(pd.DataFrame(C))], axis=1).rename_axis(columns="name")
    L = G.stack().rename("forecast").reset_index()
    L["actual"] = A[pd.MultiIndex.from_frame(L[KEY])].to_numpy()

    T = e65.metrics(L)
    for k, (n, r) in KNOWN.items():
        assert abs(T.normal[k] - n) <= .015 and abs(T.rebound[k] - r) <= .015, (k, T.loc[k, ["normal", "rebound"]].tolist())

    tm = e65.tm_losses(L)
    rng = np.random.default_rng(73)
    idx = {p: e64.stationary_idx(len(tm.loc[REF, p]), 6, 5000, rng) for p in ("normal", "rebound")}

    # members: scores, rebound bias, error correlation with the main model (target-month mean signed % error, as E64)
    err = L.assign(e=(L.forecast / L.actual - 1) * 100).groupby(["period", "target", "name"]).e.mean().unstack()
    M = T.loc[F.columns].copy()
    M.insert(0, "family", [n.split(" |")[0] for n in M.index])
    M.insert(1, "input", [n.split("| ")[1] for n in M.index])
    for p in ("normal", "rebound"):
        M[f"corr {p}"] = err.loc[p][F.columns].corr()[REF]
    M["main_member"], M["best_member"] = M.index.isin(MAIN.values()), M.index.isin(BEST.values())
    pair = {}
    for tag, mem in (("main", list(MAIN.values())), ("best", list(BEST.values()))):
        for p in ("normal", "rebound"):
            c = err.loc[p][mem].corr().to_numpy()
            pair[f"{tag} {p}"] = c[np.triu_indices(len(mem), 1)].mean()

    E = T.loc[list(C)].copy()
    for ref in (REF, REF2):
        for c in E.index:
            r = e65.compare(tm, idx, ref, c)
            for p in ("normal", "rebound", "S2"):
                E.loc[c, f"vs {ref} {p}"], E.loc[c, f"vs {ref} {p} lo"], E.loc[c, f"vs {ref} {p} hi"] = r[p], r[f"{p} lo"], r[f"{p} hi"]
    for p in ("normal", "rebound", "S2"):
        E[f"verdict {p}"] = [e65.verdict(lo, hi) for lo, hi in zip(E[f"vs {REF} {p} lo"], E[f"vs {REF} {p} hi"])]

    M.round(4).to_csv(OUT / "e73_members.csv")
    E.round(4).to_csv(OUT / "e73_ensemble.csv")
    pd.set_option("display.width", 250)
    print(M.round(2).to_string())
    print("mean pairwise error correlation:", {k: round(v, 2) for k, v in pair.items()})
    cols = ["normal", "rebound", "S2", "worst", "rebound_bias"] + [f"vs {REF} {p}{s}" for p in ("normal", "rebound", "S2") for s in ("", " lo", " hi")]
    print(E[cols].round(2).to_string())
    print(E[[f"verdict {p}" for p in ("normal", "rebound", "S2")] + [f"vs {REF2} S2", f"vs {REF2} S2 lo", f"vs {REF2} S2 hi"]].round(2).to_string())
