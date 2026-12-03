"""E20: step from the teammates' regression + AR(2) errors to the main SARIMAX one change at a time, plus VAR-like short
marriage windows; E21: divorces as an extra regressor and remarriage shares. Report only; rules in notes/decisions.md.

Run from births/: python -I scripts/ladder.py   (BIRTHS_WORKERS sets the process count, default 6)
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
NONE_S = (0, 0, 0, 12)
STEPS = {  # name: (spec, deterministic columns)
    # constant as an exog column: trend="c" next to a trend column gave AR estimates near -1 and a 26% normal MAPE
    "S0 (2,0,0) + trend + month dummies": (dict(order=(2, 0, 0), seasonal_order=NONE_S, trend=None), "trend+months"),
    "S1 (2,1,0) + month dummies": (dict(order=(2, 1, 0), seasonal_order=NONE_S, trend=None), "months"),
    "S2 (2,0,0)(0,1,0)12 + c": (dict(order=(2, 0, 0), seasonal_order=(0, 1, 0, 12), trend="c"), None),
    "S3 (2,1,0)(0,1,0)12": (dict(order=(2, 1, 0), seasonal_order=(0, 1, 0, 12), trend=None), None),
    "S4 (2,1,0)(0,1,1)12": (dict(order=(2, 1, 0), seasonal_order=(0, 1, 1, 12), trend=None), None),
    "S5 (0,1,1)(0,1,1)12 = E10 d=1": (R.D1, None),
}
assert R.D1["trend"] is None
DIV = vital("이혼건수(건)")
base_frames = R.frames


def extend(src, known_to, end):
    """Values published by known_to, then the same month a year earlier (as realtime.extend_marr)."""
    out = src[:known_to].copy()
    for t in pd.date_range(known_to + R.mo(1), end, freq="MS"):
        out[t] = out[t - R.mo(12)]
    return out


def frames(model, o, months=12):
    ex, known_to = base_frames(model, o, months)
    idx = ex.index
    if model.get("det"):
        if "trend" in model["det"]:
            ex["const"] = 1.0
            ex["trend"] = (idx.year - 2005) * 12 + idx.month - 1.0
        for k in range(1, 12):  # December is the base month, as in the regression part
            ex[f"m{k}"] = (idx.month == k).astype(float)
    if model.get("short"):
        lo, hi = model["short"]
        ex["marr"] = R.window(lo, hi, R.extend_marr(known_to, idx[-1])).reindex(idx)
    if model.get("div"):
        ex["div"] = R.window(12, 23, extend(DIV, known_to, idx[-1])).reindex(idx)
    assert ex.notna().all().all(), (model["name"], o)
    return ex, known_to


R.frames = frames  # realtime.path looks frames up at call time; forked workers inherit the patch


def ladder_models():
    out = []
    for step, (spec, det) in STEPS.items():
        out.append(dict(name=f"{step} | no X", spec=spec, calendar=False, det=det))
        for lo, hi in ((12, 35), (9, 32)):
            out.append(dict(name=f"{step} | newlywed {lo}~{hi}", spec=spec, calendar=False, det=det, kind="win", lo=lo, hi=hi))
    for lo, hi in ((1, 11), (1, 24)):  # the VAR's births equation sees marriages 1..p months back
        out.append(dict(name=f"S5 | marriages {lo}~{hi} (VAR-like)", spec=R.D1, calendar=False, short=(lo, hi)))
    return out


def divorce_models():
    out = []
    for d, spec in (("d=1", R.D1), ("d=0", R.D0)):
        out.append(dict(name=f"{d} | divorces only", spec=spec, calendar=False, div=True))
        for lo, hi in ((12, 35), (9, 32)):
            out.append(dict(name=f"{d} | newlywed {lo}~{hi} + divorces", spec=spec, calendar=False, kind="win", lo=lo, hi=hi, div=True))
    return out


def frozen_coef(model):
    """Divorce coefficient of the fit frozen at 2023-12, the rebound block's first decision."""
    r, _ = R.path(None, model, pd.Timestamp("2023-12-01"))
    return dict(name=model["name"], b_div=r.params["div"], se_div=r.bse["div"], p_div=r.pvalues["div"],
                b_marr=r.params.get("marr", np.nan), p_marr=r.pvalues.get("marr", np.nan), aic=r.aic)


def summarize(B):
    g = B.groupby(["design", "name", "period"], sort=False)
    S = g[["mape", "rmse", "mase", "bias"]].mean()
    S["rmse_pooled"] = g.rmse.apply(lambda s: float(np.sqrt((s ** 2).mean())))  # every origin scores 12 months
    return S.reset_index()


def show(S, title):
    pd.set_option("display.width", 220)
    for design in DESIGNS:
        part = S[(S.design == design) & S.period.isin(["official normal", "rebound 2023-12"])]
        wide = part.pivot_table(index="name", columns="period", values=["mape", "bias", "rmse", "rmse_pooled"], sort=False)
        print(f"\n{title} | {design}\n", wide.round(2).to_string())


def remarriage():
    k = pd.read_csv(ROOT / "data/raw/team_drive_20261112/혼인종류별_혼인_전국_연간.csv", index_col=0)
    T = pd.DataFrame({"both first": k["남편초혼_아내초혼"], "husband first, wife re": k["남편초혼_아내재혼"],
                      "husband re, wife first": k["남편재혼_아내초혼"], "both re": k["남편재혼_아내재혼"]})
    assert (T.sum(axis=1) - k["남편총계_아내총계"]).abs().max() <= 0.01 * k["남편총계_아내총계"].max(), "kinds do not add up"
    T["total"] = k["남편총계_아내총계"]
    T["any remarriage %"] = (T.total - T["both first"]) / T.total * 100
    d = T.loc[2025] - T.loc[2023]
    rise = pd.DataFrame({"2023": T.loc[2023], "2025": T.loc[2025], "change": d, "share_of_rise_pct": d / d.total * 100}).drop("any remarriage %")
    return T.loc[2010:], rise


def main():
    rows, coefs = [], []
    for design, lag in DESIGNS.items():
        R.PUB_LAG = lag
        with ProcessPoolExecutor(WORKERS) as ex:
            res = list(ex.map(R.evaluate, ladder_models() + divorce_models()))
            coefs += [c | {"design": design} for c in ex.map(frozen_coef, divorce_models())]
        rows += [r.assign(design=design) for r, _ in res] + [R.naive_rows().assign(design=design)]
    B = pd.concat(rows, ignore_index=True)
    B.to_csv(R.REP / "32_ladder_by_origin.csv", index=False)
    S = summarize(B)
    div = S.name.str.contains("divorces")
    S[~div].to_csv(R.REP / "32_ladder_summary.csv", index=False)
    S[div | (S.name == "seasonal naive")].to_csv(R.REP / "33_divorce_summary.csv", index=False)
    pd.DataFrame(coefs).to_csv(R.REP / "33_divorce_coefs.csv", index=False)

    # S5 must reproduce E10 (same code path, calendar off)
    e10 = pd.read_csv(R.REP / "22_first_analysis_summary.csv")
    for mine, ref in (("S5 (0,1,1)(0,1,1)12 = E10 d=1 | no X", "d=1 | SARIMA | no weekdays"),
                      ("S5 (0,1,1)(0,1,1)12 = E10 d=1 | newlywed 9~32", "d=1 | newlywed 9~32 | no weekdays")):
        a = S[S.name == mine].set_index(["design", "period"]).mape
        b = e10[e10.name == ref].set_index(["design", "period"]).mape
        assert (a - b.loc[a.index]).abs().max() < 1e-3, f"E10 not reproduced: {mine}"

    show(S[~div], "E20 ladder: MAPE %, bias %, RMSE (mean of origins) and pooled RMSE")
    show(S[div | (S.name == "seasonal naive")], "E21 divorces")
    print("\nE21 divorce coefficient, fit frozen at 2023-12\n", pd.DataFrame(coefs).round(4).to_string())
    T, rise = remarriage()
    T.to_csv(R.REP / "33_remarriage_annual.csv")
    rise.to_csv(R.REP / "33_remarriage_rise.csv")
    print("\nE21 marriages by kind\n", T.round(1).to_string(), "\n\n2023->2025 rise\n", rise.round(1).to_string())


if __name__ == "__main__":
    main()
