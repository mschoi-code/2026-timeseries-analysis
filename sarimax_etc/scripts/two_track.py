"""E24: reproduce a teammate's two-track analysis and stress it. Report only; rules in notes/decisions.md.

Track A: annual log decomposition births = pop x marriage rate x composition x first-birth conversion x order multiplier.
Track B: d=1 SARIMA + log effective newlyweds (divorce- and remarriage-adjusted 9~32 stock), E10 and E22 evaluations.

Run from births/: python -I scripts/two_track.py   (BIRTHS_WORKERS sets the process count, default 6)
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
from decompose_rebound import by_order  # noqa: E402

WORKERS = int(os.environ.get("BIRTHS_WORKERS", 6))
DESIGNS = {"deck (no lag)": 0, "real-time (2-month lag)": 2}
NEW = R.RAW / "kosis_api_20261113"
ASFR_2014 = {"20 - 24세": 13, "25 - 29세": 62, "30 - 34세": 114, "35 - 39세": 44, "40 - 44세": 5, "45 - 49세": 0}
MARR = R.m.marr  # team file, 1981-01 ~ 2026-07
ANNUAL_MARR = MARR[:"2025"].groupby(MARR[:"2025"].index.year).sum()


def divorce_rates():
    """r_j(Y) = divorces in year Y after j full years together / marriages in year Y-j (wife basis, all ages)."""
    d = pd.read_csv(NEW / "divorces_by_age_duration.csv", dtype=str)
    d = d[(d.ITM_ID == "T2") & (d.C1 == "000")]
    W = d.pivot(index="PRD_DE", columns="C2", values="DT").astype(float)
    W.index = W.index.astype(int)
    return pd.DataFrame({j: W[f"1{j}"] / ANNUAL_MARR.reindex(W.index - j).values for j in range(10)}, index=W.index)


def age_shares(fname):
    d = pd.read_csv(NEW / fname, dtype=str)
    d = d[(d.ITM_ID == "T2") & (d.C1 == "00")]
    W = d.pivot(index="PRD_DE", columns="C2_NM", values="DT").astype(float)
    W.index = W.index.astype(int)
    known = W.drop(columns=["계"] + [c for c in W.columns if "미상" in c])
    assert set(ASFR_2014) <= set(known.columns), known.columns
    return known.div(known.sum(axis=1), axis=0)


RATES = divorce_rates()
first, re_ = age_shares("first_marriages_by_age.csv"), age_shares("remarriages_by_age.csv")
asfr = pd.Series(ASFR_2014)
PHI = (re_[asfr.index] @ asfr) / (first[asfr.index] @ asfr)
_k = pd.read_csv(R.RAW / "team_drive_20261112/혼인종류별_혼인_전국_연간.csv", index_col=0)
W_FIRST = _k["남편총계_아내초혼"] / _k["남편총계_아내총계"]
LAST_YEAR = int(RATES.index.max())


def cum_divorced(r, ks):
    """Share divorced k months after marriage: full duration years stacked, linear within the current year."""
    r = np.asarray(r, float)
    j = ks // 12
    before = np.concatenate([[0.0], np.cumsum(r)])
    return before[j] + r[j] * (ks - 12 * j) / 12


def pub(t):
    """Latest year whose annual tables are out by month t (released around March of the next year)."""
    return min(t.year - 1 if t.month >= 3 else t.year - 2, LAST_YEAR)


def cohort_factor(years, phi):
    w = W_FIRST.loc[years].values
    p = PHI.loc[years].values if phi == "age" else float(phi)
    return w + p * (1 - w)


def stock(marr, idx, kernel, a_fn):
    """sum_k kernel[k] * marr[t-k] * a_fn(t, ks)[k] for each t in idx."""
    ks = np.flatnonzero(kernel)
    kv = kernel[ks]
    full = marr.reindex(pd.date_range(marr.index[0], max(marr.index[-1], idx[-1]), freq="MS"))
    arr = full.values
    pos = full.index.get_indexer(idx)
    out = np.full(len(idx), np.nan)
    for i, (t, p) in enumerate(zip(idx, pos)):
        if p - ks.max() < 0 or p < 0:
            continue
        out[i] = np.sum(kv * arr[p - ks] * a_fn(t, ks))
    return pd.Series(out, index=idx)


def kernel(lo, hi):
    k = np.zeros(120)
    k[lo:hi + 1] = 1.0
    return k


def duration_kernel():
    """2015~2019 national births by marriage duration (<1y ~ 9y), each year's share spread over its 12 months."""
    d = pd.read_csv(R.RAW / "kosis_api_20261110/births_by_marriage_duration.csv", dtype=str)
    d = d[(d.C1 == "00") & (d.C2_NM == "계")]
    W = d.pivot(index="PRD_DE", columns="C3_NM", values="DT").astype(float).loc[[str(y) for y in range(2015, 2020)]]
    sh = W[["1년미만"] + [f"{j}년" for j in range(1, 10)]].mean()
    sh = sh / sh.sum()
    return np.repeat(sh.values / 12, 12) * 24  # sum 24, same scale as the 9~32 window


K932 = kernel(9, 32)


# ---------------- Track A ----------------
def track_a_a_fn(phi, div):
    def a(t, ks):
        out = np.ones(len(ks))
        if div:
            out *= 1 - cum_divorced(RATES.loc[t.year], ks)
        if phi != 1.0:
            out *= cohort_factor([(t - R.mo(int(k))).year for k in ks], phi)
        return out
    return a


def women_25_39():
    p = pd.read_csv(R.RAW / "성_및_연령별_추계인구_1세별_5세별_전국.csv", header=None, dtype=str)
    years = p.iloc[2, 1:].astype(int).values
    P = p.iloc[3:].set_index(0)
    return sum(pd.Series(P.loc[g].astype(float).values, index=years) for g in ("25 - 29세", "30 - 34세", "35 - 39세"))


POP = women_25_39()
ORD = by_order()
BIRTHS, FIRST = ORD.sum(axis=1), ORD["1st"]
AYEARS = (2015, 2023, 2025)
MONTHS = pd.date_range("2015-01-01", "2025-12-01", freq="MS")
MONTHS = MONTHS[MONTHS.year.isin(AYEARS)]


def decompose(kern, phi, div):
    plain = stock(MARR, MONTHS, kern, lambda t, ks: np.ones(len(ks)))
    eff = stock(MARR, MONTHS, kern, track_a_a_fn(phi, div))
    N, E = plain.groupby(plain.index.year).mean(), eff.groupby(eff.index.year).mean()  # annual mean of the monthly stock
    f = pd.DataFrame({"population": POP.loc[list(AYEARS)], "marriage_rate": N / POP.loc[list(AYEARS)], "composition": E / N,
                      "first_birth_conversion": FIRST.loc[list(AYEARS)] / E, "order_multiplier": BIRTHS.loc[list(AYEARS)] / FIRST.loc[list(AYEARS)]})
    rows = []
    for a, b in ((2015, 2023), (2023, 2025)):
        t = 100 * np.log(f.loc[b] / f.loc[a])
        births = 100 * np.log(BIRTHS[b] / BIRTHS[a])
        assert abs(t.sum() - births) < 1e-9
        rows.append(dict(period=f"{a}->{b}", births=births, **t, composition_share_pct=t.composition / births * 100))
    return rows


def track_a():
    out = []
    for phi in ("age", 1.0, 0.0):
        for div in (True, False):
            out += [dict(table="sensitivity", kernel="9~32", phi=phi, divorce=div, **r) for r in decompose(K932, phi, div)]
    for name, kern in (("0~32", kernel(0, 32)), ("12~35", kernel(12, 35)), ("duration-weighted 2015~19", duration_kernel())):
        out += [dict(table="kernel", kernel=name, phi="age", divorce=True, **r) for r in decompose(kern, "age", True)]
    return pd.DataFrame(out)


# ---------------- Track B ----------------
S1990 = 1 - cum_divorced(RATES.loc[1990], np.arange(120))


def _div_ratio(t):
    ks = np.arange(9, 33)
    P = pub(t)
    plain = stock(MARR, pd.DatetimeIndex([t]), K932, lambda t_, k: np.ones(len(k))).iloc[0]
    eff = stock(MARR, pd.DatetimeIndex([t]), K932, lambda t_, k: 1 - cum_divorced(RATES.loc[P], k)).iloc[0]
    return eff / plain


# placebo (ii): the divorce stock/plain ratio, straight line from its 2005-01 value to its 2026-07 value (knows the endpoint)
_T0, _T1 = pd.Timestamp("2005-01-01"), pd.Timestamp("2026-07-01")
_R0, _R1 = _div_ratio(_T0), _div_ratio(_T1)
_span = (_T1.year - _T0.year) * 12 + _T1.month - _T0.month


def linear_ratio(t):
    return _R0 + (_R1 - _R0) * ((t.year - _T0.year) * 12 + t.month - _T0.month) / _span


def track_b_a_fn(adj, known_to):
    def a(t, ks):
        tau = min(t, known_to)
        P = pub(tau)
        out = np.ones(len(ks))
        if adj in ("div", "both"):
            out *= 1 - cum_divorced(RATES.loc[P], ks)
        if adj in ("rem", "both"):
            out *= cohort_factor([min((t - R.mo(int(k))).year, P) for k in ks], "age")
        if adj == "frozen":
            out *= S1990[ks]
        if adj == "linear":
            out *= linear_ratio(t)
        return out
    return a


base_frames = R.frames


def frames(model, o, months=12):
    ex, known_to = base_frames(model, o, months)
    if model.get("adj"):
        marr = R.extend_marr(known_to, ex.index[-1])
        ex["marr"] = np.log(stock(marr, ex.index, K932, track_b_a_fn(model["adj"], known_to)) * 12 / 24)
        assert ex.notna().all().all(), (model["name"], o)
    return ex, known_to


R.frames = frames  # realtime.path looks frames up at call time; forked workers inherit the patch

ROWS = {"original": None, "divorce": "div", "remarriage": "rem", "both": "both",
        "placebo frozen 1990": "frozen", "placebo linear ratio": "linear"}
ORIG = "d=1 | newlywed 9~32 | no weekdays"


def models():
    return [dict(name=ORIG if a is None else f"d=1 | 9~32 {lab}", spec=R.D1, calendar=False, kind="win", lo=9, hi=32, adj=a)
            for lab, a in ROWS.items()]


def self_check():
    idx = pd.date_range("2005-01-01", "2026-07-01", freq="MS")
    a = np.log(stock(MARR, idx, K932, lambda t, ks: np.ones(len(ks))) * 12 / 24)
    assert (a - R.window(9, 32, MARR).reindex(idx)).abs().max() < 1e-12, "stock != realtime.window"
    c = cum_divorced(RATES.loc[2025], np.array([9, 20, 32])) * 100
    print("2025 divorce rates by duration year (%):", (RATES.loc[2025, :2] * 100).round(2).tolist(), "| cumulative at 9/20/32 months:", c.round(2).tolist())


def tests(B):
    out = []
    for design in DESIGNS:
        for period, h in (("official normal", 1), ("rebound 2023-12", 12)):  # normal origins are a year apart: no overlap
            P = B[(B.design == design) & (B.period == period)]
            for name in P.name.unique():
                if name == ORIG:
                    continue
                for metric in ("mape", "ape12"):
                    piv = P.pivot_table(index="o", columns="name", values=metric)
                    a, b = piv[name], piv[ORIG]
                    out.append(dict(design=design, period=period, name=name, metric=metric, wins=int((a < b).sum()), n=len(a), **R.dm(a, b, h=h)))
    return pd.DataFrame(out)


def extended():
    import extend_rebound as E  # swaps realtime's series to the API file through 2026-08 on import
    rows = []
    for design, lag in DESIGNS.items():
        R.PUB_LAG = lag
        with ProcessPoolExecutor(WORKERS) as ex:
            rows += [r | {"design": design} for part in ex.map(E.run, models()) for r in part]
        rows += [r | {"design": design} for r in E.naive()]
    X = pd.DataFrame(rows)
    X.to_csv(R.REP / "36_extended_by_origin_h.csv", index=False)
    per_o = X[X.o.isin(E.FULL)].groupby(["design", "name", "scheme", "o"], sort=False).ape.mean().reset_index()
    S = per_o.groupby(["design", "name", "scheme"], sort=False).ape.agg(["mean", "count"]).reset_index()
    ref = pd.read_csv(R.REP / "34_extended_summary.csv").set_index(["design", "name", "scheme"])["mean"]
    mine = S[S.name == ORIG].set_index(["design", "name", "scheme"])["mean"]
    assert (mine - ref.loc[mine.index]).abs().max() < 0.01, "E22 not reproduced"
    S.to_csv(R.REP / "36_extended_summary.csv", index=False)
    po = per_o[per_o.scheme == "frozen"]
    T = []
    for design in DESIGNS:
        piv = po[po.design == design].pivot_table(index="o", columns="name", values="ape")
        for name in piv.columns.drop(ORIG):
            T.append(dict(design=design, name=name, wins=int((piv[name] < piv[ORIG]).sum()), n=len(piv), **R.dm(piv[name], piv[ORIG], h=12)))
    T = pd.DataFrame(T)
    T.to_csv(R.REP / "36_extended_tests.csv", index=False)
    return S, T


def main():
    pd.set_option("display.width", 230)
    self_check()
    inputs = pd.DataFrame({"w_first": W_FIRST, "phi": PHI, **{f"r{j}_pct": RATES[j] * 100 for j in range(3)}}).loc[1990:]
    inputs.to_csv(R.REP / "36_inputs.csv")
    print("\nphi and w by year\n", inputs.loc[[2005, 2010, 2015, 2020, 2023, 2024, 2025]].round(3).to_string())

    A = track_a()
    A.to_csv(R.REP / "36_track_a.csv", index=False)
    print("\nTrack A (100 x dlog)\n", A.round(2).to_string(index=False))

    parts = []
    for design, lag in DESIGNS.items():
        R.PUB_LAG = lag
        with ProcessPoolExecutor(WORKERS) as ex:
            parts += [r.assign(design=design) for r, _ in ex.map(R.evaluate, models())]
    B = pd.concat(parts, ignore_index=True)
    B.to_csv(R.REP / "36_track_b_by_origin.csv", index=False)
    S = B.groupby(["design", "name", "period"], sort=False)[["mape", "rmse", "mase", "bias", "ape12"]].mean().reset_index()
    S.to_csv(R.REP / "36_track_b_summary.csv", index=False)
    e10 = pd.read_csv(R.REP / "22_first_analysis_summary.csv").set_index(["design", "name", "period"]).mape
    mine = S[S.name == ORIG].set_index(["design", "name", "period"]).mape
    assert (mine - e10.loc[mine.index]).abs().max() < 0.01, "E10 not reproduced"
    keep = S[S.period.isin(["official normal", "rebound 2023-12"])]
    print("\nTrack B MAPE %\n", keep.pivot_table(index="name", columns=["design", "period"], values="mape", sort=False).round(3).to_string())
    T = tests(B)
    T.to_csv(R.REP / "36_track_b_tests.csv", index=False)
    print("\nwins vs original and DM (negative diff = better than original)\n", T.round(3).to_string(index=False))

    XS, XT = extended()
    print("\nE22 extended rebound, 21 full origins, MAPE %\n", XS.pivot_table(index="name", columns=["design", "scheme"], values="mean", sort=False).round(3).to_string())
    print("\nextended, frozen: wins vs original and DM\n", XT.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
