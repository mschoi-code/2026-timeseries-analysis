"""E74: final selection record, increment decomposition of the 0~47 outlook, final forecast tables, 2026-09 check.

Design in sarimax_etc/notes/decisions.md (E74). Inputs stop at 2026-08; the 2026-09 actual only scores.
Run from the repo root: python -I analysis/e74.py
Writes analysis/e74_{selection,decomp,monthly,annual,sep}.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT))  # python -I leaves the script folder off sys.path
import e70  # noqa: E402  (R through 2026-08, E70 paths, population freeze, structure)
import econ_var as ev  # noqa: E402  (on sys.path through e70's imports)

R, YEARS, last = e70.R, list(e70.YEARS), e70.last
fut = e70.fut_m


def selection():
    """Evidence for the team's choice, gathered from saved outputs; empty cells = not run in that experiment."""
    s65 = pd.read_csv(OUT / "e65_summary.csv").set_index("name")
    s73 = pd.read_csv(OUT / "e73_ensemble.csv").set_index("name")
    r61 = pd.read_csv(OUT / "e61_ranking.csv").query("start == '2005-01'").set_index("name")
    bt5 = pd.read_csv(OUT / "e70_backtest.csv").query("order == 'd=1' and ahead == 5").groupby("window").ape.mean()
    h12 = pd.read_csv(OUT / "e71_by_h.csv").set_index("name")["12"]
    cov = pd.read_csv(OUT / "e71_coverage.csv").query("period == 'rebound' and scheme == 'frozen' and h == 'all'").set_index("name")
    other = s65[s65.best_in_family & (s65.family != "F0")].S2.idxmin()
    ens = s73.S2.idxmin()
    rows = [  # label, E65/E73 name, E61 name, E70 window, E71 name
        ("main d=1 0~47", "F0 | A2", "d=1 | A2", "0~47", "d=1 | 0~47"),
        ("sensitivity 0~47 + women", "F0 | A2+women", "d=1 | A2 + women", "0~47 + women", "d=1 | 0~47 + women"),
        ("reference d=1 9~32", "F0 | 9~32", "d=1 | 9~32", "9~32", "d=1 | 9~32"),
        ("SARIMA d=1", "F0 | none", "d=1 | none", None, "d=1 | none"),
        (f"best other family {other}", other, None, None, None),
        (f"best E73 ensemble {ens}", None, None, None, None),
    ]
    out = []
    for label, n65, n61, w70, n71 in rows:
        m = s73.loc[ens] if n65 is None else s65.loc[n65]
        out.append(dict(model=label, normal=m.normal, rebound=m.rebound, S2=m.S2,
                        S6=r61.S.get(n61), rank6=r61["rank"].get(n61), ape5y=bt5.get(w70),
                        reb_h12=h12.get(n71), cov80=cov.cov80.get(n71), cov95=cov.cov95.get(n71)))
    S = pd.DataFrame(out)
    assert S.loc[0, ["normal", "rebound"]].round(2).tolist() == [3.84, 5.85] and S.loc[0, "S6"].round(2) == 4.20, S.loc[0]
    return S


def window_X(g):
    """E70 run(): marriage path with yearly growth g, population frozen at 2026-08, as the 0~47 window."""
    ext = R.m.marr.copy()
    for i, t in enumerate(fut):
        ext[t] = e70.rate[e70.rate.index.month == t.month].iloc[0] * (1 + g) ** (i // 12 + 1) * e70.pop[last]
    return pd.DataFrame({"marr": R.window(0, 47, ext)}).reindex(pd.date_range(R.y.index[0], e70.end, freq="MS"))


def decomposition():
    Xs = {name: window_X(g) for name, g in e70.rates}
    frz = Xs["hold"].copy()
    frz.loc[fut, "marr"] = frz.at[last, "marr"]  # no marriage information after 2026-08
    base = R.fit(R.y, Xs["low"], R.D1)  # as E70: one fit, first path; it only sees observed months
    assert base.mle_retvals["converged"]

    def annual(X):
        r = base.apply(R.y, exog=X.loc[R.y.index])
        return np.exp(r.get_forecast(len(fut), exog=X.loc[fut]).predicted_mean).groupby(fut.year).sum()

    A = e70.ACTUAL[2025]
    F0, Fh = annual(frz), annual(Xs["hold"])
    rows = []
    for p, X in Xs.items():
        Fp = annual(X)
        for yr in YEARS:
            k = e70.structure[yr] / e70.structure[2026]
            rows.append(dict(path=p, year=yr, actual_2025=A, flow=F0[yr] - A, observed_marr=Fh[yr] - F0[yr],
                             future_marr=Fp[yr] - Fh[yr], structure=Fp[yr] * (k - 1), births=Fp[yr] * k))
    D = pd.DataFrame(rows)
    parts = D[["actual_2025", "flow", "observed_marr", "future_marr", "structure"]].sum(axis=1)
    assert np.allclose(parts, D.births, rtol=1e-9)
    ref = pd.read_csv(OUT / "e70_outlook.csv").query("order == 'd=1' and window == '0~47'")
    chk = D.merge(ref, on=["path", "year"], suffixes=("", "_e70"))
    assert len(chk) == 15 and ((chk.births / chk.births_e70 - 1).abs() < 1e-6).all(), "E70 outlook not reproduced"
    return D


def monthly():
    """E72's fits (origin 2026-10, data published by 2026-08, unpublished marriages = same month a year earlier) with intervals."""
    o = pd.Timestamp("2026-10-01")
    models = {
        "d=1 | none": dict(spec=R.D1, calendar=False),
        "d=1 | 9~32": dict(spec=R.D1, calendar=False, kind="win", lo=9, hi=32),
        "d=1 | 0~47": dict(spec=R.D1, calendar=False, kind="win", lo=0, hi=47),
        "d=1 | 0~47 + women": dict(spec=R.D1, calendar=False, kind="win", lo=0, hi=47, women="safe"),
    }
    rows = []
    for name, model in models.items():
        ex, known_to = R.frames(model | dict(name=name), o)
        assert known_to == last
        r = R.fit(R.y[:known_to], R.xo(ex), model["spec"])
        assert r.mle_retvals["converged"], name
        x = ex.loc[known_to + R.mo(1):]
        fc = r.get_forecast(len(x), exog=R.xo(x))
        c80, c95 = np.exp(fc.conf_int(alpha=0.2)), np.exp(fc.conf_int(alpha=0.05))
        rows.append(pd.DataFrame({"name": name, "target": x.index, "forecast": np.exp(fc.predicted_mean).values,
                                  "lo80": c80.iloc[:, 0].values, "hi80": c80.iloc[:, 1].values,
                                  "lo95": c95.iloc[:, 0].values, "hi95": c95.iloc[:, 1].values}))
    M = pd.concat(rows, ignore_index=True)
    old = pd.read_csv(OUT / "e72_frozen.csv", parse_dates=["target"])
    chk = old.merge(M, on=["name", "target"], suffixes=("_e72", ""))
    assert len(chk) == 24 and np.allclose(chk.forecast, chk.forecast_e72, rtol=1e-6), "E72 frozen forecast not reproduced"
    return M


def annual_table(D, M):
    main = M[M.name == "d=1 | 0~47"].set_index("target").forecast
    y26 = R.level["2026-01":"2026-08"].sum() + main["2026-09":"2026-12"].sum()
    rows = [dict(year=2026, path="all", births=y26, note="Jan-Aug actual + Sep-Dec monthly forecast")]
    B = pd.read_csv(OUT / "e70_bands.csv").query("order == 'd=1' and window == '0~47'").set_index("path")
    for r in D.itertuples():
        extra = dict(sim80_lo=B.at[r.path, "m2_p10"], sim80_hi=B.at[r.path, "m2_p90"],
                     err_lo=B.at[r.path, "m1_low"], err_hi=B.at[r.path, "m1_high"]) if r.year == 2031 else {}
        rows.append(dict(year=r.year, path=r.path, births=r.births, note="E70 outlook", **extra))
    return pd.DataFrame(rows)


def september(M):
    keep = ev.KOSIS
    ev.KOSIS = ev.RAW / "kosis_api_20261211"
    nb, nm = ev.vital("출생아수(명)"), ev.vital("혼인건수(건)")
    ev.KOSIS = keep
    sep = pd.Timestamp("2026-09-01")
    assert nb.index[-1] == sep, nb.index[-1]
    rev = {k: (s[:last] - R.m[c]).dropna() for k, s, c in (("births", nb, "births"), ("marriages", nm, "marr"))}
    a = nb[sep]
    S = M[M.target == sep].drop(columns="target").copy()
    S = pd.concat([S, pd.DataFrame([dict(name="seasonal naive", forecast=R.level[sep - R.mo(12)])])], ignore_index=True)
    S["actual"] = a
    S["err_pct"] = (S.forecast / a - 1) * 100
    S["ape"] = S.err_pct.abs()
    S["in80"] = ((S.lo80 <= a) & (a <= S.hi80)).where(S.lo80.notna())  # naive has no interval
    S["in95"] = ((S.lo95 <= a) & (a <= S.hi95)).where(S.lo95.notna())
    m = S[S.name == "d=1 | 0~47"].iloc[0]
    S["verdict"] = ""
    S.loc[S.name == "d=1 | 0~47", "verdict"] = "80% 안" if m.in80 else "80% 밖, 95% 안" if m.in95 else "95% 밖"
    for k, d in rev.items():
        S[f"revised_{k}_months"] = int((d != 0).sum())
        S[f"revised_{k}_max_abs"] = float(d.abs().max())
    return S, rev


if __name__ == "__main__":
    S = selection()
    D = decomposition()
    M = monthly()
    Y = annual_table(D, M)
    P, rev = september(M)
    for name, df in (("selection", S), ("decomp", D), ("monthly", M), ("annual", Y), ("sep", P)):
        df.to_csv(OUT / f"e74_{name}.csv", index=False)

    pd.set_option("display.width", 230)
    print("reproduced E70 outlook (d=1 0~47, 15 cells) and E72 frozen forecasts (24 cells)\n")
    print("1) selection evidence\n", S.round(2).to_string(index=False))
    k = D.assign(**{c: D[c] / 1e4 for c in ["actual_2025", "flow", "observed_marr", "future_marr", "structure", "births"]})
    print("\n2) increment over 2025 actual, 10,000s\n", k.round(2).to_string(index=False))
    sh = pd.read_csv(OUT / "e70_shares.csv").query("models.str.startswith('six')", engine="python")
    print("\n   E70 model-vs-path shares (six models)\n", sh[["year", "model_pct", "path_pct", "interaction_pct"]].round(1).to_string(index=False))
    mm = M[M.name == "d=1 | 0~47"].assign(**{c: lambda d, c=c: d[c].round(0) for c in ["forecast", "lo80", "hi80", "lo95", "hi95"]})
    print("\n3) main model monthly\n", mm.to_string(index=False))
    print("\n   annual\n", Y.round(0).to_string(index=False))
    print("\n4) 2026-09\n", P.drop(columns=[c for c in P if c.startswith("revised")]).round(2).to_string(index=False))
    for kk, d in rev.items():
        print(f"   revisions through 2026-08, {kk}: {(d != 0).sum()} months changed, max |diff| {d.abs().max():.0f}",
              d[d != 0].tail(6).to_dict() if (d != 0).any() else "")
