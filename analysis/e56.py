"""E56: census-cadence births composition model (women x married share x marital fertility + non-marital births).

Design in sarimax_etc/notes/decisions.md. Run from the repo root: python -I analysis/e56.py
Census tables are fetched once from the KOSIS API (national rows only) and cached under sarimax_etc/data/raw/.
"""
from itertools import combinations
from math import factorial
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
RAW = ROOT / "sarimax_etc/data/raw"
sys.path.append(str(ROOT / "sarimax_etc/scripts"))  # python -I leaves script folders off sys.path

CENSUS = {2005: "DT_1IN0508", 2010: "DT_1IN1005", 2015: "DT_1PM1503", 2020: "DT_1PM2002", 2025: "DT_1PM2502"}
CACHE = RAW / "kosis_api_20261204"
AGES = ["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49"]
ORIGINS = (2010, 2015, 2020)
PATHS = {"hold": 0.0, "trend": 1.0}  # weight on the previous 5-year log change, per year / 5


def band(name):
    """'15~19세' / '15 - 19세' -> '15-19'; anything else (single ages, totals) -> None."""
    m = re.fullmatch(r"(\d+)\s*[~-]\s*(\d+)세", str(name).strip())
    return f"{m[1]}-{m[2]}" if m and int(m[2]) - int(m[1]) == 4 else None


def fetch_census(year, tbl):
    """National women by 5-year age: total and married (배우자 있음). Cached as CSV."""
    path = CACHE / f"census_marital_{year}.csv"
    if not path.exists():
        from fetch_kosis import call  # needs the API key; only when the cache is missing
        meta = call("statisticsData.do", dict(method="getMeta", type="ITM", orgId="101", tblId=tbl), f"{tbl} meta")
        classes = list(dict.fromkeys(r["OBJ_ID"] for r in meta if r["OBJ_ID"] != "ITEM"))
        region = classes[0]
        assert any(r["OBJ_ID"] == region and r["ITM_ID"] == "00" and r["ITM_NM"] == "전국" for r in meta), tbl
        params = dict(method="getList", orgId="101", tblId=tbl, itmId="ALL", prdSe="F",  # census tables are '5년' (F)
                      startPrdDe=str(year), endPrdDe=str(year))
        params |= {f"objL{k + 1}": ("00" if c == region else "ALL") for k, c in enumerate(classes)}
        rows = call("Param/statisticsParameterData.do", params, f"{tbl} {year}")
        if isinstance(rows, dict):
            raise SystemExit(f"{tbl}: {rows.get('err')} {rows.get('errMsg')}")
        CACHE.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    d = pd.read_csv(path, dtype=str)
    names = d.filter(regex=r"^C\d_NM$").fillna("")
    female = names.eq("여자").any(axis=1) | d.ITM_NM.str.startswith("여자")
    age = names.apply(lambda r: next((b for b in map(band, r) if b), None), axis=1)
    status = np.select([d.ITM_NM.str.contains("배우자"), d.ITM_NM.str.contains("계")], ["married", "total"], "")
    keep = female & age.isin(AGES) & (status != "")
    # tables split sex either as a class or inside the item name; keep only the female split
    if names.eq("여자").any(axis=None):
        keep &= ~d.ITM_NM.str.startswith(("남자", "여자"))
    t = pd.DataFrame(dict(age=age[keep], status=status[keep], n=pd.to_numeric(d.DT[keep]))).pivot_table("n", "age", "status", aggfunc="sum")
    assert t.shape == (7, 2) and (t["married"] < t["total"]).all(), f"{year}: unexpected census layout\n{t}"
    return t.reindex(AGES).assign(year=year)


def load():
    C = pd.concat([fetch_census(y, t) for y, t in CENSUS.items()])
    m = C.reset_index().pivot(index="year", columns="age", values="married") / C.reset_index().pivot(index="year", columns="age", values="total")

    b = pd.read_csv(RAW / "kosis_api_20261130/birth_order_single_age.csv", low_memory=False)
    b = b[(b.C1_NM == "계") & (b.C3_NM == "총계")].assign(age=lambda x: x.C2_NM.map(band), year=lambda x: x.PRD_DE.astype(int))
    B = b[b.age.isin(AGES)].pivot(index="year", columns="age", values="DT").astype(float)[AGES]

    s = pd.read_csv(RAW / "kosis_api_20261110/births_by_legal_marital_status.csv", low_memory=False)
    s = s[s.C1_NM == "전국"].pivot(index="PRD_DE", columns="ITM_NM", values="DT").astype(float)
    nonmar = (s["혼인외의 자"] / s["총계"]).rename(int)

    p = pd.read_csv(ROOT / "data/성_및_연령별_추계인구_1세별_5세별_전국.csv", header=[0, 1, 2])
    p = p.set_index(p.columns[0])
    p.index = p.index.map(band)
    W = p.loc[AGES].T.reset_index(drop=True).set_axis([int(c[2]) for c in p.columns]).astype(float)
    W.columns = AGES
    return m, B, nonmar, W


def components(m, B, nonmar, W, year):
    """Per-age factors at a census year: women, married share, marital fertility, non-marital births per woman."""
    Bm, Bn = B.loc[year] * (1 - nonmar[year]), B.loc[year] * nonmar[year]  # non-marital births spread like all births
    return dict(W=W.loc[year], m=m.loc[year], f=Bm / (W.loc[year] * m.loc[year]), g=Bn / W.loc[year])


def births(c):
    return float((c["W"] * (c["m"] * c["f"] + c["g"])).sum())


def shapley(c0, c1):
    """Exact Shapley split of births(c1) - births(c0) over the four factors (averages every order)."""
    keys, n = list(c0), len(c0)
    v = lambda S: births({k: (c1 if k in S else c0)[k] for k in keys})
    out = {}
    for k in keys:
        rest = [x for x in keys if x != k]
        out[k] = sum(factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n) * (v(set(S) | {k}) - v(set(S)))
                     for r in range(n) for S in combinations(rest, r))
    return out


def project(c0, c_prev, W, origin, years, m_path, f_path):
    """Births for `years` from census `origin`: W from the population file, m and f held or extended on the 5-year log trend."""
    rows = []
    for t in years:
        k = (t - origin) / 5
        m = (c0["m"] * (c0["m"] / c_prev["m"]) ** (PATHS[m_path] * k)).clip(upper=1)
        f = c0["f"] * (c0["f"] / c_prev["f"]) ** (PATHS[f_path] * k)
        rows.append(dict(year=t, births=births(dict(W=W.loc[t], m=m, f=f, g=c0["g"]))))
    return pd.DataFrame(rows)


def main():
    m, B, nonmar, W = load()
    comp = {y: components(m, B, nonmar, W, y) for y in CENSUS}
    for y, c in comp.items():  # the identity must give back observed 15-49 births
        assert abs(births(c) / B.loc[y].sum() - 1) < 1e-9, y

    share = m.round(4).assign(nonmarital=nonmar.reindex(m.index).round(4))
    share.to_csv(OUT / "e56_married_share.csv")

    dec = []
    for y0, y1 in [(2005, 2010), (2010, 2015), (2015, 2020), (2020, 2025)]:
        tot = shapley(comp[y0], comp[y1])
        dec.append(dict(span=f"{y0}->{y1}", age="all", births0=births(comp[y0]), births1=births(comp[y1]), **tot))
        for a in AGES:  # same split within each age band
            pick = lambda c: {k: v[[a]] for k, v in c.items()}
            dec.append(dict(span=f"{y0}->{y1}", age=a, births0=births(pick(comp[y0])), births1=births(pick(comp[y1])),
                            **shapley(pick(comp[y0]), pick(comp[y1]))))
    D = pd.DataFrame(dec)
    assert np.allclose(D[["W", "m", "f", "g"]].sum(axis=1), D.births1 - D.births0)
    D.to_csv(OUT / "e56_decomposition.csv", index=False)

    bt = []
    for o in ORIGINS:
        years = range(o + 1, o + 6)
        actual = B.loc[list(years)].sum(axis=1)
        for mp in PATHS:
            for fp in PATHS:
                P = project(comp[o], comp[o - 5], W, o, years, mp, fp)
                bt.append(P.assign(origin=o, path=f"m {mp} / f {fp}", actual=actual.values))
        bt.append(pd.DataFrame(dict(year=list(years), births=B.loc[o].sum(), origin=o, path="births hold", actual=actual.values)))
    BT = pd.concat(bt)
    BT["ape"] = (BT.births / BT.actual - 1).abs() * 100
    bts = BT.groupby(["origin", "path"]).ape.mean().unstack(0).round(2)
    bts["beats_hold"] = (bts[list(ORIGINS)] < bts.loc["births hold", list(ORIGINS)]).sum(axis=1)
    BT.to_csv(OUT / "e56_backtest.csv", index=False)
    bts.to_csv(OUT / "e56_backtest_summary.csv")

    sc = pd.concat([project(comp[2025], comp[2020], W, 2025, range(2026, 2032), mp, fp).assign(path=f"m {mp} / f {fp}")
                    for mp in PATHS for fp in PATHS])
    sc.to_csv(OUT / "e56_scenarios.csv", index=False)
    e36 = pd.read_csv(OUT / "e35_e36_width.csv").melt(["order", "window", "year"], ["high", "hold", "low"])
    rng = pd.DataFrame(dict(e56_min=sc.groupby("year").births.min(), e56_max=sc.groupby("year").births.max(),
                            e51_min=e36.groupby("year").value.min(), e51_max=e36.groupby("year").value.max())).dropna()
    rng["overlap"] = (rng.e56_min <= rng.e51_max) & (rng.e51_min <= rng.e56_max)
    rng.to_csv(OUT / "e56_vs_e51.csv")

    pd.set_option("display.width", 200)
    print("married share (women)\n", share, "\n")
    print("decomposition (births change, by factor)\n", D[D.age == "all"].round(0).to_string(index=False), "\n")
    print(D[D.span == "2020->2025"].round(0).to_string(index=False), "\n")
    print("backtest 5-year MAPE %\n", bts, "\n")
    print("2026-2031 scenarios\n", sc.pivot(index="year", columns="path", values="births").round(0), "\n")
    print("range vs E51 (E36 outlook, 12 cells)\n", rng.round(0))


if __name__ == "__main__":
    main()
