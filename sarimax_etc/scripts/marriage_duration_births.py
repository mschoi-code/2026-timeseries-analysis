"""E30. Early and later births after marriage per first marriage, by wife's age band.

early(t) = births at duration <1y + 1y in t / wives' first marriages in t-1, per 1,000
late(t)  = births at duration 2y + 3y in t / wives' first marriages in t-3, per 1,000
Run from sarimax_etc/: python -I scripts/marriage_duration_births.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BANDS = {"25 - 29세": "25-29", "30 - 34세": "30-34", "계": "all"}
PERIODS = {"base 2016-19": range(2016, 2020), "covid 2021-23": range(2021, 2024), "rebound 2024-25": range(2024, 2026)}


def table(name):
    return pd.read_csv(sorted(RAW.glob(f"kosis_api_*/{name}.csv"))[-1], low_memory=False)


def main():
    b = table("births_by_marriage_duration")
    b = b[(b.C1_NM == "전국") & b.C2_NM.isin(BANDS)]
    b = b.pivot(index="PRD_DE", columns=["C2_NM", "C3_NM"], values="DT").apply(pd.to_numeric)
    m = table("first_marriages_by_age")
    m = m[(m.C1_NM == "전국") & (m.ITM_NM == "아내") & m.C2_NM.isin(BANDS)]
    m = m.pivot(index="PRD_DE", columns="C2_NM", values="DT").apply(pd.to_numeric)
    years = range(2013, 2026)
    rows = []
    for k, band in BANDS.items():
        for t in years:
            early = b.loc[t, (k, "1년미만")] + b.loc[t, (k, "1년")]
            late = b.loc[t, (k, "2년")] + b.loc[t, (k, "3년")]
            rows.append((band, t, early, m.loc[t - 1, k], 1000 * early / m.loc[t - 1, k],
                         late, m.loc[t - 3, k], 1000 * late / m.loc[t - 3, k]))
    r = pd.DataFrame(rows, columns=["band", "year", "early_births", "fm_t_minus_1", "early",
                                    "late_births", "fm_t_minus_3", "late"])
    assert r.notna().all().all() and len(r) == len(BANDS) * len(years)
    r["period"] = r.year.map({y: p for p, ys in PERIODS.items() for y in ys})
    s = r.dropna(subset=["period"]).groupby(["band", "period"], sort=False)[["early", "late"]].mean().unstack("band")
    s = pd.concat([s, (s - s.loc["base 2016-19"]).drop("base 2016-19").rename(lambda p: f"{p} - base")])
    rep = ROOT / "reports"
    r.round(2).to_csv(rep / "marriage_duration_births.csv", index=False, encoding="utf-8")
    s.round(1).to_csv(rep / "marriage_duration_births_periods.csv", encoding="utf-8")
    pd.set_option("display.width", 200)
    print("period means, per 1,000 wives' first marriages")
    print(s.round(1).to_string())
    print("\nannual")
    print(r.pivot(index="year", columns="band", values=["early", "late"]).round(1).to_string())


if __name__ == "__main__":
    main()
