"""E31. COVID-era divorce changes and births: one table per declared path (P0-P6), report only.

Run from sarimax_etc/: python -I scripts/divorce_paths.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REP = ROOT / "reports"
YEARS = range(2013, 2026)
BASE = range(2015, 2020)
PERIODS = {"base 2015-19": BASE, "covid 2020-22": range(2020, 2023), "after 2023-25": range(2023, 2026)}


def table(name):
    return pd.read_csv(sorted(RAW.glob(f"kosis_api_*/{name}.csv"))[-1], low_memory=False)


def num(s):
    return pd.to_numeric(s, errors="coerce")


def vs_base(s):
    """Value against the 2019 level and against the 2015-19 linear trend, in %."""
    fit = np.polyfit(list(BASE), s.loc[list(BASE)].values, 1)
    trend = pd.Series(np.polyval(fit, s.index), index=s.index)
    return pd.DataFrame({"value": s, "vs_2019_pct": 100 * (s / s.loc[2019] - 1),
                         "vs_trend_pct": 100 * (s / trend - 1)})


def period_means(df):
    return pd.DataFrame({p: df.loc[[y for y in ys if y in df.index]].mean() for p, ys in PERIODS.items()}).T


def main():
    out = {}
    # durations, wife side, all ages
    d = table("divorces_by_age_duration")
    d = d[(d.ITM_NM == "아내") & (d.C1_NM == "계")]
    d = d.pivot(index="PRD_DE", columns="C2_NM", values="DT").apply(num)
    d["20+"] = np.fmax(d["20년 이상"], d[["20∼24년", "25∼29년", "30년 이상"]].sum(axis=1, min_count=1))
    dur = {0: "1년 미만", 1: "1년", 2: "2년", 3: "3년", 4: "4년"}

    # P0: annual and monthly divorces
    mon = table("vital_events_monthly_by_province")
    mon = mon[(mon.C1_NM == "전국") & (mon.C2_NM == "이혼건수(건)")].assign(DT=lambda x: num(x.DT))
    mon["y"], mon["m"] = mon.PRD_DE // 100, mon.PRD_DE % 100
    annual = mon.groupby("y").DT.sum().loc[2013:2025]
    out["p0_annual"] = vs_base(annual).round(1)
    mm = mon.pivot(index="m", columns="y", values="DT")
    out["p0_monthly_2020"] = pd.DataFrame({"2019": mm[2019], "2020": mm[2020], "2021": mm[2021],
                                           "2020_vs_2019_pct": 100 * (mm[2020] / mm[2019] - 1),
                                           "2021_vs_2019_pct": 100 * (mm[2021] / mm[2019] - 1)}).round(1)

    # P1/P3: duration-k divorces per 1,000 marriages registered in t-k
    fm = table("first_marriages_by_age")
    rm = table("remarriages_by_age")
    tot = sum(x[(x.C1_NM == "전국") & (x.ITM_NM == "아내") & (x.C2_NM == "계")].set_index("PRD_DE").DT.pipe(num)
              for x in (fm, rm))
    rate = pd.DataFrame({f"k{k}": [1000 * d.loc[t, c] / tot.loc[t - k] for t in YEARS] for k, c in dur.items()},
                        index=list(YEARS))
    rate["k0_4"] = [1000 * d.loc[t, list(dur.values())].sum() / tot.loc[[t - k for k in dur]].sum() for t in YEARS]
    counts = d.loc[list(YEARS), list(dur.values())].sum(axis=1)
    out["p1_p3_rates"] = rate.assign(count_0_4=counts).round(2)
    out["p1_p3_periods"] = period_means(out["p1_p3_rates"]).round(2)

    # P2: minor children
    c = table("divorces_by_minor_children")
    c = c[c.C1_NM == "전국"].pivot(index="PRD_DE", columns="ITM_NM", values="DT").apply(num)
    c["with_child"] = c[["1명", "2명", "3명이상"]].sum(axis=1)
    p2 = pd.concat({"no_child": vs_base(c.loc[list(YEARS), "미성년자녀-없음"]),
                    "with_child": vs_base(c.loc[list(YEARS), "with_child"])}, axis=1)
    p2[("share", "no_child_pct")] = 100 * c["미성년자녀-없음"] / c["이혼건수-계"]
    out["p2_children"] = p2.round(1)

    # P4: consensual vs judicial
    ty = table("divorces_by_type")
    ty = ty[ty.C1_NM == "전국"].pivot(index="PRD_DE", columns="ITM_NM", values="DT").apply(num)
    out["p4_type"] = pd.concat({k: vs_base(ty.loc[list(YEARS), k]) for k in ("협의이혼", "재판이혼")}, axis=1).round(1)

    # P5: remarriage after divorce, wives
    ra = table("remarriages_after_divorce")
    ra = ra[(ra.C1_NM == "전국") & (ra.ITM_NM == "아내")].pivot(index="PRD_DE", columns="C2_NM", values="DT").apply(num)
    under40 = ra[["20 - 24세", "25 - 29세", "30 - 34세", "35 - 39세"]].sum(axis=1)
    out["p5_remarriage"] = pd.concat({"all": vs_base(ra.loc[list(YEARS), "계"]),
                                      "wife_under40": vs_base(under40.loc[list(YEARS)])}, axis=1).round(1)

    # P6: early vs 20+ year marriages
    out["p6_duration"] = pd.concat({"dur_0_4": vs_base(counts), "dur_20plus": vs_base(d.loc[list(YEARS), "20+"]),
                                    "all": vs_base(d.loc[list(YEARS), "계"])}, axis=1).round(1)

    assert all(not v.loc[2019:2025].isna().any().any() for k, v in out.items() if "monthly" not in k and "periods" not in k)
    assert abs(annual.loc[2019] - d.loc[2019, "계"]) / annual.loc[2019] < 0.01  # monthly sum matches the annual table
    pd.set_option("display.width", 220)
    for k, v in out.items():
        v.to_csv(REP / f"divorce_paths_{k}.csv", encoding="utf-8")
        print(f"\n== {k}\n{v.to_string()}")


if __name__ == "__main__":
    main()
