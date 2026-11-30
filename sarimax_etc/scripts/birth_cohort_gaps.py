"""E27. Compare first and second birth gaps with the intermediate marriage cohorts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))
from kosis_check import RAW, REP, annual_item, women

GROUPS = [(1981, 1985), (1986, 1989), (1990, 1993), (1994, 1996), (1997, 2000)]
AGES = range(22, 40)
YEARS = range(2015, 2026)


def main():
    paths = sorted(RAW.glob("kosis_api_*/birth_order_single_age.csv"))
    if not paths:
        raise SystemExit("Run fetch_kosis.py birth_order_single_age first.")
    raw = pd.read_csv(paths[-1], dtype=str)
    raw = raw[raw.C1_NM.eq("계") & raw.PRD_DE.astype(int).isin(YEARS)].copy()
    raw["DT"] = pd.to_numeric(raw.DT, errors="coerce")
    raw["PRD_DE"] = raw.PRD_DE.astype(int)
    pop = women()
    births = annual_item("출생아수__*", "출생아수(명)")
    # Match E8's population split within each five-year band.
    def exposure(year, age):
        lower = age // 5 * 5
        sizes = births.loc[[year - a for a in range(lower, lower + 5)]]
        return pop.loc[year, f"{lower} - {lower + 4}세"] * births.loc[year - age] / sizes.sum()

    weights = pd.DataFrame({a: [exposure(y, a) for y in YEARS] for a in AGES}, index=YEARS)
    records = []
    yearly = []
    for order, label in [("first", "1아"), ("second", "2아")]:
        data = raw[raw.C3_NM.eq(label)].pivot(index="PRD_DE", columns="C2_NM", values="DT")
        for a in range(20, 40, 5):
            assert data[[f"{i}세" for i in range(a, a+5)]].sum(axis=1, min_count=5).eq(data[f"{a} - {a+4}세"]).all()
        counts = data[[f"{a}세" for a in AGES]].copy()
        counts.columns = AGES
        rates = counts / weights
        fit = rates.loc[2015:2019]
        slope, intercept = np.polyfit(fit.index - 2019, np.log(fit), 1)
        for baseline in ["trend", "hold"]:
            for year in range(2020, 2026):
                expected = rates.loc[2019] if baseline == "hold" else np.exp(intercept + (year - 2019) * slope)
                gap = counts.loc[year] - expected * weights.loc[year]
                for lo, hi in GROUPS:
                    ages = [a for a in AGES if lo <= year-a <= hi]
                    yearly.append((baseline, order, lo, hi, year, len(ages), gap.loc[ages].sum()))
    annual = pd.DataFrame(yearly, columns=["baseline","order","start","end","year","observed_ages","gap"])
    for (baseline, order, lo, hi), group in annual.groupby(["baseline","order","start","end"]):
        size = sum(exposure(2022, 2022-c) for c in range(lo, hi+1))
        early = group.loc[group.year <= 2022, "gap"].sum()
        late = group.loc[group.year >= 2023, "gap"].sum()
        records.append((baseline, order, lo, hi, early, late, 1000*early/size, 1000*late/size, 1000*(early+late)/size))
    result = pd.DataFrame(records, columns=["baseline","order","start","end","early_count","late_count","early_per_1000","late_per_1000","net_per_1000"])
    annual.to_csv(REP / "birth_cohort_gaps_annual.csv", index=False)
    result.to_csv(REP / "birth_cohort_gaps.csv", index=False)
    print(result.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
