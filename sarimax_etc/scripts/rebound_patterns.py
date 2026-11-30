"""E26. Describe the timing and composition of the national birth rebound."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "scripts"))
from common import RAW, REP, load_monthly, plt
from kosis_check import AGES, sheet, women

BANDS = AGES[:5]
OUT = REP / "rebound_patterns"
YEARS = range(2015, 2026)


def api_table(name):
    paths = sorted(RAW.glob(f"kosis_api_*/{name}.csv"))
    if not paths:
        raise SystemExit(f"Run fetch_kosis.py {name} first.")
    return pd.read_csv(paths[-1], low_memory=False)


def annual_panel():
    rows = sheet("성_모의*")
    years = list(map(int, rows[0][3:]))
    order = {}
    sex = age = None
    for row in rows[1:]:
        sex = row[0] or sex
        age = row[1] or age
        if sex == "계" and row[2] in ("총계", "1아", "2아"):
            order[age, row[2]] = pd.Series(pd.to_numeric(row[3:], errors="coerce"), index=years)
    pop = women()
    records = []
    for age in BANDS:
        for event, label in [("births", "총계"), ("first", "1아"), ("second", "2아")]:
            for year, count in order[age, label].loc[2000:2025].items():
                records.append((year, age, event, count))
    for event, filename in [("first_marriage", "first_marriages_by_age"),
                            ("remarriage", "remarriages_by_age"), ("divorce", "divorces_by_age_duration")]:
        d = api_table(filename)
        wives = d[d.ITM_NM == "아내"]
        if event == "divorce":
            subset = wives[wives.C2_NM == "계"].assign(age=wives.C1_NM)
        else:
            subset = wives[wives.C1_NM == "전국"].assign(age=wives.C2_NM)
        for row in subset[subset.age.isin(BANDS) & subset.PRD_DE.between(2000, 2025)].itertuples():
            records.append((row.PRD_DE, row.age, event, float(row.DT)))
    panel = pd.DataFrame(records, columns=["year", "age", "event", "count"])
    assert len(panel) == 26 * 5 * 6 and not panel.duplicated(["year", "age", "event"]).any()
    panel["per_1000_women"] = [1000 * r.count / pop.loc[r.year, r.age] for r in panel.itertuples()]
    assert panel.per_1000_women.notna().all()
    return panel, order


def main():
    OUT.mkdir(exist_ok=True)
    monthly = load_monthly().births
    change = monthly.pct_change(12).mul(100).loc["2015":]
    change.to_csv(OUT / "monthly_yoy.csv")
    for run in [3, 6, 12]:
        confirmed = change.gt(0).rolling(run).sum().loc["2023":]
        end = confirmed[confirmed == run].index[0]
        print("positive streak", run, end - pd.DateOffset(months=run - 1), "confirmed", end)
    panel, order = annual_panel()
    panel.to_csv(OUT / "annual_panel.csv", index=False)
    totals = order["계", "총계"]
    complete = monthly.loc["2000":"2025"].groupby(lambda t: t.year).sum()
    assert complete.eq(totals.loc[complete.index]).all()
    counts = panel.pivot(index=["age", "event"], columns="year", values="count")
    rates = panel.pivot(index=["age", "event"], columns="year", values="per_1000_women")
    summary = pd.DataFrame({"delta_count": counts[2025] - counts[2023],
                            "delta_rate": rates[2025] - rates[2023],
                            "rate_vs_2019": rates[2025] - rates[2019]})
    growth = rates.T.diff().loc[2016:2025].gt(0)
    summary["consecutive_rate_rises_to_2025"] = growth.iloc[::-1].cumprod().sum()
    for yr in [2024, 2025]:
        summary[f"delta_rate_{yr}"] = rates[yr] - rates[yr-1]
    summary.to_csv(OUT / "age_changes.csv")
    print(summary.loc[(slice(None), ["first", "second"]), :].round(2))
    for event, label in [("births", "총계"), ("first", "1아"), ("second", "2아")]:
        delta = order["계", label].diff(2)[2025]
        print(event, "national", delta, "outside ages incl unknown", delta - summary.xs(event, level="event").delta_count.sum())

    # Approximate a five-year cohort by assigning each single age its band's rate.
    cohort = []
    for middle in [1983, 1988, 1993]:
        for event in ["first", "second", "first_marriage"]:
            cumulative = 0
            for age in range(25, 33):
                year = middle + age
                # Five adjacent birth years at each calendar date.
                values = [rates.loc[(BANDS[(a - 15) // 5], event), year] for a in range(age-2, age+3)]
                rate = sum(values) / 5
                cumulative += rate
                cohort.append((middle, event, age, year, rate, cumulative))
    co = pd.DataFrame(cohort, columns=["central_birth_year", "event", "central_age", "year", "rate", "sum_since_central_age_25"])
    co.to_csv(OUT / "cohort.csv", index=False)
    print(co[co.event.eq("first")].pivot(index="central_age", columns="central_birth_year", values="sum_since_central_age_25").round(1))

    duration = api_table("births_by_marriage_duration")
    dur = duration[(duration.C1_NM == "전국") & duration.C2_NM.isin(BANDS)].pivot(
        index=["PRD_DE", "C2_NM"], columns="C3_NM", values="DT").apply(pd.to_numeric, errors="coerce")
    dur["under_three_years"] = dur[["1년미만", "1년", "2년"]].sum(axis=1, min_count=3)
    assert dur.loc[2015:2025, "under_three_years"].notna().all()
    dur.loc[2015:2025].to_csv(OUT / "duration.csv")
    print(dur.groupby(level=0)[["계", "under_three_years"]].sum().loc[[2023,2025]])
    timing = api_table("newlywed_months_to_first_birth")
    timing[timing.C1_NM == "전국"][["PRD_DE","DT"]].to_csv(OUT / "first_birth_months.csv",index=False)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    ax = axes[0, 0]
    change.plot(ax=ax, color="#236486")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(title="National births", ylabel="Year-on-year change (%)", xlabel="")
    for ax, event in zip([axes[0, 1], *axes[1]], ["first_marriage", "first", "second"]):
        frame = rates.xs(event, level="event").loc[BANDS, YEARS].T
        frame.columns = [f"{a}-{a+4}" for a in range(15,40,5)]
        frame.plot(ax=ax)
        ax.set(title=event.replace("_", " ").title(), ylabel="Events per 1,000 women", xlabel="")
    fig.savefig(OUT / "patterns.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
