"""E29. Share of first-marriage newlywed couples with a child, by marriage cohort and duration.

Cohort c = survey year t - duration k + 1 (KOSIS DT_1NW2015, Nov 1 reference).
Run from sarimax_etc/: python -I scripts/newlywed_cohorts.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = range(2016, 2020)
COVID = [2020, 2021, 2022]


def main():
    path = sorted((ROOT / "data" / "raw").glob("kosis_api_*/newlywed_children_by_duration.csv"))[-1]
    d = pd.read_csv(path)
    d = d[d.C1_NM.str.match(r"혼인 \d년차") & d.C2_NM.isin(["합계", "자녀있음"])].copy()
    d["k"] = d.C1_NM.str.extract(r"(\d)").astype(int)
    d["t"] = d.PRD_DE.astype(int)
    d["DT"] = d.DT.astype(int)
    w = d.pivot_table(index=["t", "k"], columns="C2_NM", values="DT").reset_index()
    w["cohort"] = w.t - w.k + 1
    w["share"] = 100 * w["자녀있음"] / w["합계"]
    assert (w.groupby(["cohort", "k"]).size() == 1).all()
    tab = w.pivot(index="cohort", columns="k", values="share")
    base = tab.loc[list(BASE)].mean()
    out = tab.copy()
    out.loc["base 2016-19"] = base
    for c in COVID + [2023, 2024]:
        out.loc[f"{c} - base"] = tab.loc[c] - base
    out = out.round(1)
    rep = ROOT / "reports"
    out.to_csv(rep / "newlywed_cohorts.csv", encoding="utf-8")
    w.to_csv(rep / "newlywed_cohorts_long.csv", index=False, encoding="utf-8")
    print(f"input: {path.relative_to(ROOT)}\nshare with a child (%), rows = cohort, cols = duration year")
    print(out.to_string())
    print("\ncouples (합계) by cohort and duration")
    print(w.pivot(index="cohort", columns="k", values="합계").to_string())


if __name__ == "__main__":
    main()
