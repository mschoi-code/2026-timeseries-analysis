"""Build the monthly birth-order tables in birth_order/data/ from MDIS birth microdata.

Raw data (not in the repo, only aggregates are): MDIS > 인구동향조사 > 출생_연간자료_A형(제공), 2005~2025, CSV(항목명포함),
variables 출생연도, 출생월, 모총출생아수코드, 모_각세연령. Unzip every download into one folder, then from the repo root:
    python birth_order/build_mdis.py <folder with the unzipped CSVs>
Writes data/monthly_order.csv (first, second+, first births to mothers aged 23~32) and data/monthly_order_age.csv
(month x first / second / third+ x mother's age). Unknown order (code 99) and unknown age are spread over the known
ones in proportion within each month.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "birth_order" / "data"


def read_all(folder):
    frames, seen = [], set()
    for f in sorted(Path(folder).rglob("*.csv")):
        d = pd.read_csv(f, encoding="cp949", dtype=str)
        d.columns = [c.strip('"') for c in d.columns]
        year = d["출생연도"].iloc[0]
        if year in seen:  # the same year downloaded twice
            continue
        seen.add(year)
        age_col = [c for c in d.columns if c.startswith("모_각세연령")][0]
        age = pd.to_numeric(d[age_col], errors="coerce")
        frames.append(pd.DataFrame({"t": d["출생연도"] + "." + d["출생월"], "code": d["모총출생아수코드"],
                                    "age": np.where((age > 0) & (age < 99), np.floor(age), -1)}))
    print("years:", sorted(seen))
    return pd.concat(frames, ignore_index=True)


def monthly_order(b):
    """first, second+ (unknown order spread in proportion), and raw first births to mothers aged 23~32."""
    g = pd.DataFrame({"t": b.t, "first": (b.code == "01").astype(int),
                      "second": b.code.isin([f"0{i}" for i in range(2, 9)]).astype(int), "all": 1}).groupby("t").sum()
    k = g["all"] / (g["first"] + g["second"])
    out = pd.DataFrame({"first": (g["first"] * k).round(1), "second": (g["second"] * k).round(1)})
    out["first_23_32"] = b[(b.code == "01") & b.age.between(23, 32)].groupby("t").size()
    return out.reset_index()


def monthly_order_age(b):
    """month x order (first / second / third+) x age; unknown order and unknown age spread in proportion."""
    order = np.select([b.code == "01", b.code == "02", b.code.isin([f"0{i}" for i in range(3, 9)])],
                      ["first", "second", "third"], "unknown")
    cnt = b.assign(order=order).groupby(["t", "order", "age"]).size().rename("n").reset_index()
    tot = cnt.groupby("t").n.sum()
    known = cnt[cnt.order != "unknown"]
    known = known.assign(n=known.n * known.t.map(tot / known.groupby("t").n.sum()))
    pos = known[known.age >= 0]
    ascale = known.groupby(["t", "order"]).n.sum() / pos.groupby(["t", "order"]).n.sum()
    pos = pos.assign(n=(pos.n * pd.MultiIndex.from_frame(pos[["t", "order"]]).map(ascale)).round(2))
    return pos


if __name__ == "__main__":
    births = read_all(sys.argv[1])
    a, b = monthly_order(births), monthly_order_age(births)
    if len(sys.argv) > 2 and sys.argv[2] == "--check":  # compare with the committed tables instead of overwriting
        old_a = pd.read_csv(OUT / "monthly_order.csv", dtype={"t": str})
        old_b = pd.read_csv(OUT / "monthly_order_age.csv", dtype={"t": str})
        print("monthly_order max abs diff:", float((old_a.set_index("t")[["first", "second", "first_23_32"]]
                                                    - a.set_index("t")[["first", "second", "first_23_32"]]).abs().max().max()))
        m = old_b.merge(b, on=["t", "order", "age"], how="outer", suffixes=("_old", "_new"))
        print("monthly_order_age rows:", len(old_b), len(b), " max abs diff:", float((m.n_old - m.n_new).abs().max()))
    else:
        a.to_csv(OUT / "monthly_order.csv", index=False)
        b.to_csv(OUT / "monthly_order_age.csv", index=False)
        print("wrote", OUT / "monthly_order.csv", "and", OUT / "monthly_order_age.csv")
