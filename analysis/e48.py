"""E48: pregnancy-voucher applications as a short-horizon births forecast in the rebound. Saved forecasts, no fitting.

Voucher forecast for target t at origin o: births[t-12] * A[t-L] / A[t-L-12], usable only when t-L <= o-2 (h <= L-2).
Input: NHIS 임신출산 바우처 지역별 신청건수 (data.go.kr 15122568), one CSV per yearly sheet converted from the XLSX.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / "sarimax_etc/src"))
from common import RAW, load_monthly  # noqa: E402

SRC = RAW / "nhis_20261204"
STEM = "국민건강보험공단_임신출산 바우처 지역별 신청건수_20251231"
YEARS = range(2022, 2026)
PERIOD = "rebound 2023-12"
NAMES = {"sarima": "d=1 | none", "sarimax": "d=1 | 9~32"}
LAGS = (6, 5, 7)  # main first, so its bootstrap draws do not depend on the sensitivity runs
PUB_LAG = 2  # applications and births known up to origin - 2 months
METHODS = ["naive", "sarima", "sarimax", "voucher"]


def stationary_idx(n, mean_block, draws, rng):  # copied from e37_e38_e41.py (its import loads realtime)
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        idx[:, t] = np.where(rng.random(draws) < 1 / mean_block, rng.integers(n, size=draws), (idx[:, t - 1] + 1) % n)
    return idx


def mo(k):
    return pd.DateOffset(months=k)


# national monthly applications: only 시군구 rows exist; "*" (1-4 applications) counts as 0, so the sum is a lower bound
missing = [SRC / f"{STEM}_{y}.csv" for y in YEARS if not (SRC / f"{STEM}_{y}.csv").exists()]
if missing:
    sys.exit(f"Missing input: {', '.join(p.name for p in missing)} in {SRC.relative_to(OUT.parent)}/. Download "
             f"'{STEM}.xlsx' from https://www.data.go.kr/data/15122568/fileData.do into that folder and save each "
             "yearly sheet as '<file stem>_<year>.csv' (header: 시도, 시군구, 1월 ... 12월).")
rows = []
for y in YEARS:
    sheet = pd.read_csv(SRC / f"{STEM}_{y}.csv", dtype=str)
    months = [f"{m}월" for m in range(1, 13)]
    assert list(sheet.columns) == ["시도", "시군구"] + months, y
    assert not sheet.duplicated(["시도", "시군구"]).any() and not sheet["시군구"].str.fullmatch("계|합계|소계|전체").any(), y
    cells = sheet[months]
    assert cells.stack().str.fullmatch(r"\d+|\*").all(), y
    masked = (cells == "*").sum()
    counts = cells.replace("*", "0").astype(int).sum()
    for m, col in enumerate(months, 1):
        rows.append(dict(month=pd.Timestamp(y, m, 1), applications=int(counts[col]), masked_cells=int(masked[col]),
                         regions=len(sheet)))
vm = pd.DataFrame(rows)
vm["upper_bound"] = vm["applications"] + 4 * vm["masked_cells"]
vm["max_bias_pct"] = 4 * vm["masked_cells"] / vm["applications"] * 100
assert len(vm) == 48 and vm["max_bias_pct"].max() < 1
vm.to_csv(OUT / "e48_voucher_monthly.csv", index=False)
A = vm.set_index("month")["applications"]

births = load_monthly()["births"]
paths = pd.read_csv(OUT / "e38_e41_paths.csv", parse_dates=["origin", "target"])
paths = paths[(paths["period"] == PERIOD) & paths["name"].isin(NAMES.values())]
full = paths[paths["name"] == NAMES["sarimax"]]
full_mape = ((full["forecast"] - full["actual"]).abs() / full["actual"] * 100).groupby(full["origin"]).mean().mean()
assert abs(full_mape - 6.00) <= .015, full_mape
assert np.allclose(births.reindex(paths["target"]).to_numpy(), paths["actual"].to_numpy())  # same births data
saved = paths.pivot_table(index=["origin", "target"], columns="name", values="forecast")
origins = sorted(paths["origin"].unique())
assert len(origins) == 20

cell_rows = []
for L in LAGS:
    for o in origins:
        for h in range(1, L - 1):
            t = o + mo(h)
            prev, app, app_base = t - mo(12), t - mo(L), t - mo(L + 12)
            assert prev <= o - mo(PUB_LAG) and app <= o - mo(PUB_LAG) and app_base >= A.index[0]
            cell_rows.append(dict(L=L, origin=o, target=t, h=h, app_month=app, actual=births[t], naive=births[prev],
                                  sarima=saved.loc[(o, t), NAMES["sarima"]], sarimax=saved.loc[(o, t), NAMES["sarimax"]],
                                  voucher=births[prev] * A[app] / A[app_base]))
cells = pd.DataFrame(cell_rows)
assert (cells["app_month"] <= cells["origin"] - mo(PUB_LAG)).all()
assert cells[cells["L"] == 6]["origin"].nunique() == 20
for k in METHODS:
    cells[f"ape_{k}"] = (cells[k] - cells["actual"]).abs() / cells["actual"] * 100
cells.to_csv(OUT / "e48_paths.csv", index=False)

rng = np.random.default_rng(48)
summ, by_h = [], []
for L in LAGS:
    c = cells[cells["L"] == L]
    loss = c.groupby("target")[[f"ape_{k}" for k in METHODS]].mean()  # per target month, over origins and horizons
    idx = stationary_idx(len(loss), 6, 5000, rng)  # one matrix per L, shared by the three comparisons (paired)
    r = dict(L=L, cells=len(c), target_months=len(loss), **{f"mape_{k}": c[f"ape_{k}"].mean() for k in METHODS})
    for k in ("sarimax", "naive", "sarima"):
        diff = (loss[f"ape_{k}"] - loss["ape_voucher"]).to_numpy()
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        r |= {f"{k}_minus_voucher": diff.mean(), f"{k}_ci_lo": lo, f"{k}_ci_hi": hi}
    if L == 6:  # declared rule
        v = ("임신 지표가 나음" if r["sarimax_ci_lo"] > 0 else "혼인 모델이 나음" if r["sarimax_ci_hi"] < 0 else "구분 안 됨")
        v += "; naive보다 나음" if r["naive_ci_lo"] > 0 else "; naive보다 낫지 않음(정보 추가 없음)"
        r["verdict"] = v
    summ.append(r)
    for h, g in c.groupby("h"):
        by_h.append(dict(L=L, h=h, cells=len(g), **{f"mape_{k}": g[f"ape_{k}"].mean() for k in METHODS}))
summ, by_h = pd.DataFrame(summ), pd.DataFrame(by_h)
summ.to_csv(OUT / "e48_summary.csv", index=False)
by_h.to_csv(OUT / "e48_by_horizon.csv", index=False)

print("self-checks passed; SARIMAX 9~32 full-block rebound MAPE", round(full_mape, 3))
pd.set_option("display.width", 220)
print(vm.assign(month=vm["month"].dt.strftime("%Y-%m")).to_string(index=False))
print(vm.groupby(vm["month"].dt.year)[["applications", "masked_cells"]].sum())
print(summ.round(2).T.to_string())
print(by_h.round(2).to_string(index=False))
