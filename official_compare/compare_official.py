"""통계청 장래인구추계(2023.12)와 주 모델 비교: 통계청 연간 기준(7월~다음 해 6월)에 맞춰 합산.

- 주 모델: SARIMAX d=1 (0,1,1)(0,1,1)12 + log 신혼부부 0~47개월 (harness.newlywed)
- 비교용: 혼인 없는 SARIMA (같은 차수)
- 계수는 2023-12 기준점(공표 지연 2개월 → 2023-10까지 자료)에서 고정. 미공표 혼인은 작년 같은 달
- A: 2023-12에 한 번 예측 (통계청과 같은 출발점) → 2023·2024·2025년
- B: 매년 6월 기준점(2024-06, 2025-06)에 새 자료만 더해 다음 7월~6월 예측. 계수는 그대로
- 통계청 값: official_projection.csv (보도자료 p.53, 천 명)

실행 (저장소 루트에서): python official_compare/compare_official.py   (1분 이내)
결과: official_compare/results/ 의 compare.csv, official_births.png
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path += [str(ROOT / "evaluation"), str(ROOT / "sarimax_etc" / "src")]
from harness import TRAIN_START, extend_marr, load, mo, newlywed  # noqa: E402
from common import fit  # noqa: E402

warnings.filterwarnings("ignore")
D1 = dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), trend=None)
FREEZE = pd.Timestamp("2023-12-01")
OUT = HERE / "results"
data = load()
B = data.births


def exog(d, end, win):
    if win is None:
        return None
    idx = pd.date_range(TRAIN_START, end, freq="MS")
    return newlywed(extend_marr(d.marr, end), *win).reindex(idx).to_frame("marr")


def forecast(win, origin, end, frozen=None):
    """기준점 origin에서 end까지 예측. frozen이 있으면 그 계수를 그대로 씀."""
    d = data[: origin - mo(months=2)]
    y = np.log(d.births[TRAIN_START:])
    x = exog(d, end, win)
    xin = None if x is None else x.loc[y.index]
    r = fit(y, xin, D1) if frozen is None else frozen.apply(y, exog=xin)
    steps = len(pd.date_range(y.index[-1] + mo(months=1), end, freq="MS"))
    fut = None if x is None else x.loc[y.index[-1] + mo(months=1):]
    f = np.exp(r.get_forecast(steps, exog=fut).predicted_mean)
    return r, pd.concat([d.births, f])


def july_june(s, yr):
    return s[f"{yr}-07":f"{yr + 1}-06"].sum() / 1e4  # 만 명


def main():
    off = pd.read_csv(HERE / "official_projection.csv", index_col="year")
    rows = []
    for name, win in [("주 모델 (0~47)", (0, 47)), ("혼인 없는 SARIMA", None)]:
        r0, full = forecast(win, FREEZE, pd.Timestamp("2026-06-01"))
        rows += [dict(구분=f"{name} A", year=y, value=july_june(full, y)) for y in (2023, 2024, 2025)]
        for y in (2024, 2025):
            _, full2 = forecast(win, pd.Timestamp(f"{y}-06-01"), pd.Timestamp(f"{y + 1}-06-01"), frozen=r0)
            rows.append(dict(구분=f"{name} B", year=y, value=july_june(full2, y)))
    for col, nm in [("mid", "통계청 중위"), ("high", "통계청 고위"), ("low", "통계청 저위")]:
        rows += [dict(구분=nm, year=y, value=off.loc[y, col] / 10) for y in (2023, 2024, 2025)]
    actual = {y: july_june(B, y) for y in range(2016, 2026)}
    rows += [dict(구분="실제", year=y, value=actual[y]) for y in (2023, 2024, 2025)]

    t = pd.DataFrame(rows).pivot_table(index="구분", columns="year", values="value", sort=False)
    err = (t / t.loc["실제"] - 1) * 100
    table = pd.DataFrame({c: [f"{v:.1f} ({e:+.0f}%)" if pd.notna(v) else "" for v, e in zip(t[c], err[c])]
                          for c in t.columns}, index=t.index)
    print("연간 출생 (만 명, 7월~다음 해 6월), 괄호는 실제 대비 오차")
    print(table.to_string())
    OUT.mkdir(exist_ok=True)
    t.join(err.add_suffix(" 오차%")).round(2).to_csv(OUT / "compare.csv", encoding="utf-8-sig")
    plot(off, actual)


def plot(off, actual):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Malgun Gothic", "AppleGothic", "NanumGothic", "sans-serif"],
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
    yrs, blue, orange = off.index, "#2a78d6", "#eb6834"
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.fill_between(yrs, off.low / 10, off.high / 10, color=blue, alpha=0.1, lw=0)
    ax.plot(yrs, off.high / 10, color=blue, ls="--", lw=1.6, label="통계청 고위")
    ax.plot(yrs, off.mid / 10, color=blue, lw=2.6, label="통계청 중위")
    ax.plot(yrs, off.low / 10, color=blue, ls=":", lw=1.6, label="통계청 저위")
    ax.plot(list(actual), list(actual.values()), color=orange, lw=2.6, marker="o", ms=4, label="실제")
    ax.set_ylabel("연간 출생아 (만 명, 7월~다음 해 6월)")
    ax.set_ylim(15, 40)
    ax.grid(axis="y", color="#eee")
    ax.legend(frameon=False, ncol=4)
    ax.set_title("통계청 장래인구추계(2023.12) 출생아 전망과 실제", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "official_births.png", dpi=150)


if __name__ == "__main__":
    main()
