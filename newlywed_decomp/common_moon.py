"""문성민 파트 공통: 데이터 읽기, 이혼·재혼 보정 신혼부부, 팀 SARIMAX 사양.

데이터는 모두 같은 폴더의 data/ 에 있다.
- 출생아수_혼인건수_월별.csv              KOSIS 인구동향조사, 월별 1981.01~2026.07
- 여성인구_연령별_연도별_추계.csv         KOSIS 장래인구추계(중위), 여자, 연간
- 이혼_동거기간별_아내기준_연간.csv       KOSIS 혼인지속기간(동거기간)별 이혼, 1990~2025
- 혼인종류별_혼인_전국_연간.csv           KOSIS 혼인종류별 혼인(초혼·재혼), 1990~2025
- 시도_초혼연령별_혼인_*.csv / 시도_재혼연령별_혼인_*.csv
                                          KOSIS 초혼·재혼 아내의 연령별 혼인, 2000~2025
- 출산순위별_출생_전국_연간.csv           KOSIS DT_1B81A03 출산순위별 출생, 2000~2025
- 모연령별_출산순위별_출생_전국_연간.csv  KOSIS DT_1B80A01 모의 연령별·출산순위별 출생, 2010~2025
"""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
mo = lambda n: pd.DateOffset(months=n)

# 반등기·평시 평가 공통 조건 (팀 README와 같음)
START, REBOUND_END = "2005-01", "2026-07"
PUB_LAG = 2                       # 기준점에서 2개월 전까지만 관측
LO, HI = 9, 32                    # 신혼부부 = 9~32개월 전 혼인
D1 = dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), trend=None)   # 주 모델
D0 = dict(order=(1, 0, 0), seasonal_order=(0, 1, 1, 12), trend="c")    # 대안 모델
NORMAL = pd.to_datetime([f"{yr}-12-01" for yr in range(2015, 2023)])
REBOUND = pd.date_range("2023-12-01", periods=20, freq="MS")


# 데이터 ----------------------------------------------------------------------
def load_monthly():
    bm = pd.read_csv(DATA / "출생아수_혼인건수_월별.csv", encoding="utf-8-sig")
    bm.index = pd.to_datetime(bm["연도"].astype(str) + "-" + bm["월"].astype(str) + "-01")
    bm = bm.asfreq("MS")
    return bm["출생아수"].astype(float), bm["혼인건수"].astype(float)


def load_pop():
    return pd.read_csv(DATA / "여성인구_연령별_연도별_추계.csv", encoding="utf-8-sig", index_col="연도")


def women_30_34():
    """30~34세 여성: 연간 값을 7월에 두고 월별 선형 보간."""
    w = load_pop()["30-34세"].astype(float)
    w.index = pd.to_datetime([f"{y}-07-01" for y in w.index])
    return w.reindex(pd.date_range(w.index[0], w.index[-1], freq="MS")).interpolate("linear")


def weekdays(index):
    """월별 평일(월~금) 수."""
    return pd.Series([np.busday_count(d.date(), (d + pd.offsets.MonthBegin(1)).date()) for d in index],
                     index=index, dtype=float)


def _age_table(pattern):
    f = next(DATA.glob(pattern))
    t = pd.read_csv(f, encoding="utf-8-sig", header=None, dtype=str)
    years = t.iloc[0, 2:].astype(int).values
    body = t.iloc[2:].set_index(1).iloc[:, 1:].astype(float)
    body.columns = years
    return body.drop(index="계")


# 이혼 보정 --------------------------------------------------------------------
_DV = pd.read_csv(DATA / "이혼_동거기간별_아내기준_연간.csv", encoding="utf-8-sig", index_col=0)
_MT = pd.read_csv(DATA / "혼인종류별_혼인_전국_연간.csv", encoding="utf-8-sig", index_col=0)
_M = _MT["남편총계_아내총계"]
LAST_ANNUAL = int(_DV.index.max())


def divorce_rates(year):
    """결혼 1·2·3년차 이혼율: year년 동거 d년 이혼 ÷ (year−d)년 혼인."""
    return [_DV.loc[year, c] / _M[year - d] for d, c in enumerate(["1년 미만", "1년", "2년"])]


def survival(k, rates):
    """결혼 k개월 뒤 아직 이혼하지 않은 비율. rates[j] = j+1년차 이혼율, 연차 안에서는 달마다 고르게 빠진다."""
    years, months = divmod(k, 12)
    s = 1.0
    for j in range(min(years, 3)):
        s *= 1 - rates[j]
    return s * (1 - rates[years] * months / 12) if years < 3 else s


# 재혼 보정 --------------------------------------------------------------------
def asfr_2014():
    """2014년 연령별 출산율(1,000명당) = 모의 연령별 출생 ÷ 여성 인구. 이후 고정."""
    b = pd.read_csv(DATA / "모연령별_출산순위별_출생_전국_연간.csv", index_col=[0, 1])
    pop = load_pop()
    ages = ["15 - 19세", "20 - 24세", "25 - 29세", "30 - 34세", "35 - 39세", "40 - 44세", "45 - 49세"]
    return pd.Series({a: b.loc[(a, "총계"), "2014"] / pop.loc[2014, a.replace(" ", "")] * 1000 for a in ages})


_FIRST, _REM = _age_table("시도_초혼연령별_혼인_*.csv"), _age_table("시도_재혼연령별_혼인_*.csv")
_ASFR = asfr_2014()


def births_per_1000(table, year):
    """아내 연령 구성 × 2014년 연령별 출산율 = 아내 1,000명당 기대 출생."""
    share = table[year] / table[year].sum()
    return float((share.reindex(_ASFR.index).fillna(0) * _ASFR).sum())


def phi(year):
    """재혼 아내의 출산 가능성 ÷ 초혼 아내의 출산 가능성."""
    return births_per_1000(_REM, year) / births_per_1000(_FIRST, year)


def remarriage_weight(year):
    """혼인 1건당 유효 신혼부부: 초혼 아내는 1, 재혼 아내는 φ."""
    r = _MT.loc[year]
    return (r["남편총계_아내초혼"] + r["남편총계_아내재혼"] * phi(year)) / r["남편총계_아내총계"]


# 신혼부부 변수 ----------------------------------------------------------------
def published_year(t):
    """t 시점에 공표된 최신 연간 이혼·혼인 통계 연도 (매년 3월 공표)."""
    return t.year - 1 if t.month >= 3 else t.year - 2


def newlywed(marr, adjust="none", rate_year=None, lo=LO, hi=HI):
    """월별 신혼부부 = lo~hi개월 전 혼인의 합 × 12/(hi−lo+1) (연간 규모).

    adjust: "none", "divorce", "remarriage", "both"
    rate_year: 공표된 최신 연도. 이혼율은 이 연도 값, 재혼 가중치는 혼인 연도 값(이 연도까지).
    """
    idx = pd.date_range(marr.index[0], marr.index[-1] + mo(lo), freq="MS")
    full = marr.reindex(idx)
    cap = LAST_ANNUAL if rate_year is None else rate_year
    w_rem = {y: remarriage_weight(min(max(y, 2000), cap)) for y in range(idx[0].year - 3, idx[-1].year + 1)}
    rates = divorce_rates(cap)
    out = 0
    for k in range(lo, hi + 1):
        sh = full.shift(k)
        f = pd.Series(1.0, index=idx)
        if adjust in ("remarriage", "both"):
            f = f * pd.Series([w_rem[(t - mo(k)).year] for t in idx], index=idx)
        if adjust in ("divorce", "both"):
            f = f * survival(k, rates)
        out = out + sh * f
    return out * 12 / (hi - lo + 1)


# 추정 ------------------------------------------------------------------------
def fit(y, X, spec):
    """수업 실습과 같은 방식: SARIMAX(...).fit(disp=False)."""
    return SARIMAX(y, exog=None if X is None else X.loc[y.index], **spec).fit(disp=False, maxiter=200)


def mape(f, a):
    return float((np.abs(f - a) / a).mean() * 100)


def bias(f, a):
    return float(((f / a - 1) * 100).mean())
