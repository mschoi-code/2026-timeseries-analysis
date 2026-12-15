"""중간발표 2.1~2.2: 이혼·재혼을 반영해 신혼부부를 다시 세고, 팀 SARIMAX에 넣어 비교.

조교 피드백 "신혼부부 변수에 이혼과 재혼을 고려하라"에 대한 답.
모델은 그대로 두고 신혼부부를 세는 방법만 바꾼다.
- 이혼 보정: 결혼 연차별 이혼율로 이미 이혼한 부부를 뺀다 (1·2·3년차, 연차 안에서는 달마다 고르게)
- 재혼 보정: 재혼 아내는 출산 가능성 비율 φ만큼만 센다
    φ = (재혼 아내 연령 구성 × 2014년 연령별 출산율) ÷ (초혼 아내 연령 구성 × 2014년 연령별 출산율)
- 누수 없음: 연간 이혼·혼인 통계는 매년 3월에 나오므로, 기준점마다 그때까지 공표된 연도만 쓴다

평가 (팀 공통 조건): 신혼부부 9~32개월 + 30~34세 여성 + 평일 수, 공표 지연 2개월,
예측 기간의 혼인은 작년 같은 달 값으로 채움.
- 평시: 2015~2022년 12월 기준점 8회, 확장 윈도우 재추정, 1~12개월 앞
- 반등기: 2023년 12월 계수 고정, 기준점 2023.12~2025.07 20회, 1~12개월 앞

실행: python newlywed_adjustment.py   (몇 분 걸림)
"""
import warnings

import numpy as np
import pandas as pd

from common_moon import (D0, D1, NORMAL, PUB_LAG, REBOUND, REBOUND_END, START, bias, divorce_rates, fit, load_monthly,
                         mape, mo, newlywed, phi, published_year, survival, weekdays, women_30_34)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)

births, marr = load_monthly()
y = np.log(births[START:REBOUND_END])
log_w = np.log(women_30_34())
log_wd = np.log(weekdays(pd.date_range("2004-01-01", "2032-12-01", freq="MS")))
VARIANTS = {"Original": "none", "Divorce adj.": "divorce", "Remarriage adj.": "remarriage", "Both": "both"}


def extend_marr(known_to, end):
    """공표된 혼인 + 그 뒤는 작년 같은 달 값 (미래 정보 없음)."""
    out = marr[:known_to].copy()
    for t in pd.date_range(known_to + mo(1), end, freq="MS"):
        out[t] = out[t - mo(12)]
    return out


def exog(o, adjust):
    known_to = o - mo(PUB_LAG)
    end = o + mo(12)
    idx = pd.date_range(y.index[0], end, freq="MS")
    nw = newlywed(extend_marr(known_to, end), adjust, rate_year=published_year(o))
    X = pd.DataFrame({"weekdays": log_wd.reindex(idx), "women": log_w.reindex(idx),
                      "marr": np.log(nw).reindex(idx)}, index=idx)
    assert X.notna().all().all()
    return X, known_to


def forecast(o, adjust, spec, frozen=None):
    X, known_to = exog(o, adjust)
    tr = y[:known_to]
    r = fit(tr, X, spec) if frozen is None else frozen.apply(tr, exog=X.loc[tr.index])
    fut = X.loc[known_to + mo(1):]
    f = np.exp(r.get_forecast(len(fut), exog=fut).predicted_mean)
    tg = pd.date_range(o + mo(1), periods=12, freq="MS")
    return r, f[tg]


def evaluate(adjust, spec):
    normal = [mape(f, births[f.index]) for f in (forecast(o, adjust, spec)[1] for o in NORMAL)]
    res0, rows = None, []
    for o in REBOUND:
        if res0 is None:
            res0, f = forecast(o, adjust, spec)
        else:
            _, f = forecast(o, adjust, spec, frozen=res0)
        a = births[f.index]
        rows.append((mape(f, a), bias(f, a)))
    rb = np.array(rows)
    return dict(normal_mape=np.mean(normal), rebound_mape=rb[:, 0].mean(), rebound_bias=rb[:, 1].mean(),
                coef_marr=res0.params["marr"])


# 1. 보정에 쓰는 값 -----------------------------------------------------------
print("=== 결혼 연차별 이혼율과 남은 비율 (2025년 통계) ===")
r = divorce_rates(2025)
kept = np.cumprod([1 - x for x in r])
print(pd.DataFrame({"이혼율(%)": np.round(np.array(r) * 100, 2), "남은 비율(%)": np.round(kept * 100, 1)},
                   index=["1년차", "2년차", "3년차"]).to_string())
print(f"예: 32개월 전 결혼한 10,000쌍 → {10000 * survival(32, r):,.0f}쌍")

print("\n=== 재혼 가중치 φ ===")
print(pd.Series({yr: round(phi(yr), 3) for yr in [2005, 2010, 2015, 2020, 2023, 2024, 2025]}).to_string())

# 2. 평가 --------------------------------------------------------------------
print("\n=== 팀 SARIMAX에 보정 신혼부부 투입 (MAPE %, 편향 %) ===")
for name, spec in [("d=1  (0,1,1)(0,1,1)12  주 모델", D1), ("d=0  (1,0,0)(0,1,1)12+c  대안", D0)]:
    table = pd.DataFrame({k: evaluate(v, spec) for k, v in VARIANTS.items()}).T
    table.columns = ["평시 MAPE", "반등기 MAPE", "반등기 편향", "신혼부부 계수"]
    print(f"\n{name}")
    print(table.round(2).to_string())
