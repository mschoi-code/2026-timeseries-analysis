"""중간발표 2.3~2.4: 출생아 수를 다섯 요인으로 분해해 반등이 어디서 왔는지 본다.

출생아 = 인구 × 혼인율 × 구성 × 첫째 전환율 × 둘째 이상 배수
- 인구          25~39세 여성 (장래인구추계, 7월 1일)
- 혼인율        신혼부부 ÷ 인구          신혼부부 = 9~32개월 전 혼인 24개월 치를 1년 치로 맞춘 값의 연평균
- 구성          유효 신혼부부 ÷ 신혼부부  유효 = 이혼·재혼 보정 (newlywed_adjustment.py와 같은 방법, 사후 분해라 그해 통계 사용)
- 첫째 전환율   첫째아 출생 ÷ 유효 신혼부부
- 둘째 이상 배수 전체 출생 ÷ 첫째아 출생

각 요인의 분모는 앞 요인의 분자라서 곱하면 출생아 수와 정확히 같다 (항등식).
기여(로그 %) = [ln(나중 값) − ln(처음 값)] × 100 → 다섯 요인의 합 = 출생 변화.
사후 분해라 설명용이며 인과를 뜻하지 않는다.
(늘어난 출생 중 첫째 비중 84%, 엄마 연령별 증가는 깃 sarimax_etc/scripts/kosis_check.py 에 있어 여기서는 뺐다.)

실행: python birth_decomposition.py
"""
import numpy as np
import pandas as pd

from common_moon import DATA, LO, HI, load_monthly, load_pop, newlywed

pd.set_option("display.width", 160)

births, marr = load_monthly()
pop = load_pop()
first = pd.read_csv(DATA / "출산순위별_출생_전국_연간.csv", index_col=0)["1아"]

nw = newlywed(marr, "none", lo=LO, hi=HI)        # 연간 규모 (24개월 합 ÷ 2)


def factors(year):
    P = pop.loc[year, ["25-29세", "30-34세", "35-39세"]].sum()
    N = nw[str(year)].mean()
    E = newlywed(marr, "both", rate_year=year, lo=LO, hi=HI)[str(year)].mean()   # 그해 이혼·재혼 통계 사용
    B = births[str(year)].sum()
    F = first[year]
    return pd.Series({"인구": P, "혼인율": N / P, "구성": E / N, "첫째 전환율": F / E, "둘째 이상 배수": B / F, "출생아": B})


def contribution(a, b):
    fa, fb = factors(a), factors(b)
    c = (np.log(fb) - np.log(fa)) * 100
    parts = c.drop("출생아")
    assert abs(parts.sum() - c["출생아"]) < 1e-9, "다섯 요인의 합이 출생 변화와 같아야 한다"
    return c


YEARS = [2015, 2023, 2025]
print("=== 연도별 요인 값 ===")
F = pd.DataFrame({y: factors(y) for y in YEARS})
print(F.to_string(float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"))

print("\n=== 기여 (로그 %, 다섯 요인의 합 = 출생 변화) ===")
C = pd.DataFrame({"2015→2023 (감소기)": contribution(2015, 2023), "2023→2025 (반등기)": contribution(2023, 2025)}).T
print(C[["출생아", "인구", "혼인율", "구성", "첫째 전환율", "둘째 이상 배수"]].round(1).to_string())
