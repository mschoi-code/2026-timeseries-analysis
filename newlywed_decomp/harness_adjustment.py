"""이혼·재혼 보정 신혼부부를 공통 평가 함수(evaluation/harness.py) 위에서 다시 평가.

중간발표 2.1 표의 정정판. 팀 공통표(E10, 반등기 6.00)와 같은 기준이다.
- 모델: 준태 E10 사양. d=1 (0,1,1)(0,1,1)12, d=0 (1,0,0)(0,1,1)12+c, 외생변수는 신혼부부 9~32 하나 (평일 수·여성 없음)
- 추정: sarimax_etc/src/common.py 의 fit (공통표와 같은 함수)
- 보정: newlywed_adjustment.py 와 같은 방법. 기준점마다 그때 공표된 연간 통계(매년 3월 공표)만 쓴다
- 공표 지연 2개월, 평시 8회, 반등기 20회(2023-12 계수 고정)

실행 (저장소 루트에서): python newlywed_decomp/harness_adjustment.py   (몇 분 걸림)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "evaluation"), str(ROOT / "sarimax_etc" / "src"), str(ROOT / "newlywed_decomp")]
from harness import TRAIN_START, evaluate, extend_marr, mo  # noqa: E402
from common import fit  # noqa: E402
from common_moon import D0, D1, newlywed, published_year  # noqa: E402

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)

LAG = 2
VARIANTS = [("none", "보정 없음"), ("divorce", "이혼 보정"), ("remarriage", "재혼 보정"), ("both", "둘 다")]


class AdjustedSarimax:
    """log births ~ SARIMA + log(보정 신혼부부 9~32)."""

    def __init__(self, adjust, label, spec, spec_name):
        self.adjust, self.spec = adjust, spec
        self.name = f"{spec_name} {label}"

    def _y(self, data):
        return np.log(data.births[TRAIN_START:])

    def _x(self, data, end):
        origin = data.index[-1] + mo(months=LAG)          # 이 자료가 공표된 기준점
        nw = newlywed(extend_marr(data.marr, end), self.adjust, rate_year=published_year(origin))
        idx = pd.date_range(TRAIN_START, end, freq="MS")
        return np.log(nw).reindex(idx).to_frame("marr")

    def fit(self, data):
        y = self._y(data)
        return fit(y, self._x(data, y.index[-1]), self.spec)

    def predict(self, state, data, targets):
        y = self._y(data)
        x = self._x(data, targets[-1])
        r = state.apply(y, exog=x.loc[y.index])           # 계수 고정, 새 관측만 반영
        fut = x.loc[y.index[-1] + mo(months=1):]
        return np.exp(r.get_forecast(len(fut), exog=fut).predicted_mean)[targets]


if __name__ == "__main__":
    models = [AdjustedSarimax(a, lab, spec, sn) for sn, spec in (("d=1", D1), ("d=0", D0)) for a, lab in VARIANTS]
    _, _, s = evaluate(models, lag=LAG)
    t = s.pivot_table(index="name", columns="period", values=["mape", "bias"], sort=False)
    t = t[[("mape", "normal"), ("mape", "rebound"), ("bias", "rebound")]]
    t.columns = ["평시 MAPE", "반등기 MAPE", "반등기 편향"]
    print("=== 이혼·재혼 보정, 공통 평가 함수 (공표 지연 2개월, %) ===")
    print(t.round(2).to_string())
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    s.to_csv(out / "harness_adjustment_summary.csv", index=False)
