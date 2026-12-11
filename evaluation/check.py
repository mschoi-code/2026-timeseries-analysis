"""Self-check: the harness must reproduce the interim real-time results (E10, team data through 2026-07).

Run from the repo root: python evaluation/check.py   (about 15 seconds)
Also an example of wrapping a model for the harness: see Sarimax below.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "evaluation"))
sys.path.append(str(ROOT / "sarimax_etc" / "src"))
from harness import TRAIN_START, SeasonalNaive, evaluate, extend_marr, mo, newlywed  # noqa: E402
from common import fit  # noqa: E402

warnings.filterwarnings("ignore")
D1 = dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), trend=None)


class Sarimax:
    """log births ~ SARIMA(0,1,1)(0,1,1)12, optionally + newlywed window lo~hi of marriages."""

    def __init__(self, name, win=None):
        self.name, self.win = name, win

    def _y(self, data):
        return np.log(data.births[TRAIN_START:])

    def _x(self, data, end):
        if self.win is None:
            return None
        idx = pd.date_range(TRAIN_START, end, freq="MS")
        return newlywed(extend_marr(data.marr, end), *self.win).reindex(idx).to_frame("marr")

    def fit(self, data):
        y = self._y(data)
        return fit(y, self._x(data, y.index[-1]), D1)

    def predict(self, state, data, targets):
        y = self._y(data)
        x = self._x(data, targets[-1])
        r = state.apply(y, exog=None if x is None else x.loc[y.index])  # frozen coefficients, newer data
        fut = None if x is None else x.loc[y.index[-1] + mo(months=1):]
        steps = len(pd.date_range(y.index[-1] + mo(months=1), targets[-1], freq="MS"))
        return np.exp(r.get_forecast(steps, exog=fut).predicted_mean)[targets]


# E10 (reports/22_first_analysis_summary.csv): (lag, name, period) -> mape, rmse, bias
EXPECTED = {
    (2, "SARIMA", "normal"): (3.963102, 1152.450448, 1.470172),
    (2, "SARIMA", "rebound"): (9.520972, 2291.118847, -9.292858),
    (2, "newlywed 9~32", "normal"): (4.573760, 1274.550163, -0.125899),
    (2, "newlywed 9~32", "rebound"): (6.001937, 1452.172955, -4.585449),
    (2, "newlywed 12~35", "normal"): (4.227324, 1236.681032, 1.690689),
    (2, "newlywed 12~35", "rebound"): (9.460772, 2277.313410, -9.227560),
    (2, "seasonal naive", "normal"): (9.922951, 2708.128066, 9.921715),
    (2, "seasonal naive", "rebound"): (8.293786, 2070.641081, -7.874295),
    (0, "SARIMA", "normal"): (3.587449, 1088.271376, 0.352363),
    (0, "SARIMA", "rebound"): (7.753893, 1926.679017, -7.298282),
    (0, "newlywed 9~32", "normal"): (4.061214, 1140.455250, -0.939652),
    (0, "newlywed 9~32", "rebound"): (5.127722, 1285.123707, -3.383611),
    (0, "newlywed 12~35", "normal"): (3.777096, 1140.886862, 0.355037),
    (0, "newlywed 12~35", "rebound"): (7.594767, 1887.782398, -7.113428),
    (0, "seasonal naive", "normal"): (8.506068, 2338.660495, 8.504832),
    (0, "seasonal naive", "rebound"): (7.682991, 1843.200971, -7.271799),
}

if __name__ == "__main__":
    models = [Sarimax("SARIMA"), Sarimax("newlywed 9~32", (9, 32)), Sarimax("newlywed 12~35", (12, 35)), SeasonalNaive()]
    bad = []
    for lag in (2, 0):
        _, _, s = evaluate(models, lag=lag)
        print(f"lag {lag}\n", s.round(3).to_string(index=False))
        for r in s.itertuples():
            want = EXPECTED[(lag, r.name, r.period)]
            got = (r.mape, r.rmse, r.bias)
            if not np.allclose(got, want, rtol=1e-6, atol=1e-3):
                bad.append((lag, r.name, r.period, got, want))
    assert not bad, f"E10 not reproduced: {bad}"
    print("OK: E10 reproduced for 4 models x 2 lags x 2 periods")
