"""VAR on the shared evaluation harness (evaluation/harness.py).

Model: VAR(11) on monthly log-differences of (marriages, births), constant + 11 month dummies (December baseline).
Marriages are forecast by the VAR itself, so no future marriage data is needed.
Run from the repo root: python var/harness_var.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "evaluation"))
from harness import TRAIN_START, SeasonalNaive, evaluate, table  # noqa: E402

warnings.filterwarnings("ignore")


def dummies(idx):
    return pd.DataFrame({f"m{m}": (idx.month == m).astype(float) for m in range(1, 12)}, index=idx)


class Var:
    def __init__(self, name="VAR(11)", p=11):
        self.name, self.p = name, p

    def _diff(self, data):
        return np.log(data[["marr", "births"]][TRAIN_START:]).diff().dropna()

    def fit(self, data):
        d = self._diff(data)
        return VAR(d, exog=dummies(d.index)).fit(self.p, trend="c")

    def predict(self, state, data, targets):
        d = self._diff(data)  # newest published data, frozen coefficients
        last = d.index[-1]
        future = pd.date_range(last + pd.DateOffset(months=1), targets[-1], freq="MS")
        f = state.forecast(d.values[-self.p:], len(future), exog_future=dummies(future).values)
        level = np.log(data.births[last]) + np.cumsum(f[:, 1])
        return pd.Series(np.exp(level), index=future)[targets]


if __name__ == "__main__":
    for lag in (2, 0):
        _, _, s = evaluate([Var(), SeasonalNaive()], lag=lag)
        print(f"lag {lag}\n", s.round(2).to_string(index=False), "\n")
