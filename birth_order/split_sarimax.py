"""Split birth model: first births <- newlyweds 9~32, second+ births <- first births in window LO~HI; total = sum.

Data needed: birth_order/data/monthly_order.csv with columns  t (YYYY.MM), first, second  (monthly, MDIS microdata 2005.01~).
Run from the repo root:
    python birth_order/split_sarimax.py validate   # choose the first->second window on 2005-2015 only (origins 2010-2014)
    python birth_order/split_sarimax.py evaluate LO HI   # locked window on the shared harness (normal + rebound)
    python birth_order/split_sarimax.py smoke      # code check on a fake 60/40 split (not a result)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "evaluation"))
sys.path.append(str(ROOT / "sarimax_etc" / "src"))
from harness import TRAIN_START, SeasonalNaive, evaluate, extend_marr, load, mo, newlywed, table  # noqa: E402
from common import fit  # noqa: E402

warnings.filterwarnings("ignore")
SPEC = dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), trend=None)  # placeholder: confirm with ACF/PACF on 2005-2015
NW = (0, 47)  # team-agreed marriage lag range for SARIMAX-type models
CANDIDATES = [(21, 45), (27, 39), (15, 51)]  # centred on the 2005-2010 official 1st->2nd gap (~33 months)
SECOND_START = pd.Timestamp("2005-01-01")  # microdata (MDIS) starts here
VALID = pd.date_range("2010-12-01", "2014-12-01", freq="12MS")  # validation origins, targets 2011-2015
H = 12


def window_log_mean(s, lo, hi, end):
    """log of the monthly mean of s over lo~hi months earlier, indexed up to `end`."""
    idx = pd.date_range(s.index[0], end, freq="MS")
    full = s.reindex(idx)
    return np.log(sum(full.shift(k) for k in range(lo, hi + 1)) / (hi - lo + 1))


class Part:
    """One SARIMAX equation: log(target) ~ exog, with frozen-coefficient forecasts."""

    def __init__(self, target, exog, start=TRAIN_START, spec=SPEC, extra=None):
        self.target, self.exog, self.start, self.spec, self.extra = target, exog, start, spec, extra or {}

    def _X(self, data, end):
        X = self.exog(data, end).to_frame("x")
        for k, f in self.extra.items():
            X[k] = f(data, end).reindex(X.index)
        return X  # exog(data, end) -> Series indexed to `end`

    def _y(self, data):
        return np.log(data[self.target][self.start:])

    def fit(self, data):
        y = self._y(data)
        X = self._X(data, y.index[-1])
        self.used = [c for c in X if c == "x" or X[c].nunique() > 1]  # a policy that never changed in training cannot be estimated
        return fit(y, X[self.used], self.spec)

    def predict(self, state, data, targets):
        y = self._y(data)
        x = self._X(data, targets[-1])[list(state.model.exog_names)]
        r = state.apply(y, exog=x.loc[y.index])
        fut = x.loc[y.index[-1] + mo(months=1):]
        return np.exp(r.get_forecast(len(fut), exog=fut).predicted_mean)[targets]


class Split:
    def __init__(self, lo, hi, spec1=SPEC, spec2=SPEC, driver="first"):
        """driver: second+ births driven by first births lo~hi months ago ("first") or marriages lo~hi ago ("marr")."""
        self.name = f"split first+second ({driver} {lo}~{hi})"
        self.first = Part("first", lambda d, end: newlywed(extend_marr(d.marr, end), *NW).reindex(
            pd.date_range(TRAIN_START, end, freq="MS")), spec=spec1)
        start2 = TRAIN_START if driver == "marr" else SECOND_START + mo(months=hi)  # first births start 2005.01, so the window is complete from here
        src = (lambda d, end: extend_marr(d.marr, end)) if driver == "marr" else (lambda d, end: d[driver])  # driver: "marr" or a birth column
        self.second = Part("second", lambda d, end: window_log_mean(src(d, end), lo, hi, end).reindex(
            pd.date_range(start2, end, freq="MS")), start2, spec2)
        assert driver == "marr" or lo >= 15, "lower bound must exceed the 14 forecast steps so first births are always observed"

    def fit(self, data):
        return self.first.fit(data), self.second.fit(data)

    def predict(self, state, data, targets):
        return self.first.predict(state[0], data, targets) + self.second.predict(state[1], data, targets)


def load_all(fake=False):
    d = load()
    if fake:  # smoke test only: pretend 60% of births are first births
        d["first"], d["second"] = d.births * 0.6, d.births * 0.4
    else:
        o = pd.read_csv(ROOT / "birth_order" / "data" / "monthly_order.csv", dtype={"t": str})
        o.index = pd.to_datetime(o.t.str.slice(0, 7), format="%Y.%m")
        d = d.join(o[[c for c in o.columns if c != "t"]].astype(float), how="left")
        gap = (d["first"] + d["second"] - d.births).abs() / d.births
        print(f"first + second vs total births: max gap {gap.max() * 100:.2f}%")
    return d


def validate(data, lag=2):
    """Mean 12-month MAPE at December origins 2010-2014, using data before each origin only."""
    rows = []
    for lo, hi in CANDIDATES:
        m = Split(lo, hi)
        mapes = []
        for o in VALID:  # step 2 trains from 2005 + hi months, so early origins have little data
            seen = data[: o - mo(months=lag)]
            targets = pd.date_range(o + mo(months=1), periods=H, freq="MS")
            f = m.predict(m.fit(seen), seen, targets)
            mapes.append(float((abs(f / data.births[targets] - 1)).mean() * 100))
        rows.append(dict(window=f"{lo}~{hi}", centre=(lo + hi) / 2, valid_mape=np.mean(mapes),
                         **{f"{o:%Y}": v for o, v in zip(VALID, mapes)}))
    out = pd.DataFrame(rows).sort_values("valid_mape")
    print(out.round(3).to_string(index=False))
    print("rule: lowest validation MAPE wins; within 0.1%p, take the one closest to 33 months")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    data = load_all(fake=(mode == "smoke"))
    if mode in ("validate", "smoke"):
        validate(data)
    if mode in ("evaluate", "smoke"):
        lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if mode == "evaluate" else CANDIDATES[0]
        _, _, s = evaluate([Split(lo, hi), SeasonalNaive()], lag=2, data=data)
        print(table(s).round(2))


def policy(order):
    """Monthly national cash per baby (million won, birth-month rates), known in advance: announced before each start."""
    t = pd.read_csv(ROOT / "birth_order" / "data" / "policy_cash.csv", parse_dates=["start"]).set_index("start")
    col = "first_won" if order == "first" else "second_won"
    def f(data, end):
        idx = pd.date_range("1981-01-01", end, freq="MS")
        return (t[col].reindex(idx, method="ffill").fillna(0) / 1e6).rename(order)
    return f


VINTAGE = pd.Timestamp("2023-12-01")  # KOSIS projection (2022-based) published December 2023, same vintage as the team file


def women_28_35():
    """log women aged 28~35 (sum of 28, 29, 30~34, 35), annual value on July 1, linear between (team convention)."""
    p = pd.read_csv(ROOT / "birth_order" / "data" / "women_28_35_projection.csv")
    years = [c for c in p.columns if c.isdigit()]
    w = p[years].astype(float).sum()
    w.index = pd.to_datetime([f"{y}-07-01" for y in years])
    return np.log(w.reindex(pd.date_range(w.index[0], w.index[-1], freq="MS")).interpolate("linear"))


LOG_W = women_28_35()


def women_safe(data, end):
    """Team's women='safe': before the projection vintage, extend the last known value by its last 12-month slope."""
    known_to = data.index[-1]
    idx = pd.date_range(TRAIN_START, end, freq="MS")
    out = LOG_W.reindex(idx).copy()
    if known_to + mo(months=2) < VINTAGE:  # origin = known_to + 2 months
        slope = (LOG_W[known_to] - LOG_W[known_to - mo(months=12)]) / 12
        future = idx[idx > known_to]
        out[future] = LOG_W[known_to] + slope * np.arange(1, len(future) + 1)
    return out
